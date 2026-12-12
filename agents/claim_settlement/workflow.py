"""Google ADK 2.0 Graph Workflow for Indian motor claim settlement.

Graph (``build_claim_settlement_workflow``)::

    START
      └─ intake_claim ──(REJECTED)──────────────────────────────► reject_claim
           │  ├──────(HITL_ESCALATE: incomplete evidence)────────► escalate_to_surveyor
           │  └──────(INVALID: unparseable message)──────────────► explain_invalid_submission
           └─(VALID: fan-out)
               ├─ prepare_damage_evidence ─► DamageVisionAgent ─────┐
               └─ prepare_invoice_document ─► InvoiceDocumentAgent ─┴► collect_specialist_findings (JoinNode)
                                                                          └─ prepare_fraud_context ─► FraudRiskAgent
                                                                               └─ settle_and_route
                                                                                    ├─(STP_APPROVE)───► approve_stp_payout
                                                                                    ├─(HITL_ESCALATE)─► escalate_to_surveyor
                                                                                    └─(REJECTED)──────► reject_claim

Design rules enforced here:

* LLM specialists only observe (typed ``output_schema``). Eligibility, payout math
  (``indian_motor_engine.settle_claim``) and the STP / HITL / REJECTED route are pure
  Python; routes are emitted as ``Event(route=...)`` and matched by graph edges.
* Deterministic guardrails re-check the fraud signals that matter most (recycled photo
  hash, NCB vs IIB history) so a model miss can never produce an STP payout.
* State is written only through ``Event(state=...)`` deltas / agent ``output_key`` —
  never by mutating ``session.events``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import Runner
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.workflow import START, JoinNode, Workflow, node
from google.genai import types

from backend.app.config import Settings, get_settings
from backend.app.rules.indian_motor_engine import (
    ClaimLineInput,
    EngineConfig,
    MotorEngineError,
    build_audit_payload,
    format_inr,
    is_policy_in_force,
    money,
    settle_claim,
)
from backend.app.schemas.claim_schemas import (
    ClaimDecision,
    ClaimStatus,
    ClaimSubmission,
    DamageAssessmentOutput,
    DamageSeverity,
    FraudAssessmentOutput,
    FraudRecommendation,
    IncidentType,
    InvoiceExtractionOutput,
    LineItemType,
    PayoutChannel,
    PayoutInstruction,
    RoutingDecision,
    RoutingOutcome,
    SettlementBreakdown,
    normalise_registration_number,
)

from .specialists import (
    ModelLike,
    build_damage_vision_agent,
    build_fraud_risk_agent,
    build_invoice_document_agent,
)
from .tools import (
    ClaimMessageError,
    ClaimReference,
    FraudDataProvider,
    ImageHashRecord,
    InMemoryFraudDataProvider,
    ReferenceDataRepository,
    SeedReferenceRepository,
    build_fraud_tools,
    duplicate_image_matches,
    ncb_is_consistent,
    parse_claim_message,
    resolve_media_part,
    unique,
)

IST = ZoneInfo("Asia/Kolkata")
WORKFLOW_NAME = "claim_settlement_workflow"

ROUTE_VALID = "VALID"
ROUTE_INVALID = "INVALID"

_STATUS_FOR_DECISION = {
    RoutingDecision.STP_APPROVE: ClaimStatus.STP_APPROVED,
    RoutingDecision.HITL_ESCALATE: ClaimStatus.HITL_PENDING,
    RoutingDecision.REJECTED: ClaimStatus.REJECTED,
}
_SEVERE = (DamageSeverity.SEVERE, DamageSeverity.TOTAL_LOSS)
_MANDATORY_INSPECTION = (IncidentType.THEFT, IncidentType.FIRE, IncidentType.FLOOD_WATERLOGGING)


# =============================================================================
# Deterministic rules (pure functions — unit tested without any LLM)
# =============================================================================


def incident_date_ist(submission: ClaimSubmission) -> date:
    return submission.incident_at.astimezone(IST).date()


@dataclass(frozen=True, slots=True)
class IntakeResult:
    decision: RoutingDecision | None
    reasons: list[str]
    hitl_flags: list[str]

    @property
    def eligible(self) -> bool:
        return self.decision is None


def check_eligibility(
    submission: ClaimSubmission,
    reference: ClaimReference | None,
    *,
    photo_count: int,
    has_invoice: bool,
) -> IntakeResult:
    """Policy / RC / DL admissibility. REJECTED only for hard, verifiable failures."""
    if reference is None:
        return IntakeResult(
            RoutingDecision.REJECTED,
            [f"policy {submission.policy_number} not found with the insurer"],
            [],
        )
    on_date = incident_date_ist(submission)
    rejections: list[str] = []
    if submission.registration_number != reference.registration_number:
        rejections.append(
            f"vehicle {submission.registration_number} is not insured under policy "
            f"{reference.policy_number} (policy covers {reference.registration_number})"
        )
    if not is_policy_in_force(reference.policy_coverage(), on_date):
        rejections.append(
            f"policy {reference.policy_number} not in force on {on_date.isoformat()} "
            f"(period {reference.policy_start_date.isoformat()} to {reference.policy_end_date.isoformat()})"
        )
    if on_date < reference.registration_date:
        rejections.append("incident date precedes the vehicle's first registration")

    flags: list[str] = []
    if submission.driver_dl_number == reference.insured_dl_number:
        if reference.insured_dl_valid_until < on_date:
            rejections.append(
                f"driving licence {submission.driver_dl_number} expired on "
                f"{reference.insured_dl_valid_until.isoformat()}"
            )
    else:
        flags.append(
            f"driver licence {submission.driver_dl_number} is not the insured's; "
            "Parivahan DL verification required"
        )
    payout_vpa = submission.payout_upi_vpa or reference.insured_upi_vpa
    if payout_vpa != reference.insured_upi_vpa:
        flags.append("payout UPI VPA differs from the KYC-registered VPA")

    if rejections:
        return IntakeResult(RoutingDecision.REJECTED, rejections, flags)
    if not has_invoice:
        return IntakeResult(
            RoutingDecision.HITL_ESCALATE,
            ["garage estimate / GST invoice not submitted; surveyor to prepare the estimate"],
            flags,
        )
    if photo_count == 0:
        flags.append("no damage photos submitted")
    return IntakeResult(None, [], flags)


def invoice_lines(invoice: InvoiceExtractionOutput) -> list[ClaimLineInput]:
    return [ClaimLineInput.from_invoice_item(item) for item in invoice.line_items]


def invoice_line_total(invoice: InvoiceExtractionOutput) -> Decimal:
    return money(sum((line.unit_price_inr * line.quantity for line in invoice_lines(invoice)), Decimal("0")))


def evaluate_routing(
    *,
    submission: ClaimSubmission,
    reference: ClaimReference,
    damage: DamageAssessmentOutput,
    invoice: InvoiceExtractionOutput,
    fraud: FraudAssessmentOutput,
    settlement: SettlementBreakdown,
    duplicate_matches: Sequence[ImageHashRecord],
    ncb_consistent: bool,
    intake_flags: Sequence[str],
    photo_count: int,
    settings: Settings,
) -> RoutingOutcome:
    """Deterministic Green Lane (STP) vs Surveyor (HITL) routing."""
    reasons: list[str] = list(intake_flags)
    siu = False
    threshold = settings.fraud_escalation_threshold
    min_conf = settings.min_damage_confidence_for_stp

    # ---- fraud guardrails (deterministic first, then the agent's assessment)
    for match in duplicate_matches:
        siu = True
        reasons.append(
            f"recycled damage photo: image hash matches prior claim {match.claim_number} "
            f"({match.registration_number}, first seen {match.first_seen.isoformat()})"
        )
    if fraud.duplicate_image_detected and not duplicate_matches:
        reasons.append("FraudRiskAgent reported a duplicate image not found in the archive")
    if fraud.fraud_score >= threshold:
        siu = True
        reasons.append(f"fraud score {fraud.fraud_score:.2f} >= SIU threshold {threshold:.2f}")
    if fraud.recommendation is FraudRecommendation.SIU_REFER:
        siu = True
        reasons.append("FraudRiskAgent recommends SIU referral")
    elif fraud.recommendation is FraudRecommendation.REVIEW:
        reasons.append("FraudRiskAgent recommends manual review")
    if not ncb_consistent:
        reasons.append(
            f"declared NCB {reference.ncb_percent}% not supported by IIB claim history"
        )

    # ---- damage
    if damage.overall_severity in _SEVERE:
        reasons.append(f"damage severity {damage.overall_severity.value}")
    if damage.airbags_deployed or submission.airbags_deployed:
        reasons.append("airbag deployment reported")
    if damage.structural_damage_suspected:
        reasons.append("structural damage suspected")
    if damage.water_ingress_suspected:
        cover = "Engine Protect add-on present" if reference.engine_protect else "no Engine Protect add-on"
        reasons.append(f"water ingress suspected ({cover}); consequential-loss check required")
    if submission.incident_type in _MANDATORY_INSPECTION:
        reasons.append(f"{submission.incident_type.value} claims require physical survey")
    if photo_count > 0 and not damage.photos_sufficient:
        reasons.append("damage photos insufficient to assess every damaged part")
    if damage.overall_confidence < min_conf:
        reasons.append(f"damage assessment confidence {damage.overall_confidence:.2f} below {min_conf:.2f}")
    if not damage.narrative_consistent_with_damage:
        reasons.append("damage pattern inconsistent with incident narrative")

    # ---- invoice integrity
    if invoice.extraction_confidence < min_conf:
        reasons.append(f"invoice extraction confidence {invoice.extraction_confidence:.2f} below {min_conf:.2f}")
    if invoice.vehicle_registration_number:
        billed = normalise_registration_number(invoice.vehicle_registration_number)
        if billed != reference.registration_number:
            reasons.append(f"invoice is billed to {billed}, not {reference.registration_number}")
    line_total = invoice_line_total(invoice)
    printed = money(Decimal(str(invoice.printed_subtotal_inr)))
    tolerance = max(Decimal("1.00"), money(line_total / Decimal("100")))
    if abs(printed - line_total) > tolerance:
        reasons.append(
            f"invoice printed subtotal {format_inr(printed)} differs from line items {format_inr(line_total)}"
        )
    seen_codes = {p.part_code for p in damage.damaged_parts if p.part_code}
    unseen = unique(
        item.part_code
        for item in invoice.line_items
        if item.item_type is LineItemType.PART and item.part_code and item.part_code not in seen_codes
    )
    if unseen:
        reasons.append(f"invoice bills parts not seen in damage evidence: {', '.join(unseen)}")
    unbenchmarked = [
        li.description
        for li in settlement.line_items
        if li.item_type in (LineItemType.PART, LineItemType.CONSUMABLE)
        and not li.excluded
        and li.rate_card_amount_inr is None
    ]
    if unbenchmarked:
        reasons.append(f"no OEM rate-card benchmark for: {', '.join(unbenchmarked)}")

    # ---- settlement limits
    if settlement.net_payable_inr > settings.stp_max_payout_inr:
        reasons.append(
            f"net payable {format_inr(settlement.net_payable_inr)} exceeds STP limit "
            f"{format_inr(settings.stp_max_payout_inr)}"
        )
    if settlement.net_payable_inr == 0:
        reasons.append("assessed loss does not exceed the deductibles")
    if settlement.constructive_total_loss:
        reasons.append("gross loss exceeds 75% of IDV: constructive total loss assessment")
    if settlement.idv_capped:
        reasons.append("net payable limited to IDV")

    if reasons:
        return RoutingOutcome(
            decision=RoutingDecision.HITL_ESCALATE, reasons=unique(reasons), siu_referral=siu
        )

    green = [
        f"Green Lane: {damage.overall_severity.value} damage, fraud score {fraud.fraud_score:.2f}, "
        f"net payable {format_inr(settlement.net_payable_inr)} within STP limit "
        f"{format_inr(settings.stp_max_payout_inr)}"
    ]
    capped = [li.description for li in settlement.line_items if li.rate_card_capped]
    if capped:
        green.append(f"garage quote capped to OEM rate card for: {', '.join(capped)}")
    if settlement.total_depreciation_inr:
        green.append(f"IRDAI depreciation applied: {format_inr(settlement.total_depreciation_inr)}")
    if settlement.total_excluded_inr:
        green.append(f"consumables excluded (no add-on): {format_inr(settlement.total_excluded_inr)}")
    return RoutingOutcome(decision=RoutingDecision.STP_APPROVE, reasons=green, siu_referral=False)


def compose_decision_message(decision: ClaimDecision) -> str:
    """Deterministic, human-readable final response (also graded by `adk eval`)."""
    lines = [
        f"CLAIM {decision.claim_number} | DECISION: {decision.decision.value} | STATUS: {decision.status.value}"
    ]
    s = decision.settlement
    if decision.decision is RoutingDecision.STP_APPROVE and s and decision.payout:
        lines.append(
            f"Net payable: {format_inr(s.net_payable_inr)} (gross assessed {format_inr(s.gross_assessed_inr)}, "
            f"deductibles {format_inr(s.compulsory_deductible_inr + s.voluntary_deductible_inr)}) "
            f"via {decision.payout.channel.value} to {decision.payout.upi_vpa}"
        )
    elif decision.decision is RoutingDecision.HITL_ESCALATE:
        queue = "SIU + Surveyor queue" if decision.siu_referral else "Surveyor queue"
        provisional = f"; provisional AI assessment {format_inr(s.net_payable_inr)}" if s else ""
        lines.append(f"Routed to {queue}{provisional}")
    lines.append("Reasons:")
    lines.extend(f"- {r}" for r in decision.reasons)
    return "\n".join(lines)


def build_surveyor_brief(
    *,
    submission: ClaimSubmission,
    reference: ClaimReference,
    outcome: RoutingOutcome,
    damage: DamageAssessmentOutput | None,
    fraud: FraudAssessmentOutput | None,
    settlement: SettlementBreakdown | None,
) -> str:
    """AI adjuster brief for the Surveyor HITL Copilot (facts only, engine-computed money)."""
    parts = [
        f"{reference.make} {reference.model} {reference.variant} ({reference.registration_number}), "
        f"insured {reference.insured_name}, policy {reference.policy_number}: "
        f"Zero-Dep={'Y' if reference.zero_depreciation else 'N'}, "
        f"Consumables={'Y' if reference.consumables_cover else 'N'}, "
        f"Engine Protect={'Y' if reference.engine_protect else 'N'}, IDV {format_inr(reference.idv_inr)}.",
        f"Incident: {submission.incident_type.value} on {incident_date_ist(submission).isoformat()} at "
        f"{submission.incident_city} {submission.incident_pincode}. Narrative: {submission.incident_narrative}",
    ]
    if damage is not None:
        part_list = ", ".join(
            f"{p.part_name} ({p.damage_type.value}/{p.repair_action.value})" for p in damage.damaged_parts
        ) or "none identified"
        parts.append(
            f"Damage AI: {damage.overall_severity.value}, confidence {damage.overall_confidence:.2f}; "
            f"parts: {part_list}. {damage.summary}"
        )
    if fraud is not None:
        signals = ", ".join(s.code for s in fraud.signals) or "none"
        parts.append(
            f"Fraud AI: score {fraud.fraud_score:.2f} ({fraud.recommendation.value}); signals: {signals}. "
            f"{fraud.rationale}"
        )
    if settlement is not None:
        parts.append(
            f"Rule engine ({settlement.rule_version}): quoted {format_inr(settlement.total_quoted_inr)}, "
            f"depreciation {format_inr(settlement.total_depreciation_inr)}, excluded "
            f"{format_inr(settlement.total_excluded_inr)}, GST {format_inr(settlement.total_gst_inr)}, "
            f"provisional net {format_inr(settlement.net_payable_inr)}."
        )
    parts.append("Escalation reasons: " + "; ".join(outcome.reasons))
    if outcome.siu_referral:
        parts.append("SIU referral required before any payment.")
    return "\n".join(parts)


# =============================================================================
# Workflow construction
# =============================================================================


def _model_name(model: ModelLike | None, settings: Settings) -> str:
    if model is None:
        return settings.gemini_flash_model
    return model.model if isinstance(model, BaseLlm) else model


def _claim_facts(submission: ClaimSubmission, reference: ClaimReference) -> str:
    return "\n".join(
        [
            f"Claim number: {submission.claim_number}",
            f"Vehicle: {reference.make} {reference.model} {reference.variant}, "
            f"{reference.vehicle_class.value}, {reference.fuel_type.value}, "
            f"registration {reference.registration_number}, first registered "
            f"{reference.registration_date.isoformat()}",
            f"Incident: {submission.incident_type.value} on {incident_date_ist(submission).isoformat()} "
            f"at {submission.incident_city} (PIN {submission.incident_pincode})",
            f"Airbags deployed (FNOL declaration): {'yes' if submission.airbags_deployed else 'no'}; "
            f"vehicle drivable: {'yes' if submission.vehicle_drivable else 'no'}",
            f"Narrative: {submission.incident_narrative}",
        ]
    )


@dataclass
class ClaimWorkflowDependencies:
    reference_repository: ReferenceDataRepository = field(default_factory=SeedReferenceRepository)
    fraud_data_provider: FraudDataProvider = field(default_factory=InMemoryFraudDataProvider)
    settings: Settings = field(default_factory=get_settings)


def build_claim_settlement_workflow(
    *,
    damage_model: ModelLike | None = None,
    invoice_model: ModelLike | None = None,
    fraud_model: ModelLike | None = None,
    dependencies: ClaimWorkflowDependencies | None = None,
    name: str = WORKFLOW_NAME,
) -> Workflow:
    """Build the claim-settlement graph. Models default to ``GEMINI_FLASH_MODEL``."""
    deps = dependencies or ClaimWorkflowDependencies()
    settings = deps.settings
    engine_config = EngineConfig.from_settings(settings)
    model_version = ",".join(
        unique(_model_name(m, settings) for m in (damage_model, invoice_model, fraud_model))
    )

    damage_agent = build_damage_vision_agent(damage_model)
    invoice_agent = build_invoice_document_agent(invoice_model)
    fraud_agent = build_fraud_risk_agent(build_fraud_tools(deps.fraud_data_provider), fraud_model)

    # ------------------------------------------------------------------ intake
    async def intake_claim(ctx: Context, node_input: Any) -> AsyncGenerator[Event, None]:
        message = node_input if isinstance(node_input, types.Content) else ctx.user_content
        try:
            parsed = parse_claim_message(message)
        except ClaimMessageError as exc:
            yield Event(output={"error": str(exc)}, route=ROUTE_INVALID)
            return
        submission = parsed.submission
        reference = deps.reference_repository.get_claim_reference(submission.policy_number)
        photo_count = len(submission.damage_photos) + len(parsed.attached_photos)
        has_invoice = bool(
            submission.garage_invoice or submission.garage_invoice_text or parsed.attached_invoices
        )
        result = check_eligibility(
            submission, reference, photo_count=photo_count, has_invoice=has_invoice
        )
        state: dict[str, Any] = {
            "claim": submission.model_dump(mode="json"),
            "reference": reference.model_dump(mode="json") if reference else None,
            "image_hashes": parsed.all_photo_hashes,
            "photo_count": photo_count,
            "intake_flags": result.hitl_flags,
        }
        if result.eligible:
            yield Event(
                output={"claim_number": submission.claim_number, "eligible": True},
                route=ROUTE_VALID,
                state=state,
            )
            return
        decision = result.decision or RoutingDecision.HITL_ESCALATE
        outcome = RoutingOutcome(
            decision=decision,
            reasons=[*result.reasons, *result.hitl_flags],
            siu_referral=False,
        )
        state["routing"] = outcome.model_dump(mode="json")
        yield Event(output=outcome.model_dump(mode="json"), route=decision.value, state=state)

    # ------------------------------------------------------------------ specialist inputs
    async def prepare_damage_evidence(ctx: Context, claim: dict, reference: dict) -> AsyncGenerator[Event, None]:
        submission = ClaimSubmission.model_validate(claim)
        ref = ClaimReference.model_validate(reference)
        attached = parse_claim_message(ctx.user_content).attached_photos if ctx.user_content else ()
        media: list[types.Part] = []
        photo_lines: list[str] = []
        for i, photo in enumerate(submission.damage_photos, start=1):
            part = resolve_media_part(photo.uri, photo.mime_type, settings=settings)
            status = "image attached" if part is not None else "image not attached (caption only)"
            photo_lines.append(
                f"Photo {i} [{photo.angle or 'angle not stated'}] sha256={photo.sha256[:12]}… "
                f"{status}: {photo.caption or 'no caption'}"
            )
            if part is not None:
                media.append(part)
        for j, photo in enumerate(attached, start=len(submission.damage_photos) + 1):
            photo_lines.append(f"Photo {j} [uploaded attachment] sha256={photo.sha256[:12]}… image attached")
            media.append(photo.part)
        text = "\n\n".join(
            [
                _claim_facts(submission, ref),
                ref.rate_card_catalogue(),
                "Damage photo evidence:\n" + ("\n".join(photo_lines) or "No damage photos provided."),
            ]
        )
        # Yield as node *output* (a returned Content would become a chat message instead).
        yield Event(output=types.Content(role="user", parts=[types.Part(text=text), *media]))

    async def prepare_invoice_document(ctx: Context, claim: dict, reference: dict) -> AsyncGenerator[Event, None]:
        submission = ClaimSubmission.model_validate(claim)
        ref = ClaimReference.model_validate(reference)
        media: list[types.Part] = []
        if submission.garage_invoice is not None:
            part = resolve_media_part(
                submission.garage_invoice.uri, submission.garage_invoice.mime_type, settings=settings
            )
            if part is not None:
                media.append(part)
        if ctx.user_content:
            media.extend(parse_claim_message(ctx.user_content).attached_invoices)
        sections = [
            f"Claim number: {submission.claim_number}; vehicle registration {ref.registration_number} "
            f"({ref.make} {ref.model}).",
            ref.rate_card_catalogue(),
        ]
        if submission.garage_invoice_text:
            sections.append("Garage invoice text (OCR):\n" + submission.garage_invoice_text)
        if media:
            sections.append(f"{len(media)} invoice document(s) attached.")
        yield Event(output=types.Content(role="user", parts=[types.Part(text="\n\n".join(sections)), *media]))

    collect_specialist_findings = JoinNode(
        name="collect_specialist_findings",
        description="Waits for DamageVisionAgent and InvoiceDocumentAgent.",
    )

    async def prepare_fraud_context(
        claim: dict,
        reference: dict,
        image_hashes: list[str],
        damage_assessment: dict,
        invoice_extraction: dict,
    ) -> AsyncGenerator[Event, None]:
        submission = ClaimSubmission.model_validate(claim)
        ref = ClaimReference.model_validate(reference)
        damage = DamageAssessmentOutput.model_validate(damage_assessment)
        invoice = InvoiceExtractionOutput.model_validate(invoice_extraction)
        tool_args = {
            "check_image_hash_history": {
                "image_sha256_hashes": image_hashes,
                "current_claim_number": submission.claim_number,
            },
            "check_weather_flood_zone": {
                "pincode": submission.incident_pincode,
                "incident_date": incident_date_ist(submission).isoformat(),
            },
            "check_iib_claim_history": {
                "registration_number": ref.registration_number,
                "claimed_ncb_percent": int(ref.ncb_percent),
                "incident_date": incident_date_ist(submission).isoformat(),
            },
        }
        billed = ", ".join(
            f"{i.description} [{i.item_type.value}{'/' + i.part_code if i.part_code else ''}]"
            for i in invoice.line_items
        )
        text = "\n\n".join(
            [
                _claim_facts(submission, ref),
                "Tool arguments (use exactly):\n" + json.dumps(tool_args, indent=2),
                f"DamageVisionAgent: severity {damage.overall_severity.value}, narrative consistent: "
                f"{damage.narrative_consistent_with_damage}, parts: "
                + (", ".join(f"{p.part_name}[{p.part_code or '-'}]" for p in damage.damaged_parts) or "none")
                + f". Summary: {damage.summary}",
                f"InvoiceDocumentAgent: {invoice.garage_name} invoice {invoice.invoice_number} dated "
                f"{invoice.invoice_date.isoformat()} billed to "
                f"{invoice.vehicle_registration_number or 'not stated'}; lines: {billed}",
            ]
        )
        yield Event(output=types.Content(role="user", parts=[types.Part(text=text)]))

    # ------------------------------------------------------------------ deterministic settlement & routing
    async def settle_and_route(
        claim: dict,
        reference: dict,
        image_hashes: list[str],
        photo_count: int,
        intake_flags: list[str],
        damage_assessment: dict,
        invoice_extraction: dict,
        fraud_assessment: dict,
    ) -> AsyncGenerator[Event, None]:
        submission = ClaimSubmission.model_validate(claim)
        ref = ClaimReference.model_validate(reference)
        damage = DamageAssessmentOutput.model_validate(damage_assessment)
        invoice = InvoiceExtractionOutput.model_validate(invoice_extraction)
        fraud = FraudAssessmentOutput.model_validate(fraud_assessment)
        try:
            settlement = settle_claim(
                lines=invoice_lines(invoice),
                policy=ref.policy_coverage(),
                vehicle=ref.vehicle_profile(),
                accident_date=incident_date_ist(submission),
                rate_card=ref.rate_card,
                config=engine_config,
            )
        except MotorEngineError as exc:
            outcome = RoutingOutcome(decision=RoutingDecision.REJECTED, reasons=[str(exc)])
            yield Event(
                output=outcome.model_dump(mode="json"),
                route=outcome.decision.value,
                state={"routing": outcome.model_dump(mode="json")},
            )
            return

        provider = deps.fraud_data_provider
        duplicates = duplicate_image_matches(provider, image_hashes, submission.claim_number)
        ncb_ok = ncb_is_consistent(provider.iib_record(ref.registration_number), ref.ncb_percent)
        outcome = evaluate_routing(
            submission=submission,
            reference=ref,
            damage=damage,
            invoice=invoice,
            fraud=fraud,
            settlement=settlement,
            duplicate_matches=duplicates,
            ncb_consistent=ncb_ok,
            intake_flags=intake_flags,
            photo_count=photo_count,
            settings=settings,
        )
        provider.register_image_hashes(
            submission.claim_number, ref.registration_number, image_hashes, incident_date_ist(submission)
        )
        audit = build_audit_payload(settlement, model_version=model_version)
        audit["routing"] = outcome.model_dump(mode="json")
        audit["fraud_score"] = fraud.fraud_score
        audit["damage_severity"] = damage.overall_severity.value
        yield Event(
            output=outcome.model_dump(mode="json"),
            route=outcome.decision.value,
            state={
                "settlement": settlement.model_dump(mode="json"),
                "routing": outcome.model_dump(mode="json"),
                "audit_payload": audit,
            },
        )

    # ------------------------------------------------------------------ terminal nodes
    def _finalise(ctx: Context, outcome: RoutingOutcome) -> tuple[ClaimDecision, Event]:
        state = ctx.state
        submission = ClaimSubmission.model_validate(state.get("claim"))
        ref_raw = state.get("reference")
        ref = ClaimReference.model_validate(ref_raw) if ref_raw else None
        settlement_raw = state.get("settlement")
        settlement = SettlementBreakdown.model_validate(settlement_raw) if settlement_raw else None
        damage_raw = state.get("damage_assessment")
        fraud_raw = state.get("fraud_assessment")
        payout = None
        brief = None
        if outcome.decision is RoutingDecision.STP_APPROVE and settlement is not None and ref is not None:
            payout = PayoutInstruction(
                channel=PayoutChannel.UPI,
                beneficiary_name=ref.insured_name,
                upi_vpa=submission.payout_upi_vpa or ref.insured_upi_vpa,
                amount_inr=settlement.net_payable_inr,
                remarks=f"{submission.claim_number} motor OD claim",
            )
        if outcome.decision is RoutingDecision.HITL_ESCALATE and ref is not None:
            brief = build_surveyor_brief(
                submission=submission,
                reference=ref,
                outcome=outcome,
                damage=DamageAssessmentOutput.model_validate(damage_raw) if damage_raw else None,
                fraud=FraudAssessmentOutput.model_validate(fraud_raw) if fraud_raw else None,
                settlement=settlement,
            )
        audit = dict(state.get("audit_payload") or {})
        audit.setdefault("rule_version", engine_config.rule_version)
        audit.setdefault("routing", outcome.model_dump(mode="json"))
        decision = ClaimDecision(
            claim_number=submission.claim_number,
            status=_STATUS_FOR_DECISION[outcome.decision],
            decision=outcome.decision,
            reasons=outcome.reasons,
            siu_referral=outcome.siu_referral,
            net_payable_inr=settlement.net_payable_inr if settlement else None,
            settlement=settlement,
            payout=payout,
            surveyor_brief=brief,
            rule_version=engine_config.rule_version,
            model_version=model_version if settlement is not None else None,
            audit_payload=audit,
        )
        dumped = decision.model_dump(mode="json")
        return decision, Event(
            output=dumped,
            state={"claim_decision": dumped},
            message=compose_decision_message(decision),
        )

    async def approve_stp_payout(ctx: Context, node_input: dict) -> AsyncGenerator[Event, None]:
        _, event = _finalise(ctx, RoutingOutcome.model_validate(node_input))
        yield event

    async def escalate_to_surveyor(ctx: Context, node_input: dict) -> AsyncGenerator[Event, None]:
        _, event = _finalise(ctx, RoutingOutcome.model_validate(node_input))
        yield event

    async def reject_claim(ctx: Context, node_input: dict) -> AsyncGenerator[Event, None]:
        _, event = _finalise(ctx, RoutingOutcome.model_validate(node_input))
        yield event

    async def explain_invalid_submission(node_input: dict) -> AsyncGenerator[Event, None]:
        yield Event(
            output=node_input,
            message=(
                f"Could not register the claim: {node_input.get('error')}.\n"
                "Send the FNOL as a JSON object with claim_number, policy_number, registration_number, "
                "incident_type, incident_at, incident_city, incident_pincode, incident_narrative, "
                "driver_dl_number, damage_photos and garage_invoice_text (attach photos/PDF if available)."
            ),
        )

    # ------------------------------------------------------------------ graph
    intake = node(intake_claim)
    damage_prep = node(prepare_damage_evidence)
    invoice_prep = node(prepare_invoice_document)
    fraud_prep = node(prepare_fraud_context)
    settle = node(settle_and_route)
    stp = node(approve_stp_payout)
    hitl = node(escalate_to_surveyor)
    reject = node(reject_claim)
    invalid = node(explain_invalid_submission)

    return Workflow(
        name=name,
        description=(
            "Indian motor OD claim settlement: Gemini specialists observe, the IRDAI rule engine "
            "computes the payout, deterministic edges route STP / HITL / REJECTED."
        ),
        edges=[
            (
                START,
                intake,
                {
                    ROUTE_VALID: (damage_prep, invoice_prep),
                    RoutingDecision.REJECTED.value: reject,
                    RoutingDecision.HITL_ESCALATE.value: hitl,
                    ROUTE_INVALID: invalid,
                },
            ),
            (damage_prep, damage_agent, collect_specialist_findings),
            (invoice_prep, invoice_agent, collect_specialist_findings),
            (collect_specialist_findings, fraud_prep, fraud_agent, settle),
            (
                settle,
                {
                    RoutingDecision.STP_APPROVE.value: stp,
                    RoutingDecision.HITL_ESCALATE.value: hitl,
                    RoutingDecision.REJECTED.value: reject,
                },
            ),
        ],
    )


# =============================================================================
# Programmatic execution (used by the FastAPI backend and tests)
# =============================================================================


def claim_message(
    submission: ClaimSubmission | dict[str, Any], attachments: Sequence[types.Part] = ()
) -> types.Content:
    payload = (
        submission.model_dump(mode="json", exclude_none=True)
        if isinstance(submission, ClaimSubmission)
        else submission
    )
    return types.Content(
        role="user", parts=[types.Part(text=json.dumps(payload, ensure_ascii=False)), *attachments]
    )


@dataclass
class WorkflowRunResult:
    decision: ClaimDecision | None
    state: dict[str, Any]
    events: list[Event]
    final_message: str | None

    @property
    def visited_nodes(self) -> list[str]:
        names: list[str] = []
        for event in self.events:
            path = event.node_info.path or ""
            leaf = path.rsplit("/", 1)[-1].split("@", 1)[0]
            if leaf and leaf not in names:
                names.append(leaf)
        return names


async def run_claim_workflow(
    workflow: Workflow,
    message: types.Content,
    *,
    app_name: str = "claim_settlement",
    user_id: str = "fnol-portal",
    session_service: BaseSessionService | None = None,
) -> WorkflowRunResult:
    service = session_service or InMemorySessionService()
    runner = Runner(app_name=app_name, node=workflow, session_service=service)
    session = await service.create_session(app_name=app_name, user_id=user_id)
    events: list[Event] = []
    final_message: str | None = None
    async for event in runner.run_async(user_id=user_id, session_id=session.id, new_message=message):
        events.append(event)
        if event.author != "user" and event.content and event.content.parts and event.is_final_response():
            text = "".join(p.text or "" for p in event.content.parts)
            if text:
                final_message = text
    final = await service.get_session(app_name=app_name, user_id=user_id, session_id=session.id)
    state = dict(final.state) if final else {}
    raw = state.get("claim_decision")
    decision = ClaimDecision.model_validate(raw) if raw else None
    return WorkflowRunResult(decision=decision, state=state, events=events, final_message=final_message)

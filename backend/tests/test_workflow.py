"""Phase 3 tests: Google ADK 2.0 claim-settlement Graph Workflow.

The real ADK `Workflow` / `Runner` / `LlmAgent` / `FunctionTool` machinery runs end to
end; only the Gemini model is replaced by scripted `BaseLlm` doubles that return the
specialists' ideal structured outputs.
"""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from google.adk.agents import LlmAgent
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet
from google.adk.workflow import JoinNode, Workflow
from google.genai import Client, _transformers, types

from agents.claim_settlement.specialists import (
    DAMAGE_STATE_KEY,
    FRAUD_STATE_KEY,
    INVOICE_STATE_KEY,
)
from agents.claim_settlement.tools import (
    FRAUD_TOOL_NAMES,
    RECYCLED_PHOTO_SHA256,
    InMemoryFraudDataProvider,
    SeedReferenceRepository,
    build_fraud_tools,
    parse_claim_message,
    resolve_media_part,
    sha256_hex,
)
from agents.claim_settlement.workflow import (
    check_eligibility,
    claim_message,
    evaluate_routing,
)
from backend.app.config import Settings
from backend.app.rules.indian_motor_engine import settle_claim
from backend.app.schemas.claim_schemas import (
    ClaimStatus,
    ClaimSubmission,
    DamageAssessmentOutput,
    FraudAssessmentOutput,
    InvoiceExtractionOutput,
    PayoutChannel,
    RoutingDecision,
)
from backend.tests.fixtures.indian_claims_fixtures import (
    ALL_SCENARIOS,
    EVAL_SET_PATH,
    SCENARIO_A,
    SCENARIO_B,
    SCENARIO_C,
    SCENARIO_D,
    SCENARIO_E,
    ClaimScenario,
    build_eval_set,
    build_harness,
    eval_set_json,
    run_scenario,
)

AGENTS_DIR = Path(__file__).resolve().parents[2] / "agents"
SPECIALISTS = ("DamageVisionAgent", "InvoiceDocumentAgent", "FraudRiskAgent")


def _function_calls(events: list) -> list[types.FunctionCall]:
    return [fc for e in events for fc in e.get_function_calls()]


# =============================================================================
# adk web / adk eval compatibility
# =============================================================================


def test_root_agent_loads_via_adk_agent_loader() -> None:
    loader = AgentLoader(str(AGENTS_DIR))
    assert "claim_settlement" in loader.list_agents()
    root = loader.load_agent("claim_settlement")
    assert isinstance(root, Workflow)
    assert root.name == "claim_settlement_workflow"

    names = {n.name for n in root.graph.nodes}
    assert set(SPECIALISTS) <= names
    assert {"intake_claim", "settle_and_route", "approve_stp_payout", "escalate_to_surveyor", "reject_claim"} <= names
    assert any(isinstance(n, JoinNode) for n in root.graph.nodes)

    routes = {(e.from_node.name, e.to_node.name): e.route for e in root.graph.edges}
    assert routes[("settle_and_route", "approve_stp_payout")] == "STP_APPROVE"
    assert routes[("settle_and_route", "escalate_to_surveyor")] == "HITL_ESCALATE"
    assert routes[("settle_and_route", "reject_claim")] == "REJECTED"
    assert routes[("intake_claim", "prepare_damage_evidence")] == "VALID"
    assert routes[("intake_claim", "prepare_invoice_document")] == "VALID"


def test_specialists_are_typed_gemini_flash_agents() -> None:
    root = AgentLoader(str(AGENTS_DIR)).load_agent("claim_settlement")
    agents = {n.name: n for n in root.graph.nodes if isinstance(n, LlmAgent)}
    assert set(agents) == set(SPECIALISTS)
    expected = {
        "DamageVisionAgent": (DamageAssessmentOutput, DAMAGE_STATE_KEY),
        "InvoiceDocumentAgent": (InvoiceExtractionOutput, INVOICE_STATE_KEY),
        "FraudRiskAgent": (FraudAssessmentOutput, FRAUD_STATE_KEY),
    }
    for name, (schema, key) in expected.items():
        agent = agents[name]
        assert agent.model == "gemini-2.5-flash"
        assert agent.output_schema is schema
        assert agent.output_key == key
        assert agent.include_contents == "none"
        assert agent.generate_content_config.temperature == 0.0
    fraud_tools = [getattr(t, "__name__", getattr(t, "name", "")) for t in agents["FraudRiskAgent"].tools]
    assert fraud_tools == list(FRAUD_TOOL_NAMES)
    assert not agents["DamageVisionAgent"].tools and not agents["InvoiceDocumentAgent"].tools


@pytest.mark.parametrize("vertexai", [True, False])
@pytest.mark.parametrize("schema", [DamageAssessmentOutput, InvoiceExtractionOutput, FraudAssessmentOutput])
def test_output_schemas_convert_to_gemini_response_schema(schema: type, vertexai: bool) -> None:
    client = (
        Client(vertexai=True, project="auto-claim-ai-india-dev", location="asia-south1")
        if vertexai
        else Client(api_key="test-key")
    )
    converted = _transformers.t_schema(client._api_client, schema)
    assert converted.properties


def test_eval_set_is_valid_and_covers_required_scenarios() -> None:
    eval_set = EvalSet.model_validate_json(EVAL_SET_PATH.read_text(encoding="utf-8"))
    ids = {c.eval_id for c in eval_set.eval_cases}
    assert {
        "A_minor_bumper_scuff_stp",
        "B_inflated_invoice_rate_card_cap",
        "D_recycled_photo_fraud_siu",
    } <= ids
    for case in eval_set.eval_cases:
        assert case.session_input and case.session_input.app_name == "claim_settlement"
        invocation = case.conversation[0]
        ClaimSubmission.model_validate_json(invocation.user_content.parts[0].text)
        assert "DECISION:" in invocation.final_response.parts[0].text

    config = EvalConfig.model_validate_json(
        (EVAL_SET_PATH.parent / "test_config.json").read_text(encoding="utf-8")
    )
    assert "tool_trajectory_avg_score" in config.criteria
    assert "response_match_score" in config.criteria


async def test_eval_set_is_in_sync_with_fixtures() -> None:
    regenerated = json.loads(eval_set_json(await build_eval_set()))
    on_disk = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    assert on_disk == regenerated, (
        "eval_set.json is stale: run `uv run python -m backend.tests.fixtures.indian_claims_fixtures`"
    )


# =============================================================================
# End-to-end scenarios
# =============================================================================


@pytest.mark.parametrize("scenario", ALL_SCENARIOS, ids=lambda s: s.scenario_id)
async def test_scenario_end_to_end(scenario: ClaimScenario) -> None:
    result, harness = await run_scenario(scenario)
    decision = result.decision
    assert decision is not None, result.final_message
    assert decision.decision is scenario.expected_decision
    assert decision.status is scenario.expected_status
    assert decision.siu_referral is scenario.expected_siu
    assert decision.net_payable_inr == scenario.expected_net_payable_inr
    for fragment in scenario.expected_reason_fragments:
        assert any(fragment in r for r in decision.reasons), (fragment, decision.reasons)
    assert result.final_message and f"DECISION: {scenario.expected_decision.value}" in result.final_message

    visited = result.visited_nodes
    if scenario.uses_specialists:
        assert set(SPECIALISTS) <= set(visited)
        calls = [(fc.name, fc.args) for fc in _function_calls(result.events) if fc.name in FRAUD_TOOL_NAMES]
        assert calls == harness.expected_tool_calls
        assert set(harness.fraud_llm.tool_results) == set(FRAUD_TOOL_NAMES)
        assert decision.audit_payload["rule_version"] == "IN-MOTOR-TARIFF-2026.1"
        assert decision.audit_payload["model_version"] == "fake-gemini-damage,fake-gemini-invoice,fake-gemini-fraud"
        assert decision.audit_payload["line_explanations"]
    else:
        assert not set(SPECIALISTS) & set(visited)
        assert harness.damage_llm.requests == [] and harness.fraud_llm.requests == []


async def test_stp_payout_comes_from_rule_engine_not_llm() -> None:
    result, _ = await run_scenario(SCENARIO_B)
    decision = result.decision
    assert decision and decision.payout and decision.settlement
    reference = SeedReferenceRepository().get_claim_reference("BDGI/MOT/2026/000102")
    invoice = InvoiceExtractionOutput.model_validate(SCENARIO_B.invoice)
    from agents.claim_settlement.workflow import invoice_lines

    direct = settle_claim(
        lines=invoice_lines(invoice),
        policy=reference.policy_coverage(),
        vehicle=reference.vehicle_profile(),
        accident_date=date(2026, 5, 20),
        rate_card=reference.rate_card,
    )
    assert decision.settlement == direct
    assert decision.payout.channel is PayoutChannel.UPI
    assert decision.payout.amount_inr == Decimal("38850.60")
    assert decision.payout.upi_vpa == "kavya.reddy@ybl"
    bumper = decision.settlement.line_items[1]
    assert bumper.rate_card_capped and bumper.allowed_amount_inr == Decimal("6400.00")


async def test_stp_message_and_state() -> None:
    result, _ = await run_scenario(SCENARIO_A)
    assert result.final_message.splitlines()[0] == (
        "CLAIM CLM-IND-2026-001 | DECISION: STP_APPROVE | STATUS: STP_APPROVED"
    )
    assert "Net payable: ₹10,800.00 (gross assessed ₹11,800.00, deductibles ₹1,000.00) via UPI to aarav.deshpande@okhdfcbank" in result.final_message
    for key in ("claim", "reference", DAMAGE_STATE_KEY, INVOICE_STATE_KEY, FRAUD_STATE_KEY, "settlement", "routing", "claim_decision", "audit_payload"):
        assert key in result.state, key
    json.dumps(result.state["claim_decision"])  # JSON-safe for Cloud SQL / session DB


async def test_hitl_brief_for_surveyor_copilot() -> None:
    result, _ = await run_scenario(SCENARIO_C)
    decision = result.decision
    assert decision and decision.payout is None
    brief = decision.surveyor_brief or ""
    assert "Tata Motors Nexon EV" in brief and "MH-01-DE-9012" in brief
    assert "Damage AI: SEVERE" in brief
    assert "provisional net ₹1,26,121.00" in brief
    assert "Routed to Surveyor queue; provisional AI assessment ₹1,26,121.00" in result.final_message


async def test_fraud_siu_brief() -> None:
    result, harness = await run_scenario(SCENARIO_D)
    decision = result.decision
    assert decision and decision.siu_referral
    assert "SIU referral required before any payment." in (decision.surveyor_brief or "")
    assert "SIU + Surveyor queue" in result.final_message
    hash_result = harness.fraud_llm.tool_results["check_image_hash_history"]
    assert hash_result["duplicate_found"] is True
    assert hash_result["matches"][0]["prior_claim_number"] == "CLM-IND-2025-0917"
    iib = harness.fraud_llm.tool_results["check_iib_claim_history"]
    assert iib["prior_claims_last_3_years"] == 2 and iib["ncb_consistent"] is False


# =============================================================================
# Deterministic guardrails override the LLM
# =============================================================================


async def test_recycled_photo_escalates_even_if_fraud_agent_misses_it() -> None:
    lenient = {**SCENARIO_D.fraud, "fraud_score": 0.05, "recommendation": "CLEAR", "signals": [],
               "duplicate_image_detected": False, "ncb_claim_consistent": True}
    harness = build_harness(SCENARIO_D, fraud_override=lenient)
    result, _ = await run_scenario(SCENARIO_D, harness)
    decision = result.decision
    assert decision and decision.decision is RoutingDecision.HITL_ESCALATE
    assert decision.siu_referral is True
    assert any("recycled damage photo" in r for r in decision.reasons)
    assert any("declared NCB 50% not supported" in r for r in decision.reasons)


async def test_insufficient_photos_block_stp() -> None:
    weak = {**SCENARIO_A.damage, "photos_sufficient": False, "overall_confidence": 0.6}
    result, _ = await run_scenario(SCENARIO_A, build_harness(SCENARIO_A, damage_override=weak))
    decision = result.decision
    assert decision and decision.decision is RoutingDecision.HITL_ESCALATE
    assert any("photos insufficient" in r for r in decision.reasons)
    assert any("confidence 0.60 below 0.80" in r for r in decision.reasons)


async def test_stp_limit_is_configurable() -> None:
    tight = Settings(_env_file=None, stp_max_payout_inr=Decimal("10000"))
    result, _ = await run_scenario(SCENARIO_A, settings=tight)
    decision = result.decision
    assert decision and decision.decision is RoutingDecision.HITL_ESCALATE
    assert any("exceeds STP limit ₹10,000.00" in r for r in decision.reasons)


async def test_recycled_photos_are_detected_across_claims() -> None:
    """A photo used in an approved claim is caught when re-used on a new claim."""
    first, harness = await run_scenario(SCENARIO_A)
    assert first.decision.decision is RoutingDecision.STP_APPROVE
    reused = {**SCENARIO_B.submission, "damage_photos": SCENARIO_A.submission["damage_photos"]}
    b_harness = build_harness(SCENARIO_B)
    b_harness.provider = harness.provider  # same photo archive
    b_harness.fraud_llm.tool_calls[0] = (
        "check_image_hash_history",
        {"image_sha256_hashes": [p["sha256"] for p in reused["damage_photos"]],
         "current_claim_number": "CLM-IND-2026-002"},
    )
    second, _ = await run_scenario(SCENARIO_B, b_harness, submission_override=reused)
    assert second.decision.decision is RoutingDecision.HITL_ESCALATE
    assert any("matches prior claim CLM-IND-2026-001" in r for r in second.decision.reasons)


# =============================================================================
# Intake / eligibility
# =============================================================================


async def test_missing_invoice_escalates_without_calling_gemini() -> None:
    submission = {k: v for k, v in SCENARIO_A.submission.items() if k != "garage_invoice_text"}
    result, harness = await run_scenario(SCENARIO_A, submission_override=submission)
    decision = result.decision
    assert decision and decision.decision is RoutingDecision.HITL_ESCALATE
    assert any("GST invoice not submitted" in r for r in decision.reasons)
    assert harness.damage_llm.requests == [] and harness.invoice_llm.requests == []


async def test_registration_mismatch_rejected() -> None:
    submission = {**SCENARIO_A.submission, "registration_number": "KA-05-MN-7732"}
    result, _ = await run_scenario(SCENARIO_A, submission_override=submission)
    assert result.decision and result.decision.decision is RoutingDecision.REJECTED
    assert "is not insured under policy" in result.decision.reasons[0]


async def test_invalid_message_explains_format() -> None:
    from agents.claim_settlement.workflow import build_claim_settlement_workflow, run_claim_workflow

    workflow = build_claim_settlement_workflow(
        damage_model=build_harness(SCENARIO_A).damage_llm,
        invoice_model=build_harness(SCENARIO_A).invoice_llm,
        fraud_model=build_harness(SCENARIO_A).fraud_llm,
    )
    result = await run_claim_workflow(
        workflow, types.Content(role="user", parts=[types.Part(text="my car got scratched, please help")])
    )
    assert result.decision is None
    assert result.final_message and "Could not register the claim" in result.final_message


def _submission(**overrides: object) -> ClaimSubmission:
    return ClaimSubmission.model_validate({**SCENARIO_A.submission, **overrides})


def test_eligibility_rules() -> None:
    repo = SeedReferenceRepository()
    baleno = repo.get_claim_reference("BDGI/MOT/2026/000101")
    ok = check_eligibility(_submission(), baleno, photo_count=2, has_invoice=True)
    assert ok.eligible and ok.hitl_flags == []

    other_driver = check_eligibility(
        _submission(driver_dl_number="MH1420180011223"), baleno, photo_count=2, has_invoice=True
    )
    assert other_driver.eligible
    assert "Parivahan DL verification required" in other_driver.hitl_flags[0]

    other_vpa = check_eligibility(
        _submission(payout_upi_vpa="someone.else@ybl"), baleno, photo_count=2, has_invoice=True
    )
    assert any("differs from the KYC-registered VPA" in f for f in other_vpa.hitl_flags)

    expired = baleno.model_copy(update={"insured_dl_valid_until": date(2026, 6, 30)})
    rejected = check_eligibility(_submission(), expired, photo_count=2, has_invoice=True)
    assert rejected.decision is RoutingDecision.REJECTED
    assert "expired on 2026-06-30" in rejected.reasons[0]

    unknown = check_eligibility(_submission(), None, photo_count=2, has_invoice=True)
    assert unknown.decision is RoutingDecision.REJECTED

    no_photos = check_eligibility(_submission(), baleno, photo_count=0, has_invoice=True)
    assert no_photos.eligible and "no damage photos submitted" in no_photos.hitl_flags


def _routing(**changes: object):
    repo = SeedReferenceRepository()
    ref = repo.get_claim_reference("BDGI/MOT/2026/000101")
    damage = DamageAssessmentOutput.model_validate(changes.pop("damage", SCENARIO_A.damage))
    invoice = InvoiceExtractionOutput.model_validate(changes.pop("invoice", SCENARIO_A.invoice))
    fraud = FraudAssessmentOutput.model_validate(changes.pop("fraud", SCENARIO_A.fraud))
    from agents.claim_settlement.workflow import invoice_lines

    settlement = settle_claim(
        lines=invoice_lines(invoice),
        policy=ref.policy_coverage(),
        vehicle=ref.vehicle_profile(),
        accident_date=date(2026, 12, 10),
        rate_card=ref.rate_card,
    )
    return evaluate_routing(
        submission=_submission(),
        reference=ref,
        damage=damage,
        invoice=invoice,
        fraud=fraud,
        settlement=settlement,
        duplicate_matches=[],
        ncb_consistent=True,
        intake_flags=[],
        photo_count=2,
        settings=Settings(_env_file=None),
    )


def test_routing_green_lane_baseline() -> None:
    outcome = _routing()
    assert outcome.decision is RoutingDecision.STP_APPROVE
    assert outcome.siu_referral is False


def test_routing_flags_invoice_tampering_and_unseen_parts() -> None:
    tampered = {**SCENARIO_A.invoice, "printed_subtotal_inr": 12440.0}
    outcome = _routing(invoice=tampered)
    assert outcome.decision is RoutingDecision.HITL_ESCALATE
    assert any("printed subtotal ₹12,440.00 differs from line items ₹9,440.00" in r for r in outcome.reasons)

    extra_part = dict(SCENARIO_A.invoice)
    extra_part["line_items"] = [
        *SCENARIO_A.invoice["line_items"],
        {"description": "Bonnet", "item_type": "PART", "part_code": "MSB-BNET", "material_category": "METAL",
         "hsn_sac_code": "8708", "quantity": 1, "unit_price_inr": 9800.0, "gst_rate_percent": 28},
    ]
    extra_part["printed_subtotal_inr"] = 19240.0
    outcome = _routing(invoice=extra_part)
    assert any("invoice bills parts not seen in damage evidence: MSB-BNET" in r for r in outcome.reasons)

    wrong_vehicle = {**SCENARIO_A.invoice, "vehicle_registration_number": "MH 12 ZZ 0001"}
    outcome = _routing(invoice=wrong_vehicle)
    assert any("invoice is billed to MH-12-ZZ-0001" in r for r in outcome.reasons)


def test_routing_flood_and_water_ingress() -> None:
    damage = {**SCENARIO_A.damage, "water_ingress_suspected": True}
    outcome = _routing(damage=damage)
    assert outcome.decision is RoutingDecision.HITL_ESCALATE
    assert any("no Engine Protect add-on" in r for r in outcome.reasons)


def test_routing_fraud_review_band() -> None:
    fraud = {**SCENARIO_A.fraud, "fraud_score": 0.5, "recommendation": "REVIEW"}
    outcome = _routing(fraud=fraud)
    assert outcome.decision is RoutingDecision.HITL_ESCALATE and outcome.siu_referral is False
    assert "FraudRiskAgent recommends manual review" in outcome.reasons


# =============================================================================
# Tools & evidence handling
# =============================================================================


def test_fraud_tools_are_deterministic() -> None:
    check_hash, check_weather, check_iib = build_fraud_tools(InMemoryFraudDataProvider())

    dup = check_hash([RECYCLED_PHOTO_SHA256, "0" * 64], "CLM-IND-2026-004")
    assert dup["duplicate_found"] is True and dup["checked_hashes"] == 2
    assert dup["matches"][0]["prior_registration_number"] == "MH-04-KL-2290"
    assert check_hash([RECYCLED_PHOTO_SHA256], "CLM-IND-2025-0917")["duplicate_found"] is False

    flood = check_weather("400070", "2026-07-15")
    assert flood["imd_alert"] == "RED" and flood["heavy_rainfall_corroborated"] is True
    assert flood["flood_prone_locality"] is True
    dry = check_weather("411045", "2026-12-10")
    assert dry["imd_alert"] == "NONE" and dry["heavy_rainfall_corroborated"] is False

    city = check_iib("dl 3c ca 5678", 50, "2026-12-05")
    assert city["prior_claims_last_3_years"] == 2
    assert city["eligible_ncb_percent"] == 0 and city["ncb_consistent"] is False
    baleno = check_iib("MH-12-XY-4821", 20, "2026-12-10")
    assert baleno["prior_claims_last_3_years"] == 0 and baleno["ncb_consistent"] is True


async def test_multimodal_attachments_reach_damage_agent(tmp_path: Path) -> None:
    photo_bytes = b"\xff\xd8\xff\xe0fake-jpeg-front-bumper"
    local_photo = tmp_path / "front.jpg"
    local_photo.write_bytes(photo_bytes)
    attached_bytes = b"\x89PNG\r\n\x1a\nfake-png-fog-lamp"
    submission = dict(SCENARIO_A.submission)
    submission["damage_photos"] = [
        {**SCENARIO_A.submission["damage_photos"][0], "uri": str(local_photo), "sha256": sha256_hex(photo_bytes)}
    ]
    attachment = types.Part.from_bytes(data=attached_bytes, mime_type="image/png")
    invoice_pdf = types.Part.from_bytes(data=b"%PDF-1.7 fake invoice", mime_type="application/pdf")

    harness = build_harness(SCENARIO_A)
    hashes = [sha256_hex(photo_bytes), sha256_hex(attached_bytes)]
    harness.fraud_llm.tool_calls[0] = (
        "check_image_hash_history",
        {"image_sha256_hashes": hashes, "current_claim_number": "CLM-IND-2026-001"},
    )
    result, _ = await run_scenario(
        SCENARIO_A, harness, attachments=[attachment, invoice_pdf], submission_override=submission
    )

    vision_parts = harness.damage_llm.requests[0].contents[-1].parts
    blobs = [p.inline_data.data for p in vision_parts if p.inline_data]
    assert blobs == [photo_bytes, attached_bytes]
    assert "MSB-FBMP | Front Bumper | RUBBER_PLASTIC_NYLON" in vision_parts[0].text

    invoice_parts = harness.invoice_llm.requests[0].contents[-1].parts
    assert [p.inline_data.mime_type for p in invoice_parts if p.inline_data] == ["application/pdf"]
    assert result.state["image_hashes"] == hashes
    assert result.decision and result.decision.decision is RoutingDecision.STP_APPROVE


def test_parse_claim_message_accepts_fenced_json() -> None:
    text = "Please settle:\n```json\n" + json.dumps(SCENARIO_A.submission) + "\n```"
    parsed = parse_claim_message(types.Content(role="user", parts=[types.Part(text=text)]))
    assert parsed.submission.claim_number == "CLM-IND-2026-001"
    assert parsed.all_photo_hashes == [p["sha256"] for p in SCENARIO_A.submission["damage_photos"]]


def test_resolve_media_part_schemes(tmp_path: Path) -> None:
    mock = Settings(_env_file=None, local_mock_mode=True, local_storage_dir=tmp_path)
    obj = tmp_path / "claim-docs" / "CLM-1" / "front.jpg"
    obj.parent.mkdir(parents=True)
    obj.write_bytes(b"jpeg")
    local = resolve_media_part("gs://claim-docs/CLM-1/front.jpg", "image/jpeg", settings=mock)
    assert local is not None and local.inline_data.data == b"jpeg"
    assert resolve_media_part("gs://claim-docs/missing.jpg", "image/jpeg", settings=mock) is None

    cloud = Settings(_env_file=None, local_mock_mode=False, app_env="staging")
    remote = resolve_media_part("gs://claim-docs/CLM-1/front.jpg", "image/jpeg", settings=cloud)
    assert remote is not None and remote.file_data.file_uri == "gs://claim-docs/CLM-1/front.jpg"
    assert resolve_media_part("fnol-app://CLM-1/front.jpg", "image/jpeg", settings=mock) is None
    assert resolve_media_part(None, "image/jpeg", settings=mock) is None


def test_claim_message_round_trip() -> None:
    message = claim_message(ClaimSubmission.model_validate(SCENARIO_E.submission))
    parsed = parse_claim_message(message)
    assert parsed.submission.claim_number == "CLM-IND-2026-005"
    assert parsed.submission.incident_at.isoformat() == "2026-01-15T11:00:00+05:30"


async def test_each_specialist_receives_only_its_prepared_input() -> None:
    """Regression: node outputs must reach the agents (not the raw FNOL user message)."""
    result, harness = await run_scenario(SCENARIO_B)
    assert result.decision is not None

    def only_content(llm) -> types.Content:
        contents = llm.requests[0].contents
        assert len(contents) == 1, [c.parts[0].text[:60] for c in contents]
        return contents[0]

    damage_text = only_content(harness.damage_llm).parts[0].text
    assert damage_text.startswith("Claim number: CLM-IND-2026-002")
    assert "HYC-FDRR | Front Door Shell RH | METAL" in damage_text
    assert "Front right door outer panel dented" in damage_text

    invoice_text = only_content(harness.invoice_llm).parts[0].text
    assert "Garage invoice text (OCR):" in invoice_text and "AH/KOR/2026/1187" in invoice_text

    fraud_text = only_content(harness.fraud_llm).parts[0].text
    assert "Tool arguments (use exactly):" in fraud_text
    assert '"claimed_ncb_percent": 35' in fraud_text
    assert "DamageVisionAgent: severity MODERATE" in fraud_text

    for llm in (harness.damage_llm, harness.invoice_llm, harness.fraud_llm):
        assert '"policy_number"' not in only_content(llm).parts[0].text  # raw FNOL JSON not leaked

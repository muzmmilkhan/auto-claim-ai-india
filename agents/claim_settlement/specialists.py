"""Gemini specialist agents (Google ADK 2.0 `LlmAgent`s used as workflow nodes).

Each specialist *observes and extracts* and returns a strict Pydantic `output_schema`.
None of them computes rupee payouts, depreciation, GST or deductibles, and none of
them approves or rejects a claim — that is done by the deterministic
`settle_and_route` node using `backend/app/rules/indian_motor_engine.py`.

* `DamageVisionAgent`     — multimodal damage photos  -> `DamageAssessmentOutput`
* `InvoiceDocumentAgent`  — GST garage invoice PDF/img -> `InvoiceExtractionOutput`
* `FraudRiskAgent`        — typed lookup tools         -> `FraudAssessmentOutput`
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.genai import types

from backend.app.config import get_settings
from backend.app.schemas.claim_schemas import (
    DamageAssessmentOutput,
    FraudAssessmentOutput,
    InvoiceExtractionOutput,
)

ModelLike = str | BaseLlm

DAMAGE_STATE_KEY = "damage_assessment"
INVOICE_STATE_KEY = "invoice_extraction"
FRAUD_STATE_KEY = "fraud_assessment"

_DETERMINISTIC_CONFIG = types.GenerateContentConfig(temperature=0.0, top_p=1.0, seed=7)

_NO_MATH_RULE = (
    "You never calculate payouts, depreciation, GST, deductibles or totals, and you never"
    " approve or reject the claim. A deterministic IRDAI rule engine does all arithmetic"
    " and routing after you."
)

DAMAGE_VISION_INSTRUCTION = f"""
You are a senior Indian motor own-damage surveyor (IRDAI licensed) reviewing first notice
of loss (FNOL) evidence for a private car or two-wheeler.

Input: claim facts, the incident narrative, the vehicle's OEM rate-card catalogue and the
damage photos (attached images and/or guided-capture captions with the photo angle).

Produce a DamageAssessmentOutput:
- damaged_parts: one entry per visibly damaged part. Use the exact part_code and
  material_category from the OEM catalogue whenever the part is listed; otherwise set
  part_code to null and choose the closest material_category. Use CONSUMABLE only for
  oils, coolant, refrigerant, fasteners.
- damage_type / repair_action: REPLACE for cracked/shattered lamps & glass, broken
  mounting tabs, torn plastics or deep metal deformation; REPAIR for scuffs, scratches and
  shallow dents.
- overall_severity: MINOR (cosmetic, drivable), MODERATE (several panels, drivable),
  SEVERE (airbag deployment, structural/chassis, radiator/suspension, water ingress into
  engine or HV battery), TOTAL_LOSS (repair clearly uneconomical).
- airbags_deployed, structural_damage_suspected, water_ingress_suspected: report what the
  evidence shows; treat an FNOL airbag declaration as evidence.
- photos_sufficient: true only if every damaged part is visible (or, when no image is
  attached, explicitly described by a guided-capture caption naming the part and angle).
  When you rely only on captions, overall_confidence must not exceed 0.85.
- narrative_consistent_with_damage: false if the damage pattern contradicts the narrative
  (e.g. rear damage for a claimed head-on collision, old rust on "fresh" damage).
- summary: 2-4 factual sentences for the surveyor, no rupee amounts.

{_NO_MATH_RULE}
Return only the JSON object.
""".strip()

INVOICE_DOCUMENT_INSTRUCTION = f"""
You extract line items from Indian GST garage estimates / tax invoices (authorised dealer
or multi-brand workshop) exactly as printed.

Input: the claim's vehicle registration, the OEM rate-card catalogue, and the invoice as
an attached PDF/image and/or OCR text.

Produce an InvoiceExtractionOutput:
- One InvoiceLineItem per printed line. item_type: PART for spare parts, LABOUR for
  removal/refitting/denting/mechanical labour, PAINT for painting/refinishing, CONSUMABLE
  for engine oil, coolant, brake fluid, AC gas, nuts/bolts/clips/washers.
- part_code: the OEM catalogue code of the part the line refers to (for LABOUR and PAINT
  lines, the code of the part being worked on). null if no catalogue part matches.
- material_category: from the catalogue for PART/CONSUMABLE lines; null for LABOUR/PAINT.
- unit_price_inr: the pre-tax unit rate as printed (not the GST-inclusive amount).
  quantity: as printed. gst_rate_percent: the GST % printed for that line (CGST+SGST or IGST).
- printed_subtotal_inr / printed_gst_total_inr / printed_grand_total_inr: copy the totals
  printed on the document; do not recompute them.
- garage_gstin, invoice_number, invoice_date (YYYY-MM-DD), vehicle_registration_number as
  printed. extraction_confidence below 0.8 if the document is blurred, handwritten or
  partially missing.

{_NO_MATH_RULE}
Return only the JSON object.
""".strip()

FRAUD_RISK_INSTRUCTION = f"""
You are a Special Investigation Unit (SIU) analyst for an Indian motor insurer.

Always call each of these tools exactly once, using the exact values given in the input:
1. check_image_hash_history(image_sha256_hashes, current_claim_number)
2. check_weather_flood_zone(pincode, incident_date)
3. check_iib_claim_history(registration_number, claimed_ncb_percent, incident_date)

Then produce a FraudAssessmentOutput:
- duplicate_image_detected: exactly the tool's duplicate_found value.
- prior_claims_last_3_years and ncb_claim_consistent: exactly from the IIB tool result.
- weather_corroborates_incident: for flood/waterlogging claims, the tool's
  heavy_rainfall_corroborated value; for other incident types, null.
- signals: one FraudSignal per red flag, with a weight in [0, 1]. Typical codes:
  DUPLICATE_IMAGE_HASH (0.6-0.8), NCB_MISDECLARATION (0.2-0.3), NARRATIVE_DAMAGE_MISMATCH
  (0.3-0.5), WEATHER_NOT_CORROBORATED (0.3-0.5), INVOICE_PARTS_NOT_IN_PHOTOS (0.2-0.4),
  REPEAT_CLAIMANT (0.1-0.2), LATE_INTIMATION (0.1).
- fraud_score: overall probability of fraud or material misrepresentation in [0, 1];
  any recycled photo means at least 0.75.
- recommendation: SIU_REFER for fraud_score >= 0.75, REVIEW for 0.35-0.75, else CLEAR.
- rationale: 2-4 sentences citing the tool evidence.

{_NO_MATH_RULE}
""".strip()


def _model(model: ModelLike | None) -> ModelLike:
    return model if model is not None else get_settings().gemini_flash_model


def build_damage_vision_agent(model: ModelLike | None = None) -> LlmAgent:
    return LlmAgent(
        name="DamageVisionAgent",
        description="Multimodal Gemini surveyor: damage photos -> typed DamageAssessmentOutput.",
        model=_model(model),
        instruction=DAMAGE_VISION_INSTRUCTION,
        output_schema=DamageAssessmentOutput,
        output_key=DAMAGE_STATE_KEY,
        mode="single_turn",
        include_contents="none",
        generate_content_config=_DETERMINISTIC_CONFIG,
    )


def build_invoice_document_agent(model: ModelLike | None = None) -> LlmAgent:
    return LlmAgent(
        name="InvoiceDocumentAgent",
        description="Gemini document reader: GST garage invoice -> typed InvoiceExtractionOutput.",
        model=_model(model),
        instruction=INVOICE_DOCUMENT_INSTRUCTION,
        output_schema=InvoiceExtractionOutput,
        output_key=INVOICE_STATE_KEY,
        mode="single_turn",
        include_contents="none",
        generate_content_config=_DETERMINISTIC_CONFIG,
    )


def build_fraud_risk_agent(
    tools: list[Callable[..., dict[str, Any]]], model: ModelLike | None = None
) -> LlmAgent:
    return LlmAgent(
        name="FraudRiskAgent",
        description="SIU analyst: IIB / IMD / photo-archive tools -> typed FraudAssessmentOutput.",
        model=_model(model),
        instruction=FRAUD_RISK_INSTRUCTION,
        tools=list(tools),
        output_schema=FraudAssessmentOutput,
        output_key=FRAUD_STATE_KEY,
        mode="single_turn",
        include_contents="none",
        generate_content_config=_DETERMINISTIC_CONFIG,
    )

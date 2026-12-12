"""Indian motor-claim scenarios, scripted Gemini doubles and the ADK eval-set builder.

Each `ClaimScenario` carries a realistic FNOL submission (RC/DL/policy from the seed
fleet, guided-capture photo metadata, GST garage-invoice text), the *ideal* structured
outputs of the three Gemini specialists, and the expected deterministic outcome.

* Tests run the real ADK Graph Workflow with `StaticJsonLlm` / `ScriptedFraudLlm`
  doubles so every node, tool and routing edge executes without network access.
* `agents/claim_settlement/eval_set.json` is generated from the same scenarios
  (expected final responses are the workflow's deterministic messages)::

      uv run python -m backend.tests.fixtures.indian_claims_fixtures
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from google.adk.evaluation.eval_case import EvalCase, IntermediateData, Invocation, SessionInput
from google.adk.evaluation.eval_set import EvalSet
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import PrivateAttr

from agents.claim_settlement.tools import RECYCLED_PHOTO_SHA256, InMemoryFraudDataProvider
from agents.claim_settlement.workflow import (
    ClaimWorkflowDependencies,
    WorkflowRunResult,
    build_claim_settlement_workflow,
    claim_message,
    run_claim_workflow,
)
from backend.app.config import Settings
from backend.app.schemas.claim_schemas import ClaimStatus, RoutingDecision

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EVAL_SET_PATH = PROJECT_ROOT / "agents" / "claim_settlement" / "eval_set.json"
EVAL_APP_NAME = "claim_settlement"


def photo_sha256(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


# =============================================================================
# Scripted Gemini doubles (BaseLlm) — no network, deterministic
# =============================================================================


class StaticJsonLlm(BaseLlm):
    """Returns one fixed JSON payload (the specialist's structured output)."""

    payload: dict[str, Any]
    _requests: list[LlmRequest] = PrivateAttr(default_factory=list)

    @property
    def requests(self) -> list[LlmRequest]:
        return self._requests

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self._requests.append(llm_request)
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=json.dumps(self.payload))])
        )


class ScriptedFraudLlm(BaseLlm):
    """Calls every fraud tool once, then returns the payload via `set_model_response`."""

    tool_calls: list[tuple[str, dict[str, Any]]]
    payload: dict[str, Any]
    _requests: list[LlmRequest] = PrivateAttr(default_factory=list)
    _tool_results: dict[str, dict[str, Any]] = PrivateAttr(default_factory=dict)

    @property
    def requests(self) -> list[LlmRequest]:
        return self._requests

    @property
    def tool_results(self) -> dict[str, dict[str, Any]]:
        return self._tool_results

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self._requests.append(llm_request)
        last = llm_request.contents[-1] if llm_request.contents else None
        responses = [p.function_response for p in (last.parts or [])] if last else []
        responses = [r for r in responses if r is not None]
        if not responses:
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(function_call=types.FunctionCall(name=name, args=args))
                        for name, args in self.tool_calls
                    ],
                )
            )
            return
        for response in responses:
            self._tool_results[response.name or ""] = dict(response.response or {})
        declared = {
            fd.name
            for tool in (llm_request.config.tools or [])
            for fd in (tool.function_declarations or [])
        }
        if "set_model_response" in declared:
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(name="set_model_response", args=self.payload)
                        )
                    ],
                )
            )
            return
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=json.dumps(self.payload))])
        )


# =============================================================================
# Scenarios
# =============================================================================


@dataclass
class ClaimScenario:
    scenario_id: str
    title: str
    submission: dict[str, Any]
    damage: dict[str, Any] | None
    invoice: dict[str, Any] | None
    fraud: dict[str, Any] | None
    expected_decision: RoutingDecision
    expected_status: ClaimStatus
    expected_net_payable_inr: Decimal | None
    expected_reason_fragments: list[str] = field(default_factory=list)
    expected_siu: bool = False
    uses_specialists: bool = True

    @property
    def claim_number(self) -> str:
        return self.submission["claim_number"]

    def photo_hashes(self) -> list[str]:
        return [p["sha256"] for p in self.submission.get("damage_photos", [])]

    def fraud_tool_calls(self, reference_ncb_percent: int) -> list[tuple[str, dict[str, Any]]]:
        incident_date = self.submission["incident_at"][:10]
        return [
            (
                "check_image_hash_history",
                {"image_sha256_hashes": self.photo_hashes(), "current_claim_number": self.claim_number},
            ),
            (
                "check_weather_flood_zone",
                {"pincode": self.submission["incident_pincode"], "incident_date": incident_date},
            ),
            (
                "check_iib_claim_history",
                {
                    "registration_number": self.submission["registration_number"],
                    "claimed_ncb_percent": reference_ncb_percent,
                    "incident_date": incident_date,
                },
            ),
        ]


def _part(name: str, code: str | None, material: str, damage_type: str, action: str,
          severity: str, confidence: float) -> dict[str, Any]:
    return {
        "part_name": name,
        "part_code": code,
        "material_category": material,
        "damage_type": damage_type,
        "repair_action": action,
        "severity": severity,
        "confidence": confidence,
    }


def _line(description: str, item_type: str, code: str | None, material: str | None,
          hsn: str, price: float, gst: float, qty: float = 1) -> dict[str, Any]:
    return {
        "description": description,
        "item_type": item_type,
        "part_code": code,
        "material_category": material,
        "hsn_sac_code": hsn,
        "quantity": qty,
        "unit_price_inr": price,
        "gst_rate_percent": gst,
    }


def _clean_fraud(prior: int = 0, rationale: str = "No duplicate photos, no adverse IIB history; incident consistent.") -> dict[str, Any]:
    return {
        "fraud_score": 0.06 if prior == 0 else 0.1,
        "recommendation": "CLEAR",
        "signals": [],
        "duplicate_image_detected": False,
        "weather_corroborates_incident": None,
        "prior_claims_last_3_years": prior,
        "ncb_claim_consistent": True,
        "rationale": rationale,
    }


# ---- Scenario A — Green Lane STP (Baleno, Zero-Dep + Consumables) -------------

SCENARIO_A = ClaimScenario(
    scenario_id="A_minor_bumper_scuff_stp",
    title="Minor front bumper scuff + cracked fog lamp — Green Lane instant UPI payout",
    submission={
        "claim_number": "CLM-IND-2026-001",
        "policy_number": "BDGI/MOT/2026/000101",
        "registration_number": "MH-12-XY-4821",
        "incident_type": "COLLISION",
        "incident_at": "2026-12-10T09:30:00+05:30",
        "incident_city": "Pune",
        "incident_pincode": "411045",
        "incident_narrative": (
            "While reversing out of a basement parking slot at Baner, the front bumper scraped a "
            "concrete pillar. The bumper's lower clips broke and the left fog lamp lens cracked. "
            "No injuries, car is drivable."
        ),
        "driver_dl_number": "MH1220150034521",
        "airbags_deployed": False,
        "vehicle_drivable": True,
        "payout_upi_vpa": "aarav.deshpande@okhdfcbank",
        "damage_photos": [
            {
                "uri": "fnol-app://CLM-IND-2026-001/front_left_45.jpg",
                "mime_type": "image/jpeg",
                "sha256": photo_sha256("CLM-IND-2026-001/front_left_45.jpg"),
                "angle": "front-left 45°",
                "caption": "Front bumper lower lip scuffed with white paint transfer ~20 cm; two lower "
                "mounting clips broken, bumper sagging on LH side.",
            },
            {
                "uri": "fnol-app://CLM-IND-2026-001/fog_lamp_closeup.jpg",
                "mime_type": "image/jpeg",
                "sha256": photo_sha256("CLM-IND-2026-001/fog_lamp_closeup.jpg"),
                "angle": "front-left close-up",
                "caption": "LH fog lamp lens cracked across; housing intact; no other panel damage.",
            },
        ],
        "garage_invoice_text": (
            "TAX INVOICE / ESTIMATE No: SSB/EST/26-27/04418 Date: 11-12-2026\n"
            "Sai Service Pvt Ltd (Maruti Suzuki Authorised Workshop), Baner Road, Pune 411045\n"
            "GSTIN: 27AAECS4471K1Z2 | Vehicle: MH-12-XY-4821 Maruti Suzuki Baleno Alpha\n"
            "1 | Bumper Front | HSN 8708 | Qty 1 | Rate 4,858.00 | GST 28%\n"
            "2 | Lamp Assy Fog LH | HSN 8512 | Qty 1 | Rate 1,750.00 | GST 28%\n"
            "3 | Painting - Front Bumper | SAC 998729 | Qty 1 | Rate 2,200.00 | GST 18%\n"
            "4 | Labour - R&R Front Bumper | SAC 998729 | Qty 1 | Rate 282.00 | GST 18%\n"
            "5 | Labour - Fog Lamp Fitting | SAC 998729 | Qty 1 | Rate 350.00 | GST 18%\n"
            "Taxable Value: 9,440.00 | CGST: 1,180.00 | SGST: 1,180.00 | Grand Total: 11,800.00"
        ),
    },
    damage={
        "overall_severity": "MINOR",
        "damaged_parts": [
            _part("Front Bumper", "MSB-FBMP", "RUBBER_PLASTIC_NYLON", "SCUFF", "REPLACE", "MINOR", 0.9),
            _part("Fog Lamp Assembly LH", "MSB-FOGL", "RUBBER_PLASTIC_NYLON", "CRACK", "REPLACE", "MINOR", 0.93),
        ],
        "airbags_deployed": False,
        "structural_damage_suspected": False,
        "water_ingress_suspected": False,
        "photos_sufficient": True,
        "narrative_consistent_with_damage": True,
        "overall_confidence": 0.85,
        "summary": "Low-speed frontal scrape: bumper scuffed with broken lower clips and LH fog lamp lens "
        "cracked. Cosmetic, drivable, consistent with a parking pillar impact.",
    },
    invoice={
        "garage_name": "Sai Service Pvt Ltd",
        "garage_gstin": "27AAECS4471K1Z2",
        "garage_city": "Pune",
        "invoice_number": "SSB/EST/26-27/04418",
        "invoice_date": "2026-12-11",
        "vehicle_registration_number": "MH-12-XY-4821",
        "line_items": [
            _line("Bumper Front", "PART", "MSB-FBMP", "RUBBER_PLASTIC_NYLON", "8708", 4858.0, 28),
            _line("Lamp Assy Fog LH", "PART", "MSB-FOGL", "RUBBER_PLASTIC_NYLON", "8512", 1750.0, 28),
            _line("Painting - Front Bumper", "PAINT", "MSB-FBMP", None, "998729", 2200.0, 18),
            _line("Labour - R&R Front Bumper", "LABOUR", "MSB-FBMP", None, "998729", 282.0, 18),
            _line("Labour - Fog Lamp Fitting", "LABOUR", "MSB-FOGL", None, "998729", 350.0, 18),
        ],
        "printed_subtotal_inr": 9440.0,
        "printed_gst_total_inr": 2360.0,
        "printed_grand_total_inr": 11800.0,
        "extraction_confidence": 0.97,
    },
    fraud=_clean_fraud(),
    expected_decision=RoutingDecision.STP_APPROVE,
    expected_status=ClaimStatus.STP_APPROVED,
    expected_net_payable_inr=Decimal("10800.00"),
    expected_reason_fragments=["Green Lane: MINOR damage", "₹10,800.00"],
)

# ---- Scenario B — depreciation + inflated bumper quote (Creta, no add-ons) -----

SCENARIO_B = ClaimScenario(
    scenario_id="B_inflated_invoice_rate_card_cap",
    title="Creta 4.5 yrs, no Zero-Dep: metal/plastic/glass depreciation + inflated bumper capped",
    submission={
        "claim_number": "CLM-IND-2026-002",
        "policy_number": "BDGI/MOT/2026/000102",
        "registration_number": "KA-05-MN-7732",
        "incident_type": "COLLISION",
        "incident_at": "2026-05-20T18:45:00+05:30",
        "incident_city": "Bengaluru",
        "incident_pincode": "560034",
        "incident_narrative": (
            "On Sarjapur Road an autorickshaw cut across and hit the front right door; the car swerved "
            "into the median, cracking the front bumper, and debris cracked the windshield."
        ),
        "driver_dl_number": "KA0520170012345",
        "airbags_deployed": False,
        "vehicle_drivable": True,
        "damage_photos": [
            {
                "uri": "fnol-app://CLM-IND-2026-002/right_side.jpg",
                "sha256": photo_sha256("CLM-IND-2026-002/right_side.jpg"),
                "angle": "right side 90°",
                "caption": "Front right door outer panel dented ~30 cm with crease line; paint cracked.",
            },
            {
                "uri": "fnol-app://CLM-IND-2026-002/front.jpg",
                "sha256": photo_sha256("CLM-IND-2026-002/front.jpg"),
                "angle": "front 0°",
                "caption": "Front bumper cracked through at RH corner; windshield cracked from lower RH edge.",
            },
        ],
        "garage_invoice_text": (
            "ESTIMATE No: AH/KOR/2026/1187 Date: 21-05-2026\n"
            "Advaith Hyundai, Koramangala, Bengaluru 560034 | GSTIN 29AAFCA2210M1ZQ | Vehicle KA-05-MN-7732 Creta SX\n"
            "1 | Front Door Shell RH | 8708 | 1 | 18,600.00 | 28%\n"
            "2 | Front Bumper | 8708 | 1 | 10,400.00 | 28%\n"
            "3 | Windshield Glass | 7007 | 1 | 11,900.00 | 28%\n"
            "4 | Engine Oil 5W-30 4L | 2710 | 1 | 2,100.00 | 18%\n"
            "5 | Nuts, Bolts & Clips Kit | 7318 | 1 | 450.00 | 18%\n"
            "6 | Labour - Door R&R + Denting | 998729 | 1 | 1,500.00 | 18%\n"
            "7 | Painting - Front Door RH | 998729 | 1 | 4,800.00 | 18%\n"
            "8 | Labour - Bumper R&R | 998729 | 1 | 750.00 | 18%\n"
            "9 | Labour - Windshield Fitting | 998729 | 1 | 1,100.00 | 18%\n"
            "Taxable Value: 51,600.00 | GST: 13,378.00 | Grand Total: 64,978.00"
        ),
    },
    damage={
        "overall_severity": "MODERATE",
        "damaged_parts": [
            _part("Front Door Shell RH", "HYC-FDRR", "METAL", "DENT", "REPLACE", "MODERATE", 0.9),
            _part("Front Bumper", "HYC-FBMP", "RUBBER_PLASTIC_NYLON", "CRACK", "REPLACE", "MODERATE", 0.92),
            _part("Windshield Glass", "HYC-WSGL", "GLASS", "CRACK", "REPLACE", "MODERATE", 0.9),
        ],
        "airbags_deployed": False,
        "structural_damage_suspected": False,
        "water_ingress_suspected": False,
        "photos_sufficient": True,
        "narrative_consistent_with_damage": True,
        "overall_confidence": 0.84,
        "summary": "Side impact dent with crease on the RH front door, cracked front bumper corner and a "
        "windshield crack from the lower RH edge; consistent with the reported auto-rickshaw impact.",
    },
    invoice={
        "garage_name": "Advaith Hyundai",
        "garage_gstin": "29AAFCA2210M1ZQ",
        "garage_city": "Bengaluru",
        "invoice_number": "AH/KOR/2026/1187",
        "invoice_date": "2026-05-21",
        "vehicle_registration_number": "KA-05-MN-7732",
        "line_items": [
            _line("Front Door Shell RH", "PART", "HYC-FDRR", "METAL", "8708", 18600.0, 28),
            _line("Front Bumper", "PART", "HYC-FBMP", "RUBBER_PLASTIC_NYLON", "8708", 10400.0, 28),
            _line("Windshield Glass", "PART", "HYC-WSGL", "GLASS", "7007", 11900.0, 28),
            _line("Engine Oil 5W-30 4L", "CONSUMABLE", "HYC-EOIL", "CONSUMABLE", "2710", 2100.0, 18),
            _line("Nuts, Bolts & Clips Kit", "CONSUMABLE", "HYC-NBKT", "CONSUMABLE", "7318", 450.0, 18),
            _line("Labour - Door R&R + Denting", "LABOUR", "HYC-FDRR", None, "998729", 1500.0, 18),
            _line("Painting - Front Door RH", "PAINT", "HYC-FDRR", None, "998729", 4800.0, 18),
            _line("Labour - Bumper R&R", "LABOUR", "HYC-FBMP", None, "998729", 750.0, 18),
            _line("Labour - Windshield Fitting", "LABOUR", "HYC-WSGL", None, "998729", 1100.0, 18),
        ],
        "printed_subtotal_inr": 51600.0,
        "printed_gst_total_inr": 13378.0,
        "printed_grand_total_inr": 64978.0,
        "extraction_confidence": 0.95,
    },
    fraud=_clean_fraud(),
    expected_decision=RoutingDecision.STP_APPROVE,
    expected_status=ClaimStatus.STP_APPROVED,
    expected_net_payable_inr=Decimal("38850.60"),
    expected_reason_fragments=[
        "garage quote capped to OEM rate card for: Front Bumper",
        "IRDAI depreciation applied: ₹13,280.00",
        "consumables excluded (no add-on): ₹2,550.00",
    ],
)

# ---- Scenario C — severe frontal collision with airbag deployment (Nexon EV) ---

SCENARIO_C = ClaimScenario(
    scenario_id="C_severe_airbag_collision_hitl",
    title="Nexon EV head-on collision, airbags deployed, structural damage — Surveyor queue",
    submission={
        "claim_number": "CLM-IND-2026-003",
        "policy_number": "BDGI/MOT/2026/000103",
        "registration_number": "MH-01-DE-9012",
        "incident_type": "COLLISION",
        "incident_at": "2026-11-05T22:10:00+05:30",
        "incident_city": "Mumbai",
        "incident_pincode": "400050",
        "incident_narrative": (
            "Head-on collision with a bus that jumped the signal at Hill Road, Bandra. Both front "
            "airbags deployed, the front end crumpled and the car had to be towed to the dealer."
        ),
        "driver_dl_number": "MH0120160056789",
        "airbags_deployed": True,
        "vehicle_drivable": False,
        "damage_photos": [
            {
                "uri": "fnol-app://CLM-IND-2026-003/front.jpg",
                "sha256": photo_sha256("CLM-IND-2026-003/front.jpg"),
                "angle": "front 0°",
                "caption": "Front bumper, bonnet and LH headlamp crushed; bonnet buckled; windshield shattered.",
            },
            {
                "uri": "fnol-app://CLM-IND-2026-003/cabin.jpg",
                "sha256": photo_sha256("CLM-IND-2026-003/cabin.jpg"),
                "angle": "cabin, driver side",
                "caption": "Driver and passenger front airbags deployed; dashboard cracked.",
            },
        ],
        "garage_invoice_text": (
            "ESTIMATE No: PTM/BND/26/0932 Date: 07-11-2026\n"
            "Puneet Tata Motors EV Service, Bandra West, Mumbai 400050 | GSTIN 27AAKFP3381Q1ZB | Vehicle MH-01-DE-9012 Nexon EV\n"
            "1 | Front Bumper | 8708 | 1 | 7,200.00 | 28%\n"
            "2 | Bonnet | 8708 | 1 | 12,400.00 | 28%\n"
            "3 | LED Headlamp Assembly LH | 8512 | 1 | 18,500.00 | 28%\n"
            "4 | Windshield Glass (Acoustic) | 7007 | 1 | 10,400.00 | 28%\n"
            "5 | Front Fender RH | 8708 | 1 | 4,800.00 | 28%\n"
            "6 | Driver Airbag Module | 8708 | 1 | 38,500.00 | 28%\n"
            "7 | Labour - Front End R&R | 998729 | 1 | 1,100.00 | 18%\n"
            "8 | Painting - Bonnet | 998729 | 1 | 4,000.00 | 18%\n"
            "9 | Painting - Front Fender RH | 998729 | 1 | 2,300.00 | 18%\n"
            "10 | Labour - Bumper R&R | 998729 | 1 | 750.00 | 18%\n"
            "Taxable Value: 99,950.00 | GST: 27,171.00 | Grand Total: 1,27,121.00"
        ),
    },
    damage={
        "overall_severity": "SEVERE",
        "damaged_parts": [
            _part("Front Bumper", "TNE-FBMP", "RUBBER_PLASTIC_NYLON", "BREAK", "REPLACE", "SEVERE", 0.92),
            _part("Bonnet", "TNE-BNET", "METAL", "DEFORMATION", "REPLACE", "SEVERE", 0.9),
            _part("LED Headlamp Assembly LH", "TNE-HDLL", "RUBBER_PLASTIC_NYLON", "SHATTER", "REPLACE", "SEVERE", 0.9),
            _part("Windshield Glass (Acoustic)", "TNE-WSGL", "GLASS", "SHATTER", "REPLACE", "SEVERE", 0.88),
            _part("Front Fender RH", "TNE-FNDR", "METAL", "DEFORMATION", "REPLACE", "MODERATE", 0.8),
            _part("Driver Airbag Module", None, "RUBBER_PLASTIC_NYLON", "BREAK", "REPLACE", "SEVERE", 0.95),
        ],
        "airbags_deployed": True,
        "structural_damage_suspected": True,
        "water_ingress_suspected": False,
        "photos_sufficient": True,
        "narrative_consistent_with_damage": True,
        "overall_confidence": 0.88,
        "summary": "Heavy frontal impact: bumper, bonnet, LH headlamp and windshield destroyed, both front "
        "airbags deployed; front crash structure and HV battery mounts need physical inspection.",
    },
    invoice={
        "garage_name": "Puneet Tata Motors EV Service",
        "garage_gstin": "27AAKFP3381Q1ZB",
        "garage_city": "Mumbai",
        "invoice_number": "PTM/BND/26/0932",
        "invoice_date": "2026-11-07",
        "vehicle_registration_number": "MH-01-DE-9012",
        "line_items": [
            _line("Front Bumper", "PART", "TNE-FBMP", "RUBBER_PLASTIC_NYLON", "8708", 7200.0, 28),
            _line("Bonnet", "PART", "TNE-BNET", "METAL", "8708", 12400.0, 28),
            _line("LED Headlamp Assembly LH", "PART", "TNE-HDLL", "RUBBER_PLASTIC_NYLON", "8512", 18500.0, 28),
            _line("Windshield Glass (Acoustic)", "PART", "TNE-WSGL", "GLASS", "7007", 10400.0, 28),
            _line("Front Fender RH", "PART", "TNE-FNDR", "METAL", "8708", 4800.0, 28),
            _line("Driver Airbag Module", "PART", None, "RUBBER_PLASTIC_NYLON", "8708", 38500.0, 28),
            _line("Labour - Front End R&R", "LABOUR", "TNE-BNET", None, "998729", 1100.0, 18),
            _line("Painting - Bonnet", "PAINT", "TNE-BNET", None, "998729", 4000.0, 18),
            _line("Painting - Front Fender RH", "PAINT", "TNE-FNDR", None, "998729", 2300.0, 18),
            _line("Labour - Bumper R&R", "LABOUR", "TNE-FBMP", None, "998729", 750.0, 18),
        ],
        "printed_subtotal_inr": 99950.0,
        "printed_gst_total_inr": 27171.0,
        "printed_grand_total_inr": 127121.0,
        "extraction_confidence": 0.94,
    },
    fraud=_clean_fraud(prior=1, rationale="One prior windshield claim in Dec 2024; NCB 20% consistent; no duplicate photos."),
    expected_decision=RoutingDecision.HITL_ESCALATE,
    expected_status=ClaimStatus.HITL_PENDING,
    expected_net_payable_inr=Decimal("126121.00"),
    expected_reason_fragments=[
        "damage severity SEVERE",
        "airbag deployment reported",
        "structural damage suspected",
        "no OEM rate-card benchmark for: Driver Airbag Module",
        "exceeds STP limit ₹50,000.00",
    ],
)

# ---- Scenario D — recycled photo fraud (Honda City) ---------------------------

SCENARIO_D = ClaimScenario(
    scenario_id="D_recycled_photo_fraud_siu",
    title="Honda City rear bumper claim with a recycled photo + NCB misdeclaration — SIU referral",
    submission={
        "claim_number": "CLM-IND-2026-004",
        "policy_number": "BDGI/MOT/2026/000104",
        "registration_number": "DL-3C-CA-5678",
        "incident_type": "COLLISION",
        "incident_at": "2026-12-05T08:20:00+05:30",
        "incident_city": "New Delhi",
        "incident_pincode": "110017",
        "incident_narrative": (
            "A cab rear-ended my car at the Saket red light near Select Citywalk; the rear bumper "
            "cracked. The cab driver left before I could note the number."
        ),
        "driver_dl_number": "DL0320140098765",
        "airbags_deployed": False,
        "vehicle_drivable": True,
        "damage_photos": [
            {
                "uri": "fnol-app://CLM-IND-2026-004/rear_bumper_01.jpg",
                "sha256": RECYCLED_PHOTO_SHA256,
                "angle": "rear 0°",
                "caption": "Rear bumper cracked at centre below the number plate.",
            },
            {
                "uri": "fnol-app://CLM-IND-2026-004/rear_left_45.jpg",
                "sha256": photo_sha256("CLM-IND-2026-004/rear_left_45.jpg"),
                "angle": "rear-left 45°",
                "caption": "Rear bumper LH corner scuffed.",
            },
        ],
        "garage_invoice_text": (
            "TAX INVOICE No: GHS/SKT/26/7710 Date: 06-12-2026\n"
            "Galaxy Honda Service, Saket, New Delhi 110017 | GSTIN 07AAGFG5521C1ZW | Vehicle DL-3C-CA-5678 Honda City ZX\n"
            "1 | Rear Bumper | 8708 | 1 | 6,300.00 | 28%\n"
            "2 | Labour - Rear Bumper R&R | 998729 | 1 | 650.00 | 18%\n"
            "3 | Painting - Rear Bumper | 998729 | 1 | 2,500.00 | 18%\n"
            "Taxable Value: 9,450.00 | IGST: 2,331.00 | Grand Total: 11,781.00"
        ),
    },
    damage={
        "overall_severity": "MINOR",
        "damaged_parts": [
            _part("Rear Bumper", "HCC-RBMP", "RUBBER_PLASTIC_NYLON", "CRACK", "REPLACE", "MINOR", 0.88),
        ],
        "airbags_deployed": False,
        "structural_damage_suspected": False,
        "water_ingress_suspected": False,
        "photos_sufficient": True,
        "narrative_consistent_with_damage": True,
        "overall_confidence": 0.86,
        "summary": "Rear bumper cracked at the centre with a scuffed LH corner; consistent with a low-speed "
        "rear-end impact.",
    },
    invoice={
        "garage_name": "Galaxy Honda Service",
        "garage_gstin": "07AAGFG5521C1ZW",
        "garage_city": "New Delhi",
        "invoice_number": "GHS/SKT/26/7710",
        "invoice_date": "2026-12-06",
        "vehicle_registration_number": "DL-3C-CA-5678",
        "line_items": [
            _line("Rear Bumper", "PART", "HCC-RBMP", "RUBBER_PLASTIC_NYLON", "8708", 6300.0, 28),
            _line("Labour - Rear Bumper R&R", "LABOUR", "HCC-RBMP", None, "998729", 650.0, 18),
            _line("Painting - Rear Bumper", "PAINT", "HCC-RBMP", None, "998729", 2500.0, 18),
        ],
        "printed_subtotal_inr": 9450.0,
        "printed_gst_total_inr": 2331.0,
        "printed_grand_total_inr": 11781.0,
        "extraction_confidence": 0.96,
    },
    fraud={
        "fraud_score": 0.86,
        "recommendation": "SIU_REFER",
        "signals": [
            {"code": "DUPLICATE_IMAGE_HASH", "description": "Rear bumper photo matches CLM-IND-2025-0917 (MH-04-KL-2290).", "weight": 0.8},
            {"code": "NCB_MISDECLARATION", "description": "50% NCB declared but IIB shows OD claims in Nov 2025 and Jun 2024.", "weight": 0.25},
            {"code": "REPEAT_CLAIMANT", "description": "Third OD claim in under 3 years.", "weight": 0.15},
        ],
        "duplicate_image_detected": True,
        "weather_corroborates_incident": None,
        "prior_claims_last_3_years": 2,
        "ncb_claim_consistent": False,
        "rationale": "One damage photo is a recycled image from a 2025 claim on another vehicle, and the "
        "declared 50% NCB is contradicted by two IIB-recorded claims. Refer to SIU before payment.",
    },
    expected_decision=RoutingDecision.HITL_ESCALATE,
    expected_status=ClaimStatus.HITL_PENDING,
    expected_net_payable_inr=Decimal("4249.00"),
    expected_reason_fragments=[
        "recycled damage photo: image hash matches prior claim CLM-IND-2025-0917",
        "fraud score 0.86 >= SIU threshold 0.75",
        "FraudRiskAgent recommends SIU referral",
        "declared NCB 50% not supported by IIB claim history",
    ],
    expected_siu=True,
)

# ---- Scenario E — policy not in force (deterministic rejection) ---------------

SCENARIO_E = ClaimScenario(
    scenario_id="E_policy_not_in_force_rejected",
    title="Baleno accident before policy inception — deterministic REJECTED at intake",
    submission={
        "claim_number": "CLM-IND-2026-005",
        "policy_number": "BDGI/MOT/2026/000101",
        "registration_number": "MH-12-XY-4821",
        "incident_type": "COLLISION",
        "incident_at": "2026-01-15T11:00:00+05:30",
        "incident_city": "Pune",
        "incident_pincode": "411045",
        "incident_narrative": "Side mirror broken by a passing truck on Baner Road while parked outside the office.",
        "driver_dl_number": "MH1220150034521",
        "damage_photos": [
            {
                "uri": "fnol-app://CLM-IND-2026-005/orvm.jpg",
                "sha256": photo_sha256("CLM-IND-2026-005/orvm.jpg"),
                "angle": "right side",
                "caption": "RH ORVM housing broken off.",
            }
        ],
        "garage_invoice_text": "ESTIMATE: ORVM Assembly RH 3,250.00 + labour 250.00 (GST extra)",
    },
    damage=None,
    invoice=None,
    fraud=None,
    expected_decision=RoutingDecision.REJECTED,
    expected_status=ClaimStatus.REJECTED,
    expected_net_payable_inr=None,
    expected_reason_fragments=["not in force on 2026-01-15"],
    uses_specialists=False,
)

ALL_SCENARIOS: tuple[ClaimScenario, ...] = (SCENARIO_A, SCENARIO_B, SCENARIO_C, SCENARIO_D, SCENARIO_E)

_REFERENCE_NCB = {
    "BDGI/MOT/2026/000101": 20,
    "BDGI/MOT/2026/000102": 35,
    "BDGI/MOT/2026/000103": 20,
    "BDGI/MOT/2026/000104": 50,
    "BDGI/MOT/2026/000105": 25,
}


# =============================================================================
# Running scenarios
# =============================================================================


@dataclass
class ScenarioHarness:
    damage_llm: StaticJsonLlm
    invoice_llm: StaticJsonLlm
    fraud_llm: ScriptedFraudLlm
    provider: InMemoryFraudDataProvider
    expected_tool_calls: list[tuple[str, dict[str, Any]]]


def build_harness(
    scenario: ClaimScenario,
    *,
    damage_override: dict[str, Any] | None = None,
    fraud_override: dict[str, Any] | None = None,
) -> ScenarioHarness:
    calls = scenario.fraud_tool_calls(_REFERENCE_NCB[scenario.submission["policy_number"]])
    return ScenarioHarness(
        damage_llm=StaticJsonLlm(model="fake-gemini-damage", payload=damage_override or scenario.damage or {}),
        invoice_llm=StaticJsonLlm(model="fake-gemini-invoice", payload=scenario.invoice or {}),
        fraud_llm=ScriptedFraudLlm(
            model="fake-gemini-fraud", tool_calls=calls, payload=fraud_override or scenario.fraud or {}
        ),
        provider=InMemoryFraudDataProvider(),
        expected_tool_calls=calls,
    )


async def run_scenario(
    scenario: ClaimScenario,
    harness: ScenarioHarness | None = None,
    *,
    settings: Settings | None = None,
    attachments: Sequence[types.Part] = (),
    submission_override: dict[str, Any] | None = None,
) -> tuple[WorkflowRunResult, ScenarioHarness]:
    h = harness or build_harness(scenario)
    deps = ClaimWorkflowDependencies(
        fraud_data_provider=h.provider,
        settings=settings or Settings(_env_file=None),
    )
    workflow = build_claim_settlement_workflow(
        damage_model=h.damage_llm,
        invoice_model=h.invoice_llm,
        fraud_model=h.fraud_llm,
        dependencies=deps,
    )
    message = claim_message(submission_override or scenario.submission, attachments)
    result = await run_claim_workflow(workflow, message, app_name=EVAL_APP_NAME)
    return result, h


# =============================================================================
# ADK eval set
# =============================================================================


async def build_eval_set() -> EvalSet:
    cases: list[EvalCase] = []
    for scenario in ALL_SCENARIOS:
        result, harness = await run_scenario(scenario)
        if result.final_message is None:
            raise RuntimeError(f"scenario {scenario.scenario_id} produced no final message")
        tool_uses = (
            [types.FunctionCall(name=name, args=args) for name, args in harness.expected_tool_calls]
            if scenario.uses_specialists
            else []
        )
        invocation = Invocation(
            invocation_id=f"inv-{scenario.claim_number}",
            user_content=types.Content(
                role="user", parts=[types.Part(text=json.dumps(scenario.submission, ensure_ascii=False))]
            ),
            final_response=types.Content(role="model", parts=[types.Part(text=result.final_message)]),
            intermediate_data=IntermediateData(tool_uses=tool_uses),
        )
        cases.append(
            EvalCase(
                eval_id=scenario.scenario_id,
                conversation=[invocation],
                session_input=SessionInput(app_name=EVAL_APP_NAME, user_id="eval-surveyor", state={}),
            )
        )
    return EvalSet(
        eval_set_id="claim_settlement_core",
        name="Indian motor claim settlement — core routing & payout",
        description=(
            "STP bumper scuff (A), inflated invoice capped to OEM rate card (B), severe airbag "
            "collision HITL (C), recycled-photo fraud SIU escalation (D), policy-not-in-force "
            "rejection (E). Generated by backend/tests/fixtures/indian_claims_fixtures.py."
        ),
        eval_cases=cases,
    )


def eval_set_json(eval_set: EvalSet) -> str:
    return eval_set.model_dump_json(indent=2, exclude_none=True) + "\n"


async def _write_eval_set() -> Path:
    EVAL_SET_PATH.write_text(eval_set_json(await build_eval_set()), encoding="utf-8")
    return EVAL_SET_PATH


if __name__ == "__main__":
    print(f"wrote {asyncio.run(_write_eval_set())}")

"""Phase 1 tests: Indian identifier validation, FNOL/agent schemas, settings guards."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from backend.app.config import Settings
from backend.app.schemas.claim_schemas import (
    ClaimCreateRequest,
    DamageAssessmentOutput,
    FraudAssessmentOutput,
    InvoiceExtractionOutput,
    LineItemType,
    MaterialCategory,
    SurveyorDecisionRequest,
    normalise_registration_number,
    validate_dl_number,
    validate_gstin,
    validate_indian_mobile,
    validate_registration_number,
    validate_upi_vpa,
)

# ----------------------------------------------------------------- identifiers


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("MH-12-XY-4821", "MH-12-XY-4821"),
        ("mh12xy4821", "MH-12-XY-4821"),
        ("KA 05 MN 7732", "KA-05-MN-7732"),
        ("DL 3C CA 5678", "DL-3C-CA-5678"),
        ("22 BH 1234 AA", "22-BH-1234-AA"),
        ("22BH1234AA", "22-BH-1234-AA"),
    ],
)
def test_registration_number_normalisation(raw: str, expected: str) -> None:
    assert normalise_registration_number(raw) == expected
    assert validate_registration_number(raw) == expected


@pytest.mark.parametrize("bad", ["MH-12-4821", "XYZ-12-AB-1234", "MH-12-AB-12345", ""])
def test_registration_number_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_registration_number(bad)


def test_dl_mobile_upi_gstin_validators() -> None:
    assert validate_dl_number("MH12 20150034521") == "MH1220150034521"
    assert validate_indian_mobile("+91 98220 12345") == "9822012345"
    assert validate_indian_mobile("09822012345") == "9822012345"
    assert validate_upi_vpa("Aarav.D@okhdfcbank") == "aarav.d@okhdfcbank"
    assert validate_gstin("27aapfu0939f1zv") == "27AAPFU0939F1ZV"
    for fn, bad in [
        (validate_dl_number, "MH12-AB-0034521"),
        (validate_indian_mobile, "5822012345"),
        (validate_upi_vpa, "no-at-sign"),
        (validate_gstin, "27AAPFU0939F1Z"),
    ]:
        with pytest.raises(ValueError):
            fn(bad)


# ----------------------------------------------------------------- FNOL


def _fnol(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "policy_number": "BDGI/MOT/2026/000101",
        "registration_number": "mh 12 xy 4821",
        "incident_type": "COLLISION",
        "incident_at": (datetime.now(UTC) - timedelta(days=1)).isoformat(),
        "incident_city": "Pune",
        "incident_pincode": "411045",
        "incident_narrative": "Scraped the front bumper on a pillar while reversing in a mall basement.",
        "driver_dl_number": "MH1220150034521",
        "payout_upi_vpa": "aarav.deshpande@okhdfcbank",
    }
    payload.update(overrides)
    return payload


def test_fnol_request_normalises_identifiers() -> None:
    req = ClaimCreateRequest.model_validate(_fnol())
    assert req.registration_number == "MH-12-XY-4821"
    assert req.incident_at.tzinfo is not None


def test_fnol_rejects_future_incident_and_unknown_fields() -> None:
    future = (datetime.now(UTC) + timedelta(hours=2)).isoformat()
    with pytest.raises(ValidationError, match="future"):
        ClaimCreateRequest.model_validate(_fnol(incident_at=future))
    with pytest.raises(ValidationError):
        ClaimCreateRequest.model_validate(_fnol(payout_amount=50000))


def test_theft_claim_requires_fir() -> None:
    with pytest.raises(ValidationError, match="police_fir_number"):
        ClaimCreateRequest.model_validate(_fnol(incident_type="THEFT"))
    ok = ClaimCreateRequest.model_validate(
        _fnol(incident_type="THEFT", police_fir_number="FIR/0456/2026/BANER")
    )
    assert ok.police_fir_number == "FIR/0456/2026/BANER"


# ----------------------------------------------------------------- agent output schemas


def test_damage_assessment_schema_strict() -> None:
    data = {
        "overall_severity": "MINOR",
        "damaged_parts": [
            {
                "part_name": "Front Bumper",
                "part_code": "MSB-FBMP",
                "material_category": "RUBBER_PLASTIC_NYLON",
                "damage_type": "SCUFF",
                "repair_action": "REPAIR",
                "severity": "MINOR",
                "confidence": 0.93,
            }
        ],
        "airbags_deployed": False,
        "structural_damage_suspected": False,
        "water_ingress_suspected": False,
        "photos_sufficient": True,
        "narrative_consistent_with_damage": True,
        "overall_confidence": 0.91,
        "summary": "Surface scuff on front bumper; no structural damage.",
    }
    out = DamageAssessmentOutput.model_validate(data)
    assert out.damaged_parts[0].material_category is MaterialCategory.RUBBER_PLASTIC_NYLON

    with pytest.raises(ValidationError):
        DamageAssessmentOutput.model_validate({**data, "payout_inr": 10800})
    bad_conf = {**data, "overall_confidence": 1.4}
    with pytest.raises(ValidationError):
        DamageAssessmentOutput.model_validate(bad_conf)


def test_invoice_extraction_requires_material_for_parts() -> None:
    base = {
        "garage_name": "Sai Service Baner",
        "garage_gstin": "27AAPFU0939F1ZV",
        "invoice_number": "SSB/24-25/1187",
        "invoice_date": "2026-12-11",
        "printed_subtotal_inr": 4850.0,
        "printed_gst_total_inr": 1358.0,
        "printed_grand_total_inr": 6208.0,
        "extraction_confidence": 0.95,
    }
    part_without_material = {
        "description": "Front Bumper",
        "item_type": "PART",
        "quantity": 1,
        "unit_price_inr": 4850.0,
        "gst_rate_percent": 28,
    }
    with pytest.raises(ValidationError, match="material_category"):
        InvoiceExtractionOutput.model_validate({**base, "line_items": [part_without_material]})

    consumable = {
        "description": "Engine Oil",
        "item_type": "CONSUMABLE",
        "material_category": "CONSUMABLE",
        "quantity": 1,
        "unit_price_inr": 1450.0,
        "gst_rate_percent": 18,
    }
    out = InvoiceExtractionOutput.model_validate({**base, "line_items": [consumable]})
    assert out.line_items[0].item_type is LineItemType.CONSUMABLE
    assert out.invoice_date == date(2026, 12, 11)


def test_fraud_assessment_bounds() -> None:
    base = {
        "fraud_score": 0.82,
        "recommendation": "SIU_REFER",
        "signals": [
            {"code": "DUPLICATE_IMAGE_HASH", "description": "Photo seen in CLM-2025-77", "weight": 0.6}
        ],
        "duplicate_image_detected": True,
        "prior_claims_last_3_years": 2,
        "ncb_claim_consistent": False,
        "rationale": "Recycled photograph from a prior claim.",
    }
    assert FraudAssessmentOutput.model_validate(base).fraud_score == 0.82
    with pytest.raises(ValidationError):
        FraudAssessmentOutput.model_validate({**base, "prior_claims_last_3_years": -1})


def test_agent_schemas_export_json_schema() -> None:
    for schema in (DamageAssessmentOutput, InvoiceExtractionOutput, FraudAssessmentOutput):
        js = schema.model_json_schema()
        assert js["type"] == "object"
        assert js["required"]


# ----------------------------------------------------------------- surveyor


def test_surveyor_adjust_requires_lines() -> None:
    with pytest.raises(ValidationError, match="ADJUST"):
        SurveyorDecisionRequest(surveyor_id="SRV-MUM-014", action="ADJUST", remarks="Bumper repairable.")
    ok = SurveyorDecisionRequest(
        surveyor_id="SRV-MUM-014",
        action="ADJUST",
        remarks="Bumper is repairable, not replaceable.",
        adjustments=[{"line_index": 0, "approved_amount_inr": "2500.00", "reason": "Repair only"}],
    )
    assert ok.adjustments[0].approved_amount_inr == Decimal("2500.00")


# ----------------------------------------------------------------- settings


def test_settings_defaults_to_mumbai_region() -> None:
    settings = Settings(_env_file=None)
    assert settings.gcp_region == "asia-south1"
    assert settings.local_mock_mode is True
    assert settings.rate_card_tolerance_percent == Decimal("10")


def test_settings_reject_non_india_region() -> None:
    with pytest.raises(ValidationError, match="data residency"):
        Settings(_env_file=None, gcp_region="us-central1")


def test_settings_reject_sync_db_driver_and_mock_in_prod() -> None:
    with pytest.raises(ValidationError, match="async driver"):
        Settings(_env_file=None, database_url="postgresql://u:p@localhost/db")
    with pytest.raises(ValidationError, match="LOCAL_MOCK_MODE"):
        Settings(_env_file=None, app_env="production", local_mock_mode=True)

"""Phase 2 tests: deterministic IRDAI / Indian Motor Tariff settlement engine.

Every expected rupee value below is hand-computed from the seeded OEM rate card
(`backend/app/db/seed.py`) so a regression in any rule shows up as an exact diff.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings
from backend.app.db.models import OEMPartRate, Policy, Vehicle
from backend.app.db.seed import OEM_RATE_CARD, SEED_PROFILES, SeedProfile, seed_database
from backend.app.rules import indian_motor_engine as engine_module
from backend.app.rules.indian_motor_engine import (
    RULE_VERSION,
    ClaimLineInput,
    EngineConfig,
    InvalidVehicleAgeError,
    MotorEngineError,
    PolicyCoverage,
    PolicyNotInForceError,
    RateCardEntry,
    VehicleProfile,
    add_months,
    apply_rate_card_cap,
    build_audit_payload,
    build_rate_card_index,
    compulsory_deductible,
    depreciation_percent,
    format_inr,
    gst_rate_percent,
    metal_depreciation_percent,
    money,
    settle_claim,
    vehicle_age_months,
)
from backend.app.schemas.claim_schemas import (
    InvoiceLineItem,
    LineItemType,
    MaterialCategory,
    OEMPartRateRead,
    PolicyRead,
    VehicleClass,
    VehicleRead,
)

D = Decimal
PART, LABOUR, PAINT, CONSUMABLE = (
    LineItemType.PART,
    LineItemType.LABOUR,
    LineItemType.PAINT,
    LineItemType.CONSUMABLE,
)
RPN = MaterialCategory.RUBBER_PLASTIC_NYLON
METAL = MaterialCategory.METAL
GLASS = MaterialCategory.GLASS
FIBERGLASS = MaterialCategory.FIBERGLASS


# =============================================================================
# Helpers built from the Phase 1 seed data
# =============================================================================


def _profile(registration: str) -> SeedProfile:
    return next(p for p in SEED_PROFILES if p.vehicle.registration_number == registration)


def _vehicle(registration: str) -> VehicleProfile:
    v = _profile(registration).vehicle
    return VehicleProfile(
        vehicle_class=v.vehicle_class,
        registration_date=v.registration_date,
        cubic_capacity_cc=v.cubic_capacity_cc,
        is_electric=v.cubic_capacity_cc is None,
    )


def _policy(registration: str, **overrides: object) -> PolicyCoverage:
    p = _profile(registration).policy
    data = {
        "policy_number": p.policy_number,
        "start_date": p.start_date,
        "end_date": p.end_date,
        "idv_inr": p.idv_inr,
        "zero_depreciation": p.zero_depreciation,
        "consumables_cover": p.consumables_cover,
        "voluntary_deductible_inr": p.voluntary_deductible_inr,
        "is_active": p.is_active,
    }
    data.update(overrides)
    return PolicyCoverage(**data)


def _rate_card(make: str, model: str) -> dict[str, RateCardEntry]:
    entries = [
        RateCardEntry(
            part_code=r.part_code,
            part_name=r.part_name,
            material_category=r.material_category,
            oem_price_inr=r.oem_price_inr,
            gst_rate_percent=r.gst_rate_percent,
            labour_charge_inr=r.labour_charge_inr,
            paint_charge_inr=r.paint_charge_inr,
        )
        for r in OEM_RATE_CARD
        if (r.make, r.model) == (make, model)
    ]
    return build_rate_card_index(entries)


def _line(
    description: str,
    item_type: LineItemType,
    price: str,
    part_code: str | None = None,
    material: MaterialCategory | None = None,
    qty: str = "1",
) -> ClaimLineInput:
    return ClaimLineInput(
        description=description,
        item_type=item_type,
        unit_price_inr=D(price),
        quantity=D(qty),
        material_category=material,
        part_code=part_code,
    )


BALENO = "MH-12-XY-4821"
CRETA = "KA-05-MN-7732"
NEXON_EV = "MH-01-DE-9012"
CITY = "DL-3C-CA-5678"
CLASSIC_350 = "TN-07-CK-3345"


def _scenario_a_lines() -> list[ClaimLineInput]:
    """Baleno: scuffed front bumper (clips broken -> replace) + cracked LH fog lamp."""
    return [
        _line("Front Bumper", PART, "4858.00", "MSB-FBMP", RPN),
        _line("Fog Lamp Assembly LH", PART, "1750.00", "MSB-FOGL", RPN),
        _line("Front Bumper Painting", PAINT, "2200.00", "MSB-FBMP"),
        _line("Front Bumper R&R Labour", LABOUR, "282.00", "MSB-FBMP"),
        _line("Fog Lamp Fitting Labour", LABOUR, "350.00", "MSB-FOGL"),
    ]


def _scenario_b_lines() -> list[ClaimLineInput]:
    """Creta (4.5 yrs): dented RH door, cracked bumper (inflated quote), windshield, consumables."""
    return [
        _line("Front Door Shell RH", PART, "18600.00", "HYC-FDRR", METAL),
        _line("Front Bumper", PART, "10400.00", "HYC-FBMP", RPN),  # OEM 6,400 (+₹4,000 inflated)
        _line("Windshield Glass", PART, "11900.00", "HYC-WSGL", GLASS),
        _line("Engine Oil 5W-30 (4 L)", CONSUMABLE, "2100.00", "HYC-EOIL"),
        _line("Nuts, Bolts & Clips Kit", CONSUMABLE, "450.00", "HYC-NBKT"),
        _line("Door R&R + Denting Labour", LABOUR, "1500.00", "HYC-FDRR"),
        _line("Door Painting", PAINT, "4800.00", "HYC-FDRR"),
        _line("Bumper R&R Labour", LABOUR, "750.00", "HYC-FBMP"),
        _line("Windshield Fitting Labour", LABOUR, "1100.00", "HYC-WSGL"),
    ]


# =============================================================================
# Primitive helpers
# =============================================================================


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (D("0"), "₹0.00"),
        (D("999"), "₹999.00"),
        (D("10800"), "₹10,800.00"),
        (D("123456.7"), "₹1,23,456.70"),
        (D("12345678.9"), "₹1,23,45,678.90"),
        (D("-1500.5"), "-₹1,500.50"),
    ],
)
def test_format_inr_uses_indian_grouping(amount: Decimal, expected: str) -> None:
    assert format_inr(amount) == expected


def test_money_rounds_half_up_and_rejects_float() -> None:
    assert money(D("10.005")) == D("10.01")
    assert money(D("10.004")) == D("10.00")
    assert money("7") == D("7.00")
    with pytest.raises(TypeError):
        money(10.5)  # type: ignore[arg-type]


def test_add_months_clamps_month_end() -> None:
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)
    assert add_months(date(2021, 11, 15), 54) == date(2026, 5, 15)


@pytest.mark.parametrize(
    ("reg", "accident", "months"),
    [
        (date(2021, 11, 15), date(2026, 5, 20), 54),
        (date(2021, 11, 15), date(2026, 5, 14), 53),
        (date(2024, 1, 31), date(2024, 2, 29), 1),
        (date(2024, 1, 31), date(2024, 2, 28), 0),
        (date(2024, 2, 20), date(2024, 2, 20), 0),
    ],
)
def test_vehicle_age_months(reg: date, accident: date, months: int) -> None:
    assert vehicle_age_months(reg, accident) == months


def test_vehicle_age_rejects_accident_before_registration() -> None:
    with pytest.raises(InvalidVehicleAgeError):
        vehicle_age_months(date(2024, 2, 20), date(2024, 2, 19))
    with pytest.raises(InvalidVehicleAgeError):
        metal_depreciation_percent(date(2024, 2, 20), date(2024, 1, 1))


# =============================================================================
# Depreciation slabs
# =============================================================================

REG = date(2020, 1, 15)


@pytest.mark.parametrize(
    ("accident", "pct"),
    [
        (date(2020, 1, 15), "0"),  # brand new
        (date(2020, 7, 15), "0"),  # exactly 6 months: "not exceeding 6 months" -> Nil
        (date(2020, 7, 16), "5"),  # 6 months + 1 day
        (date(2021, 1, 15), "5"),  # exactly 1 year
        (date(2021, 1, 16), "10"),
        (date(2022, 1, 15), "10"),  # exactly 2 years
        (date(2022, 1, 16), "15"),
        (date(2023, 1, 15), "15"),
        (date(2023, 1, 16), "25"),
        (date(2024, 1, 15), "25"),
        (date(2024, 1, 16), "35"),
        (date(2025, 1, 15), "35"),  # exactly 5 years
        (date(2025, 1, 16), "40"),
        (date(2030, 1, 15), "40"),  # exactly 10 years
        (date(2030, 1, 16), "50"),  # exceeding 10 years
        (date(2038, 6, 1), "50"),
    ],
)
def test_metal_depreciation_age_slabs(accident: date, pct: str) -> None:
    assert metal_depreciation_percent(REG, accident) == D(pct)


@pytest.mark.parametrize(
    ("material", "pct"),
    [(RPN, "50"), (GLASS, "30"), (FIBERGLASS, "30"), (MaterialCategory.CONSUMABLE, "0")],
)
def test_non_metal_depreciation_is_age_independent(material: MaterialCategory, pct: str) -> None:
    for accident in (date(2020, 2, 1), date(2027, 6, 1), date(2035, 1, 1)):
        assert depreciation_percent(
            material, zero_depreciation=False, registration_date=REG, accident_date=accident
        ) == D(pct)


@pytest.mark.parametrize("material", [RPN, GLASS, FIBERGLASS, METAL, None])
def test_zero_dep_and_labour_never_depreciate(material: MaterialCategory | None) -> None:
    assert depreciation_percent(
        material, zero_depreciation=True, registration_date=REG, accident_date=date(2035, 1, 1)
    ) == D("0")
    assert depreciation_percent(
        None, zero_depreciation=False, registration_date=REG, accident_date=date(2035, 1, 1)
    ) == D("0")


# =============================================================================
# Deductibles, GST, rate-card cap
# =============================================================================


@pytest.mark.parametrize(
    ("vehicle", "expected"),
    [
        (VehicleProfile(vehicle_class=VehicleClass.PRIVATE_CAR, registration_date=REG, cubic_capacity_cc=1197), "1000.00"),
        (VehicleProfile(vehicle_class=VehicleClass.PRIVATE_CAR, registration_date=REG, cubic_capacity_cc=1499), "1000.00"),
        (VehicleProfile(vehicle_class=VehicleClass.PRIVATE_CAR, registration_date=REG, cubic_capacity_cc=1500), "2000.00"),
        (VehicleProfile(vehicle_class=VehicleClass.PRIVATE_CAR, registration_date=REG, cubic_capacity_cc=2184), "2000.00"),
        (VehicleProfile(vehicle_class=VehicleClass.PRIVATE_CAR, registration_date=REG, is_electric=True), "1000.00"),
        (VehicleProfile(vehicle_class=VehicleClass.TWO_WHEELER, registration_date=REG, cubic_capacity_cc=349), "100.00"),
    ],
)
def test_compulsory_deductible_slabs(vehicle: VehicleProfile, expected: str) -> None:
    assert compulsory_deductible(vehicle) == D(expected)


def test_seeded_fleet_deductibles() -> None:
    assert compulsory_deductible(_vehicle(BALENO)) == D("1000.00")
    assert compulsory_deductible(_vehicle(CRETA)) == D("1000.00")  # 1497 cc < 1500
    assert compulsory_deductible(_vehicle(NEXON_EV)) == D("1000.00")
    assert compulsory_deductible(_vehicle(CITY)) == D("1000.00")
    assert compulsory_deductible(_vehicle(CLASSIC_350)) == D("100.00")


def test_ice_vehicle_requires_cc() -> None:
    with pytest.raises(ValueError, match="cubic_capacity_cc"):
        VehicleProfile(vehicle_class=VehicleClass.PRIVATE_CAR, registration_date=REG)


def test_gst_rates_by_item_type() -> None:
    cfg = EngineConfig()
    assert gst_rate_percent(PART, cfg) == D("28")
    assert gst_rate_percent(LABOUR, cfg) == D("18")
    assert gst_rate_percent(PAINT, cfg) == D("18")
    assert gst_rate_percent(CONSUMABLE, cfg) == D("18")
    oil = _rate_card("Hyundai", "Creta")["HYC-EOIL"]
    assert gst_rate_percent(CONSUMABLE, cfg, oil) == D("18")
    bumper = _rate_card("Hyundai", "Creta")["HYC-FBMP"]
    assert gst_rate_percent(LABOUR, cfg, bumper) == D("18")  # labour on a part is still 18%


@pytest.mark.parametrize(
    ("quoted", "allowed", "capped"),
    [
        ("4850.00", "4850.00", False),
        ("5335.00", "5335.00", False),  # exactly +10% is allowed
        ("5335.01", "4850.00", True),  # beyond +10% is capped to OEM price
        ("9999.00", "4850.00", True),
        ("4000.00", "4000.00", False),  # under rate card stays as quoted
    ],
)
def test_rate_card_cap_tolerance(quoted: str, allowed: str, capped: bool) -> None:
    assert apply_rate_card_cap(D(quoted), D("4850.00"), D("10")) == (D(allowed), capped)


def test_rate_card_cap_without_benchmark() -> None:
    assert apply_rate_card_cap(D("1234.00"), None, D("10")) == (D("1234.00"), False)


def test_duplicate_rate_card_codes_rejected() -> None:
    entry = _rate_card("Honda", "City")["HCC-FBMP"]
    with pytest.raises(MotorEngineError, match="duplicate"):
        build_rate_card_index([entry, entry])


# =============================================================================
# Scenario A — Baleno Green Lane STP: ₹11,800 estimate -> ₹10,800 payout
# =============================================================================


def test_scenario_a_baleno_zero_dep_stp_payout() -> None:
    result = settle_claim(
        lines=_scenario_a_lines(),
        policy=_policy(BALENO),
        vehicle=_vehicle(BALENO),
        accident_date=date(2026, 12, 10),
        rate_card=_rate_card("Maruti Suzuki", "Baleno"),
    )

    assert [li.payable_amount_inr for li in result.line_items] == [
        D("6218.24"),
        D("2240.00"),
        D("2596.00"),
        D("332.76"),
        D("413.00"),
    ]
    assert result.total_quoted_inr == D("9440.00")
    assert result.total_depreciation_inr == D("0.00")
    assert result.total_gst_inr == D("2360.00")
    assert result.gross_assessed_inr == D("11800.00")
    assert result.compulsory_deductible_inr == D("1000.00")
    assert result.voluntary_deductible_inr == D("0.00")
    assert result.net_payable_inr == D("10800.00")
    assert result.vehicle_age_months == 33
    assert not any(li.rate_card_capped for li in result.line_items)
    assert not result.constructive_total_loss and not result.idv_capped
    assert result.rule_version == RULE_VERSION


# =============================================================================
# Scenario B — Creta 4.5 yrs, no add-ons, inflated bumper quote
# =============================================================================


def test_scenario_b_creta_depreciation_cap_and_exclusions() -> None:
    result = settle_claim(
        lines=_scenario_b_lines(),
        policy=_policy(CRETA),
        vehicle=_vehicle(CRETA),
        accident_date=date(2026, 5, 20),
        rate_card=_rate_card("Hyundai", "Creta"),
    )
    door, bumper, windshield, oil, nuts, door_lab, door_paint, bmp_lab, ws_lab = result.line_items

    assert result.vehicle_age_months == 54

    # Metal door: 35% (4-5 year slab)
    assert door.depreciation_percent == D("35.00")
    assert door.depreciation_amount_inr == D("6510.00")
    assert door.gst_amount_inr == D("3385.20")
    assert door.payable_amount_inr == D("15475.20")

    # Inflated bumper: ₹10,400 quoted > ₹7,040 ceiling -> capped to OEM ₹6,400, then 50% plastic
    assert bumper.rate_card_capped is True
    assert bumper.quoted_amount_inr == D("10400.00")
    assert bumper.rate_card_amount_inr == D("6400.00")
    assert bumper.allowed_amount_inr == D("6400.00")
    assert bumper.depreciation_percent == D("50.00")
    assert bumper.depreciation_amount_inr == D("3200.00")
    assert bumper.payable_amount_inr == D("4096.00")

    # Windshield: 30% glass
    assert windshield.depreciation_percent == D("30.00")
    assert windshield.depreciation_amount_inr == D("3570.00")
    assert windshield.payable_amount_inr == D("10662.40")

    # Consumables 100% excluded
    for item in (oil, nuts):
        assert item.excluded is True
        assert item.payable_amount_inr == D("0.00")
        assert "excluded" in item.explanation

    # Labour / paint: no depreciation, 18% GST
    for item, payable in ((door_lab, "1770.00"), (door_paint, "5664.00"), (bmp_lab, "885.00"), (ws_lab, "1298.00")):
        assert item.depreciation_amount_inr == D("0.00")
        assert item.gst_rate_percent == D("18.00")
        assert item.payable_amount_inr == D(payable)

    assert result.total_quoted_inr == D("51600.00")
    assert result.total_allowed_pre_tax_inr == D("45050.00")
    assert result.total_depreciation_inr == D("13280.00")
    assert result.total_excluded_inr == D("2550.00")
    assert result.total_gst_inr == D("8080.60")
    assert result.gross_assessed_inr == D("39850.60")
    assert result.compulsory_deductible_inr == D("1000.00")
    assert result.net_payable_inr == D("38850.60")


def test_scenario_b_with_zero_dep_and_consumables_removes_deductions() -> None:
    result = settle_claim(
        lines=_scenario_b_lines(),
        policy=_policy(CRETA, zero_depreciation=True, consumables_cover=True),
        vehicle=_vehicle(CRETA),
        accident_date=date(2026, 5, 20),
        rate_card=_rate_card("Hyundai", "Creta"),
    )
    assert result.total_depreciation_inr == D("0.00")
    assert result.total_excluded_inr == D("0.00")
    # Rate-card cap still applies even with Zero-Dep.
    assert result.line_items[1].allowed_amount_inr == D("6400.00")
    # parts 36,900 @28% + consumables 2,550 @18% + labour/paint 8,150 @18%
    assert result.gross_assessed_inr == D("47232.00") + D("3009.00") + D("9617.00")
    assert result.net_payable_inr == D("58858.00")


# =============================================================================
# Other seeded vehicles
# =============================================================================


def test_honda_city_fiberglass_consumables_cover_and_voluntary_deductible() -> None:
    result = settle_claim(
        lines=[
            _line("Front Fender RH", PART, "4600.00", "HCC-FNDR", METAL),
            _line("Rear Boot Spoiler", PART, "3400.00", "HCC-SPLR", FIBERGLASS),
            _line("AC Refrigerant Recharge", CONSUMABLE, "1200.00", "HCC-ACGS"),
            _line("Engine Oil 0W-20", CONSUMABLE, "1950.00", "HCC-EOIL"),
        ],
        policy=_policy(CITY),
        vehicle=_vehicle(CITY),
        accident_date=date(2026, 12, 1),
        rate_card=_rate_card("Honda", "City"),
    )
    fender, spoiler, ac_gas, oil = result.line_items
    assert result.vehicle_age_months == 75
    assert fender.depreciation_percent == D("40.00")  # 5-10 year metal slab
    assert fender.payable_amount_inr == D("3532.80")
    assert spoiler.depreciation_percent == D("30.00")
    assert spoiler.payable_amount_inr == D("3046.40")
    assert ac_gas.excluded is False and ac_gas.payable_amount_inr == D("1416.00")
    assert oil.payable_amount_inr == D("2301.00")
    assert result.gross_assessed_inr == D("10296.20")
    assert result.compulsory_deductible_inr == D("1000.00")
    assert result.voluntary_deductible_inr == D("2500.00")
    assert result.net_payable_inr == D("6796.20")
    assert any("voluntary deductible ₹2,500.00" in n for n in result.notes)


def test_royal_enfield_two_wheeler_settlement() -> None:
    result = settle_claim(
        lines=[
            _line("Fuel Tank", PART, "8900.00", "REC-FTNK", METAL),
            _line("Fuel Tank Painting", PAINT, "2800.00", "REC-FTNK"),
            _line("Front Tyre 100/90-19", PART, "2450.00", "REC-TYRF", RPN),
            _line("Brake Fluid DOT 4", CONSUMABLE, "210.00", "REC-BRFL"),
        ],
        policy=_policy(CLASSIC_350),
        vehicle=_vehicle(CLASSIC_350),
        accident_date=date(2026, 10, 2),
        rate_card=_rate_card("Royal Enfield", "Classic 350"),
    )
    tank, paint, tyre, fluid = result.line_items
    assert result.vehicle_age_months == 53
    assert tank.depreciation_amount_inr == D("3115.00")
    assert tank.payable_amount_inr == D("7404.80")
    assert paint.payable_amount_inr == D("3304.00")
    assert tyre.depreciation_percent == D("50.00") and tyre.payable_amount_inr == D("1568.00")
    assert fluid.excluded is True
    assert result.gross_assessed_inr == D("12276.80")
    assert result.compulsory_deductible_inr == D("100.00")
    assert result.voluntary_deductible_inr == D("500.00")
    assert result.net_payable_inr == D("11676.80")


def test_nexon_ev_hv_battery_zero_dep() -> None:
    result = settle_claim(
        lines=[
            _line("High-Voltage Battery Pack 45 kWh", PART, "585000.00", "TNE-HVBP", RPN),
            _line("HV Battery R&R Labour", LABOUR, "8500.00", "TNE-HVBP"),
            _line("Front Bumper", PART, "7200.00", "TNE-FBMP", RPN),
        ],
        policy=_policy(NEXON_EV),
        vehicle=_vehicle(NEXON_EV),
        accident_date=date(2026, 11, 5),
        rate_card=_rate_card("Tata Motors", "Nexon EV"),
    )
    assert result.total_depreciation_inr == D("0.00")
    assert result.gross_assessed_inr == D("768046.00")
    assert result.compulsory_deductible_inr == D("1000.00")
    assert result.net_payable_inr == D("767046.00")
    assert result.constructive_total_loss is False  # 75% of ₹13,80,000 IDV = ₹10,35,000


# =============================================================================
# IDV cap & constructive total loss
# =============================================================================


def test_idv_cap_and_constructive_total_loss() -> None:
    result = settle_claim(
        lines=[_line("High-Voltage Battery Pack 45 kWh", PART, "585000.00", "TNE-HVBP", RPN)],
        policy=_policy(NEXON_EV, idv_inr=D("500000.00")),
        vehicle=_vehicle(NEXON_EV),
        accident_date=date(2026, 11, 5),
        rate_card=_rate_card("Tata Motors", "Nexon EV"),
    )
    assert result.gross_assessed_inr == D("748800.00")
    assert result.idv_capped is True
    assert result.net_payable_inr == D("500000.00")
    assert result.constructive_total_loss is True
    assert any("constructive total loss" in n for n in result.notes)


def test_net_payable_never_negative() -> None:
    result = settle_claim(
        lines=[_line("Clutch Lever", PART, "280.00", "REC-CLLV", METAL)],
        policy=_policy(CLASSIC_350),
        vehicle=_vehicle(CLASSIC_350),
        accident_date=date(2026, 10, 2),
        rate_card=_rate_card("Royal Enfield", "Classic 350"),
    )
    assert result.gross_assessed_inr < D("600.00")
    assert result.net_payable_inr == D("0.00")


# =============================================================================
# Rate-card authority, unknown parts, labour caps, float conversion
# =============================================================================


def test_rate_card_material_overrides_agent_classification() -> None:
    result = settle_claim(
        lines=[
            _line("Front Bumper", PART, "6400.00", "HYC-FBMP", GLASS),  # mislabelled GLASS
            _line("Engine Oil", PART, "2100.00", "HYC-EOIL", METAL),  # mislabelled PART/METAL
        ],
        policy=_policy(CRETA),
        vehicle=_vehicle(CRETA),
        accident_date=date(2026, 5, 20),
        rate_card=_rate_card("Hyundai", "Creta"),
    )
    bumper, oil = result.line_items
    assert bumper.material_category is RPN and bumper.depreciation_percent == D("50.00")
    assert "reclassified GLASS -> RUBBER_PLASTIC_NYLON" in bumper.explanation
    assert oil.item_type is CONSUMABLE and oil.excluded is True


def test_unknown_part_allowed_as_quoted_with_flag() -> None:
    result = settle_claim(
        lines=[_line("Aftermarket Roof Rail", PART, "3000.00", None, METAL)],
        policy=_policy(CRETA),
        vehicle=_vehicle(CRETA),
        accident_date=date(2026, 5, 20),
        rate_card=_rate_card("Hyundai", "Creta"),
    )
    item = result.line_items[0]
    assert item.rate_card_amount_inr is None
    assert item.allowed_amount_inr == D("3000.00")
    assert item.depreciation_amount_inr == D("1050.00")
    assert "no OEM rate-card benchmark" in item.explanation


def test_inflated_labour_capped_to_rate_card() -> None:
    result = settle_claim(
        lines=[_line("Front Bumper R&R Labour", LABOUR, "1000.00", "MSB-FBMP")],
        policy=_policy(BALENO),
        vehicle=_vehicle(BALENO),
        accident_date=date(2026, 12, 10),
        rate_card=_rate_card("Maruti Suzuki", "Baleno"),
    )
    item = result.line_items[0]
    assert item.rate_card_capped is True
    assert item.allowed_amount_inr == D("650.00")
    assert item.payable_amount_inr == D("767.00")


def test_quantity_multiplies_before_cap() -> None:
    result = settle_claim(
        lines=[_line("Fog Lamp Assembly", PART, "1900.00", "MSB-FOGL", RPN, qty="2")],
        policy=_policy(BALENO),
        vehicle=_vehicle(BALENO),
        accident_date=date(2026, 12, 10),
        rate_card=_rate_card("Maruti Suzuki", "Baleno"),
    )
    item = result.line_items[0]
    assert item.quoted_amount_inr == D("3800.00")
    assert item.rate_card_amount_inr == D("3500.00")
    assert item.rate_card_capped is False  # 1,900 <= 1,925 ceiling
    assert item.payable_amount_inr == D("4864.00")


def test_invoice_line_float_conversion_is_exact() -> None:
    item = InvoiceLineItem(
        description="Front Bumper",
        item_type=PART,
        part_code="MSB-FBMP",
        material_category=RPN,
        quantity=1,
        unit_price_inr=4858.0,
        gst_rate_percent=28,
    )
    line = ClaimLineInput.from_invoice_item(item)
    assert line.unit_price_inr == D("4858.00")
    tricky = item.model_copy(update={"unit_price_inr": 1234.565})
    assert ClaimLineInput.from_invoice_item(tricky).unit_price_inr == D("1234.57")


def test_part_line_requires_material() -> None:
    with pytest.raises(ValueError, match="material_category"):
        ClaimLineInput(description="Mystery part", item_type=PART, unit_price_inr=D("100"))


# =============================================================================
# Policy validity
# =============================================================================


def test_accident_outside_policy_period_rejected() -> None:
    with pytest.raises(PolicyNotInForceError):
        settle_claim(
            lines=_scenario_a_lines(),
            policy=_policy(BALENO),
            vehicle=_vehicle(BALENO),
            accident_date=date(2026, 1, 15),  # policy starts 2026-02-20
            rate_card=_rate_card("Maruti Suzuki", "Baleno"),
        )


def test_inactive_policy_rejected() -> None:
    with pytest.raises(PolicyNotInForceError):
        settle_claim(
            lines=_scenario_a_lines(),
            policy=_policy(BALENO, is_active=False),
            vehicle=_vehicle(BALENO),
            accident_date=date(2026, 12, 10),
            rate_card=_rate_card("Maruti Suzuki", "Baleno"),
        )


def test_empty_claim_rejected() -> None:
    with pytest.raises(MotorEngineError, match="at least one"):
        settle_claim(
            lines=[],
            policy=_policy(BALENO),
            vehicle=_vehicle(BALENO),
            accident_date=date(2026, 12, 10),
        )


# =============================================================================
# Invariants across the full seeded rate card
# =============================================================================


@pytest.mark.parametrize("zero_dep", [False, True])
def test_line_math_invariants_for_every_rate_card_part(zero_dep: bool) -> None:
    for profile in SEED_PROFILES:
        v = profile.vehicle
        card = _rate_card(v.make, v.model)
        lines = [
            _line(e.part_name, CONSUMABLE if e.material_category is MaterialCategory.CONSUMABLE else PART,
                  str(e.oem_price_inr), e.part_code, e.material_category)
            for e in card.values()
        ]
        result = settle_claim(
            lines=lines,
            policy=_policy(v.registration_number, zero_depreciation=zero_dep),
            vehicle=_vehicle(v.registration_number),
            accident_date=date(2026, 12, 13),
            rate_card=card,
        )
        for li in result.line_items:
            if li.excluded:
                assert li.payable_amount_inr == 0
                continue
            taxable = li.allowed_amount_inr - li.depreciation_amount_inr
            assert li.payable_amount_inr == taxable + li.gst_amount_inr
            assert li.gst_amount_inr == money(taxable * li.gst_rate_percent / 100)
            if zero_dep:
                assert li.depreciation_amount_inr == 0
        assert result.gross_assessed_inr == sum(li.payable_amount_inr for li in result.line_items)
        assert result.total_gst_inr == sum(li.gst_amount_inr for li in result.line_items)


# =============================================================================
# Audit trail
# =============================================================================


def test_audit_payload_explains_every_deduction() -> None:
    result = settle_claim(
        lines=_scenario_b_lines(),
        policy=_policy(CRETA),
        vehicle=_vehicle(CRETA),
        accident_date=date(2026, 5, 20),
        rate_card=_rate_card("Hyundai", "Creta"),
    )
    for li in result.line_items:
        assert li.explanation
        if li.depreciation_amount_inr > 0:
            assert "depreciation" in li.explanation and format_inr(li.depreciation_amount_inr) in li.explanation
        if li.rate_card_capped:
            assert "capped" in li.explanation and "disallowed ₹4,000.00" in li.explanation
        if li.excluded:
            assert "Consumables add-on" in li.explanation

    payload = build_audit_payload(result, model_version="gemini-2.5-flash")
    encoded = json.dumps(payload)  # must be JSON-safe for AuditLog.payload
    assert payload["rule_version"] == RULE_VERSION
    assert payload["model_version"] == "gemini-2.5-flash"
    assert payload["net_payable_inr"] == "38850.60"
    assert len(payload["line_explanations"]) == 9
    assert any("compulsory deductible ₹1,000.00" in n for n in payload["claim_notes"])
    assert any("rate-card cap disallowed ₹4,000.00" in n for n in payload["claim_notes"])
    assert any("consumables excluded ₹2,550.00" in n for n in payload["claim_notes"])
    assert "38850.60" in encoded


def test_engine_config_from_settings() -> None:
    cfg = EngineConfig.from_settings(Settings(_env_file=None))
    assert cfg.rule_version == RULE_VERSION
    assert cfg.rate_card_tolerance_percent == D("10")
    assert cfg.gst_parts_percent == D("28")
    assert cfg.gst_labour_percent == D("18")


def test_engine_has_no_llm_or_float_dependencies() -> None:
    source = Path(engine_module.__file__).read_text(encoding="utf-8")
    for forbidden in ("google.adk", "google.genai", "import google", "vertexai", "float("):
        assert forbidden not in source, f"motor engine must not reference {forbidden!r}"


# =============================================================================
# DB round-trip: seeded rows -> Read schemas -> engine (Scenario A)
# =============================================================================


async def test_engine_from_seeded_database_rows(db_session: AsyncSession) -> None:
    await seed_database(db_session)
    vehicle_row = (
        await db_session.execute(select(Vehicle).where(Vehicle.registration_number == BALENO))
    ).scalar_one()
    policy_row = (
        await db_session.execute(select(Policy).where(Policy.vehicle_id == vehicle_row.id))
    ).scalar_one()
    rate_rows = (
        await db_session.execute(
            select(OEMPartRate).where(
                OEMPartRate.make == vehicle_row.make, OEMPartRate.model == vehicle_row.model
            )
        )
    ).scalars().all()

    result = settle_claim(
        lines=_scenario_a_lines(),
        policy=PolicyCoverage.from_policy(PolicyRead.model_validate(policy_row)),
        vehicle=VehicleProfile.from_vehicle(VehicleRead.model_validate(vehicle_row)),
        accident_date=date(2026, 12, 10),
        rate_card=[RateCardEntry.from_rate(OEMPartRateRead.model_validate(r)) for r in rate_rows],
        config=EngineConfig.from_settings(Settings(_env_file=None)),
    )
    assert result.gross_assessed_inr == D("11800.00")
    assert result.net_payable_inr == D("10800.00")
    assert asdict(_profile(BALENO).vehicle)["cubic_capacity_cc"] == 1197

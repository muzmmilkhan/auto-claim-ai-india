"""Phase 1 tests: seed data integrity, idempotent seeding, immutable audit trail."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.db.models import (
    AuditLog,
    Claim,
    Customer,
    ImmutableAuditLogError,
    OEMPartRate,
    Policy,
    Vehicle,
)
from backend.app.db.seed import OEM_RATE_CARD, SEED_PROFILES, seed_database
from backend.app.schemas.claim_schemas import (
    ClaimStatus,
    CustomerRead,
    IncidentType,
    MaterialCategory,
    OEMPartRateRead,
    PolicyRead,
    RoutingDecision,
    VehicleClass,
    VehicleRead,
    validate_dl_number,
    validate_indian_mobile,
    validate_pincode,
    validate_policy_number,
    validate_registration_number,
    validate_upi_vpa,
    validate_vin,
)

EXPECTED_MODELS = {
    ("Maruti Suzuki", "Baleno"),
    ("Hyundai", "Creta"),
    ("Tata Motors", "Nexon EV"),
    ("Honda", "City"),
    ("Royal Enfield", "Classic 350"),
}


async def _count(session: AsyncSession, model: type) -> int:
    return (await session.execute(select(func.count()).select_from(model))).scalar_one()


# ----------------------------------------------------------------- pure seed data


def test_seed_fleet_covers_required_vehicles() -> None:
    assert len(SEED_PROFILES) == 5
    assert {(p.vehicle.make, p.vehicle.model) for p in SEED_PROFILES} == EXPECTED_MODELS


def test_seed_identifiers_are_valid_indian_formats() -> None:
    for profile in SEED_PROFILES:
        c, v, p = profile.customer, profile.vehicle, profile.policy
        assert validate_registration_number(v.registration_number) == v.registration_number
        assert validate_vin(v.chassis_number) == v.chassis_number
        assert validate_dl_number(c.dl_number) == c.dl_number
        assert validate_indian_mobile(c.mobile) == c.mobile
        assert validate_pincode(c.pincode) == c.pincode
        assert validate_upi_vpa(c.upi_vpa) == c.upi_vpa
        assert validate_policy_number(p.policy_number) == p.policy_number


def test_seed_powertrain_and_class_specs() -> None:
    by_model = {p.vehicle.model: p.vehicle for p in SEED_PROFILES}
    assert by_model["Nexon EV"].cubic_capacity_cc is None
    assert by_model["Nexon EV"].battery_capacity_kwh == Decimal("45.00")
    assert by_model["Classic 350"].vehicle_class is VehicleClass.TWO_WHEELER
    assert by_model["Baleno"].cubic_capacity_cc == 1197
    assert by_model["Creta"].cubic_capacity_cc == 1497


def test_seed_policies_match_scenario_addons() -> None:
    by_reg = {p.vehicle.registration_number: p.policy for p in SEED_PROFILES}
    baleno = by_reg["MH-12-XY-4821"]
    assert baleno.zero_depreciation and baleno.consumables_cover
    creta = by_reg["KA-05-MN-7732"]
    assert not creta.zero_depreciation and not creta.consumables_cover
    assert by_reg["MH-01-DE-9012"].engine_protect is False
    assert by_reg["DL-3C-CA-5678"].voluntary_deductible_inr == Decimal("2500.00")
    for policy in by_reg.values():
        assert policy.end_date > policy.start_date
        assert policy.ncb_percent in {Decimal(x) for x in ("0", "20", "25", "35", "45", "50")}


def test_rate_card_has_every_material_and_unique_codes() -> None:
    codes = Counter((r.make, r.model, r.part_code) for r in OEM_RATE_CARD)
    assert all(n == 1 for n in codes.values()), "duplicate part codes in rate card"
    assert {(r.make, r.model) for r in OEM_RATE_CARD} == EXPECTED_MODELS
    for make, model in EXPECTED_MODELS:
        materials = {
            r.material_category for r in OEM_RATE_CARD if (r.make, r.model) == (make, model)
        }
        assert {
            MaterialCategory.RUBBER_PLASTIC_NYLON,
            MaterialCategory.METAL,
            MaterialCategory.CONSUMABLE,
        } <= materials
    assert any(r.material_category is MaterialCategory.GLASS for r in OEM_RATE_CARD)
    assert any(r.material_category is MaterialCategory.FIBERGLASS for r in OEM_RATE_CARD)


def test_rate_card_gst_and_price_sanity() -> None:
    for rate in OEM_RATE_CARD:
        assert rate.oem_price_inr > 0
        assert rate.oem_price_inr == rate.oem_price_inr.quantize(Decimal("0.01"))
        expected_gst = (
            Decimal("18") if rate.material_category is MaterialCategory.CONSUMABLE else Decimal("28")
        )
        assert rate.gst_rate_percent == expected_gst
        if rate.material_category is MaterialCategory.CONSUMABLE:
            assert rate.labour_charge_inr == 0 and rate.paint_charge_inr == 0


# ----------------------------------------------------------------- database seeding


async def test_seed_database_inserts_all_records(db_session: AsyncSession) -> None:
    summary = await seed_database(db_session)

    assert summary.customers_created == 5
    assert summary.vehicles_created == 5
    assert summary.policies_created == 5
    assert summary.part_rates_created == len(OEM_RATE_CARD)
    assert summary.records_updated == 0
    assert await _count(db_session, Customer) == 5
    assert await _count(db_session, Vehicle) == 5
    assert await _count(db_session, Policy) == 5
    assert await _count(db_session, OEMPartRate) == len(OEM_RATE_CARD)


async def test_seed_database_is_idempotent(db_session: AsyncSession) -> None:
    await seed_database(db_session)
    second = await seed_database(db_session)

    assert second.total_created == 0
    assert second.records_updated == 15 + len(OEM_RATE_CARD)
    assert await _count(db_session, Policy) == 5
    assert await _count(db_session, OEMPartRate) == len(OEM_RATE_CARD)


async def test_seeded_policies_link_customer_and_vehicle(db_session: AsyncSession) -> None:
    await seed_database(db_session)
    stmt = (
        select(Policy)
        .where(Policy.policy_number == "BDGI/MOT/2026/000101")
        .options(selectinload(Policy.customer), selectinload(Policy.vehicle))
    )
    policy = (await db_session.execute(stmt)).scalar_one()

    assert policy.customer.full_name == "Aarav Deshpande"
    assert policy.vehicle.registration_number == "MH-12-XY-4821"
    assert policy.idv_inr == Decimal("745000.00")

    read = PolicyRead.model_validate(policy)
    assert read.covers(date(2026, 12, 13))
    assert not read.covers(date(2027, 3, 1))
    VehicleRead.model_validate(policy.vehicle)
    CustomerRead.model_validate(policy.customer)


async def test_seeded_rate_card_round_trips_to_schema(db_session: AsyncSession) -> None:
    await seed_database(db_session)
    rows = (
        await db_session.execute(
            select(OEMPartRate).where(OEMPartRate.make == "Hyundai", OEMPartRate.model == "Creta")
        )
    ).scalars().all()
    by_code = {r.part_code: OEMPartRateRead.model_validate(r) for r in rows}

    bumper = by_code["HYC-FBMP"]
    assert bumper.material_category is MaterialCategory.RUBBER_PLASTIC_NYLON
    assert bumper.oem_price_inr == Decimal("6400.00")
    assert by_code["HYC-WSGL"].material_category is MaterialCategory.GLASS
    assert by_code["HYC-EOIL"].gst_rate_percent == Decimal("18.00")


async def test_duplicate_registration_rejected(db_session: AsyncSession) -> None:
    await seed_database(db_session)
    source = SEED_PROFILES[0].vehicle
    db_session.add(
        Vehicle(
            registration_number=source.registration_number,
            make="Maruti Suzuki",
            model="Baleno",
            variant="Zeta",
            vehicle_class=VehicleClass.PRIVATE_CAR,
            fuel_type=source.fuel_type,
            cubic_capacity_cc=1197,
            manufacturing_year=2024,
            registration_date=date(2024, 3, 1),
            chassis_number="MA3NYFB1SPA999999",
            engine_number="K12NP0000001",
            rto_code="MH12",
            colour="Arctic White",
        )
    )
    with pytest.raises(IntegrityError):
        await db_session.flush()
    await db_session.rollback()


# ----------------------------------------------------------------- audit trail


async def _make_claim(session: AsyncSession) -> Claim:
    await seed_database(session)
    policy = (
        await session.execute(select(Policy).where(Policy.policy_number == "BDGI/MOT/2026/000101"))
    ).scalar_one()
    claim = Claim(
        claim_number="CLM-IND-2026-001",
        policy_id=policy.id,
        incident_type=IncidentType.COLLISION,
        incident_at=datetime(2026, 12, 10, 9, 30, tzinfo=UTC),
        incident_city="Pune",
        incident_pincode="411045",
        incident_narrative="Low-speed bumper scuff while parking at Baner; left fog lamp cracked.",
        driver_dl_number="MH1220150034521",
    )
    session.add(claim)
    await session.flush()
    return claim


async def test_claim_defaults(db_session: AsyncSession) -> None:
    claim = await _make_claim(db_session)
    await db_session.commit()
    await db_session.refresh(claim)
    assert claim.status is ClaimStatus.FNOL_RECEIVED
    assert claim.routing_reasons == []
    assert claim.created_at is not None


async def test_audit_log_is_hash_chained_and_verifiable(db_session: AsyncSession) -> None:
    claim = await _make_claim(db_session)
    first = AuditLog(
        claim_id=claim.id,
        sequence=1,
        event_type="FNOL_RECEIVED",
        actor="customer-portal",
        rule_version="IN-MOTOR-TARIFF-2026.1",
        routing_reason="Claim registered",
        payload={"channel": "web"},
    )
    db_session.add(first)
    await db_session.flush()

    second = AuditLog(
        claim_id=claim.id,
        sequence=2,
        event_type="ROUTING_DECISION",
        actor="claim-settlement-workflow",
        rule_version="IN-MOTOR-TARIFF-2026.1",
        model_version="gemini-2.5-flash",
        routing_decision=RoutingDecision.STP_APPROVE,
        routing_reason="Minor damage, fraud score 0.05, payout under STP cap",
        payload={"net_payable_inr": "10800.00"},
        previous_hash=first.record_hash,
    )
    db_session.add(second)
    await db_session.commit()

    rows = (
        await db_session.execute(
            select(AuditLog).where(AuditLog.claim_id == claim.id).order_by(AuditLog.sequence)
        )
    ).scalars().all()
    assert [r.sequence for r in rows] == [1, 2]
    assert all(len(r.record_hash) == 64 for r in rows)
    assert rows[1].previous_hash == rows[0].record_hash

    db_session.expire_all()
    reloaded = (
        await db_session.execute(select(AuditLog).where(AuditLog.sequence == 2))
    ).scalar_one()
    assert reloaded.verify(), "hash must be stable after DB round-trip"


async def test_audit_log_tamper_is_detectable(db_session: AsyncSession) -> None:
    claim = await _make_claim(db_session)
    log = AuditLog(
        claim_id=claim.id,
        sequence=1,
        event_type="ROUTING_DECISION",
        actor="claim-settlement-workflow",
        rule_version="IN-MOTOR-TARIFF-2026.1",
        routing_decision=RoutingDecision.STP_APPROVE,
        routing_reason="Within STP limits",
        payload={"net_payable_inr": "10800.00"},
    )
    db_session.add(log)
    await db_session.flush()
    assert log.verify()

    log.payload = {"net_payable_inr": "99999.00"}
    assert not log.verify()
    with pytest.raises(ImmutableAuditLogError):
        await db_session.flush()
    await db_session.rollback()


async def test_audit_log_cannot_be_deleted(db_session: AsyncSession) -> None:
    claim = await _make_claim(db_session)
    log = AuditLog(
        claim_id=claim.id,
        sequence=1,
        event_type="FNOL_RECEIVED",
        actor="customer-portal",
        rule_version="IN-MOTOR-TARIFF-2026.1",
        routing_reason="Claim registered",
    )
    db_session.add(log)
    await db_session.flush()

    await db_session.delete(log)
    with pytest.raises(ImmutableAuditLogError):
        await db_session.flush()
    await db_session.rollback()

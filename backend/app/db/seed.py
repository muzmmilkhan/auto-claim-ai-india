"""Seed realistic Indian reference data: 5 policyholders, vehicles, motor policies and
an OEM part rate card (INR, pre-GST) per make/model.

Run locally (creates tables if missing, idempotent upsert on natural keys)::

    uv run python -m backend.app.db.seed

Seeded fleet (each maps to a claim scenario used by later phases):

=====================  ===============  ===========================================
Vehicle                Registration     Policy highlights
=====================  ===============  ===========================================
Maruti Suzuki Baleno   MH-12-XY-4821    Zero-Dep + Consumables (Green Lane STP)
Hyundai Creta          KA-05-MN-7732    No add-ons, 2021 build (depreciation + cap)
Tata Nexon EV          MH-01-DE-9012    Zero-Dep, no Engine Protect (severe/HITL)
Honda City             DL-3C-CA-5678    Consumables + Engine Protect, ₹2,500 vol. ded.
Royal Enfield Classic  TN-07-CK-3345    Two-wheeler, ₹500 voluntary deductible
=====================  ===============  ===========================================

GST on rate-card lines follows the platform rule set: 28% on auto parts, 18% on
consumables; labour/paint (18%) is applied by the rule engine, not stored here.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from typing import Any, TypeVar

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import get_settings
from backend.app.db.models import Base, Customer, OEMPartRate, Policy, Vehicle
from backend.app.db.session import build_engine, build_sessionmaker, create_all_tables
from backend.app.schemas.claim_schemas import FuelType, MaterialCategory, VehicleClass

INSURER_NAME = "Bharat Digital General Insurance Ltd."

RPN = MaterialCategory.RUBBER_PLASTIC_NYLON
GLASS = MaterialCategory.GLASS
METAL = MaterialCategory.METAL
FIBERGLASS = MaterialCategory.FIBERGLASS
CONSUMABLE = MaterialCategory.CONSUMABLE

GST_PARTS = Decimal("28")
GST_CONSUMABLES = Decimal("18")


# =============================================================================
# Seed record specs (pure data — reused by mock Vahan/Parivahan adapters & tests)
# =============================================================================


@dataclass(frozen=True, slots=True)
class CustomerSeed:
    full_name: str
    mobile: str
    email: str
    city: str
    state: str
    pincode: str
    upi_vpa: str
    dl_number: str
    dl_valid_until: date


@dataclass(frozen=True, slots=True)
class VehicleSeed:
    registration_number: str
    make: str
    model: str
    variant: str
    vehicle_class: VehicleClass
    fuel_type: FuelType
    cubic_capacity_cc: int | None
    battery_capacity_kwh: Decimal | None
    manufacturing_year: int
    registration_date: date
    chassis_number: str
    engine_number: str
    rto_code: str
    colour: str


@dataclass(frozen=True, slots=True)
class PolicySeed:
    policy_number: str
    start_date: date
    end_date: date
    idv_inr: Decimal
    ncb_percent: Decimal
    zero_depreciation: bool
    consumables_cover: bool
    engine_protect: bool
    return_to_invoice: bool
    voluntary_deductible_inr: Decimal
    premium_paid_inr: Decimal
    insurer_name: str = INSURER_NAME
    is_active: bool = True


@dataclass(frozen=True, slots=True)
class SeedProfile:
    customer: CustomerSeed
    vehicle: VehicleSeed
    policy: PolicySeed


@dataclass(frozen=True, slots=True)
class PartRateSeed:
    make: str
    model: str
    part_code: str
    part_name: str
    material_category: MaterialCategory
    hsn_code: str
    oem_price_inr: Decimal
    gst_rate_percent: Decimal
    labour_charge_inr: Decimal
    paint_charge_inr: Decimal


SEED_PROFILES: tuple[SeedProfile, ...] = (
    SeedProfile(
        customer=CustomerSeed(
            full_name="Aarav Deshpande",
            mobile="9822012345",
            email="aarav.deshpande@example.in",
            city="Pune",
            state="Maharashtra",
            pincode="411045",
            upi_vpa="aarav.deshpande@okhdfcbank",
            dl_number="MH1220150034521",
            dl_valid_until=date(2035, 3, 14),
        ),
        vehicle=VehicleSeed(
            registration_number="MH-12-XY-4821",
            make="Maruti Suzuki",
            model="Baleno",
            variant="Alpha 1.2 AGS",
            vehicle_class=VehicleClass.PRIVATE_CAR,
            fuel_type=FuelType.PETROL,
            cubic_capacity_cc=1197,
            battery_capacity_kwh=None,
            manufacturing_year=2024,
            registration_date=date(2024, 2, 20),
            chassis_number="MA3NYFB1SPA123456",
            engine_number="K12NP7654321",
            rto_code="MH12",
            colour="Nexa Blue",
        ),
        policy=PolicySeed(
            policy_number="BDGI/MOT/2026/000101",
            start_date=date(2026, 2, 20),
            end_date=date(2027, 2, 19),
            idv_inr=Decimal("745000.00"),
            ncb_percent=Decimal("20"),
            zero_depreciation=True,
            consumables_cover=True,
            engine_protect=False,
            return_to_invoice=True,
            voluntary_deductible_inr=Decimal("0.00"),
            premium_paid_inr=Decimal("18450.00"),
        ),
    ),
    SeedProfile(
        customer=CustomerSeed(
            full_name="Kavya Reddy",
            mobile="9845098765",
            email="kavya.reddy@example.in",
            city="Bengaluru",
            state="Karnataka",
            pincode="560034",
            upi_vpa="kavya.reddy@ybl",
            dl_number="KA0520170012345",
            dl_valid_until=date(2037, 6, 2),
        ),
        vehicle=VehicleSeed(
            registration_number="KA-05-MN-7732",
            make="Hyundai",
            model="Creta",
            variant="SX 1.5 MPi IVT",
            vehicle_class=VehicleClass.PRIVATE_CAR,
            fuel_type=FuelType.PETROL,
            cubic_capacity_cc=1497,
            battery_capacity_kwh=None,
            manufacturing_year=2021,
            registration_date=date(2021, 11, 15),
            chassis_number="MALPC81BLMM123789",
            engine_number="G4FLMU456123",
            rto_code="KA05",
            colour="Polar White",
        ),
        policy=PolicySeed(
            policy_number="BDGI/MOT/2026/000102",
            start_date=date(2026, 3, 1),
            end_date=date(2027, 2, 28),
            idv_inr=Decimal("920000.00"),
            ncb_percent=Decimal("35"),
            zero_depreciation=False,
            consumables_cover=False,
            engine_protect=False,
            return_to_invoice=False,
            voluntary_deductible_inr=Decimal("0.00"),
            premium_paid_inr=Decimal("21300.00"),
        ),
    ),
    SeedProfile(
        customer=CustomerSeed(
            full_name="Rohan Mehta",
            mobile="9769123456",
            email="rohan.mehta@example.in",
            city="Mumbai",
            state="Maharashtra",
            pincode="400050",
            upi_vpa="rohan.mehta@oksbi",
            dl_number="MH0120160056789",
            dl_valid_until=date(2036, 1, 21),
        ),
        vehicle=VehicleSeed(
            registration_number="MH-01-DE-9012",
            make="Tata Motors",
            model="Nexon EV",
            variant="Empowered+ LR 45",
            vehicle_class=VehicleClass.PRIVATE_CAR,
            fuel_type=FuelType.ELECTRIC,
            cubic_capacity_cc=None,
            battery_capacity_kwh=Decimal("45.00"),
            manufacturing_year=2023,
            registration_date=date(2023, 9, 28),
            chassis_number="MAT612345PNA98765",
            engine_number="PMSM23E004512",
            rto_code="MH01",
            colour="Empowered Oxide",
        ),
        policy=PolicySeed(
            policy_number="BDGI/MOT/2026/000103",
            start_date=date(2026, 9, 28),
            end_date=date(2027, 9, 27),
            idv_inr=Decimal("1380000.00"),
            ncb_percent=Decimal("20"),
            zero_depreciation=True,
            consumables_cover=False,
            engine_protect=False,
            return_to_invoice=False,
            voluntary_deductible_inr=Decimal("0.00"),
            premium_paid_inr=Decimal("29875.00"),
        ),
    ),
    SeedProfile(
        customer=CustomerSeed(
            full_name="Priya Sharma",
            mobile="9811045678",
            email="priya.sharma@example.in",
            city="New Delhi",
            state="Delhi",
            pincode="110017",
            upi_vpa="priya.sharma@paytm",
            dl_number="DL0320140098765",
            dl_valid_until=date(2034, 10, 9),
        ),
        vehicle=VehicleSeed(
            registration_number="DL-3C-CA-5678",
            make="Honda",
            model="City",
            variant="ZX i-VTEC CVT",
            vehicle_class=VehicleClass.PRIVATE_CAR,
            fuel_type=FuelType.PETROL,
            cubic_capacity_cc=1498,
            battery_capacity_kwh=None,
            manufacturing_year=2020,
            registration_date=date(2020, 8, 10),
            chassis_number="MAKGM651XLN204567",
            engine_number="L15ZF1234567",
            rto_code="DL3C",
            colour="Radiant Red Metallic",
        ),
        policy=PolicySeed(
            policy_number="BDGI/MOT/2026/000104",
            start_date=date(2026, 8, 10),
            end_date=date(2027, 8, 9),
            idv_inr=Decimal("610000.00"),
            ncb_percent=Decimal("50"),
            zero_depreciation=False,
            consumables_cover=True,
            engine_protect=True,
            return_to_invoice=False,
            voluntary_deductible_inr=Decimal("2500.00"),
            premium_paid_inr=Decimal("12980.00"),
        ),
    ),
    SeedProfile(
        customer=CustomerSeed(
            full_name="Arjun Iyer",
            mobile="9840123456",
            email="arjun.iyer@example.in",
            city="Chennai",
            state="Tamil Nadu",
            pincode="600020",
            upi_vpa="arjun.iyer@okicici",
            dl_number="TN0720190045678",
            dl_valid_until=date(2039, 5, 30),
        ),
        vehicle=VehicleSeed(
            registration_number="TN-07-CK-3345",
            make="Royal Enfield",
            model="Classic 350",
            variant="Signals Dual-Channel ABS",
            vehicle_class=VehicleClass.TWO_WHEELER,
            fuel_type=FuelType.PETROL,
            cubic_capacity_cc=349,
            battery_capacity_kwh=None,
            manufacturing_year=2022,
            registration_date=date(2022, 4, 5),
            chassis_number="ME3U3S5C1NA765432",
            engine_number="U3S5C1NA112233",
            rto_code="TN07",
            colour="Marsh Grey",
        ),
        policy=PolicySeed(
            policy_number="BDGI/MOT/2026/000105",
            start_date=date(2026, 4, 5),
            end_date=date(2027, 4, 4),
            idv_inr=Decimal("152000.00"),
            ncb_percent=Decimal("25"),
            zero_depreciation=False,
            consumables_cover=False,
            engine_protect=False,
            return_to_invoice=False,
            voluntary_deductible_inr=Decimal("500.00"),
            premium_paid_inr=Decimal("3120.00"),
        ),
    ),
)


# Row: (code suffix, part name, material, HSN, OEM price, labour, paint) — INR, pre-GST
_RateRow = tuple[str, str, MaterialCategory, str, str, str, str]


def _rate_card(make: str, model: str, prefix: str, rows: list[_RateRow]) -> list[PartRateSeed]:
    return [
        PartRateSeed(
            make=make,
            model=model,
            part_code=f"{prefix}-{suffix}",
            part_name=name,
            material_category=material,
            hsn_code=hsn,
            oem_price_inr=Decimal(price),
            gst_rate_percent=GST_CONSUMABLES if material is CONSUMABLE else GST_PARTS,
            labour_charge_inr=Decimal(labour),
            paint_charge_inr=Decimal(paint),
        )
        for suffix, name, material, hsn, price, labour, paint in rows
    ]


OEM_RATE_CARD: tuple[PartRateSeed, ...] = tuple(
    _rate_card(
        "Maruti Suzuki",
        "Baleno",
        "MSB",
        [
            ("FBMP", "Front Bumper", RPN, "8708", "4850.00", "650.00", "2200.00"),
            ("RBMP", "Rear Bumper", RPN, "8708", "5200.00", "600.00", "2400.00"),
            ("FOGL", "Fog Lamp Assembly LH", RPN, "8512", "1750.00", "350.00", "0.00"),
            ("HDLL", "Headlamp Assembly LH", RPN, "8512", "7900.00", "450.00", "0.00"),
            ("GRIL", "Front Grille", RPN, "8708", "2450.00", "300.00", "0.00"),
            ("ORVR", "ORVM Assembly RH", RPN, "8708", "3250.00", "250.00", "0.00"),
            ("BNET", "Bonnet", METAL, "8708", "9800.00", "900.00", "3600.00"),
            ("FDRR", "Front Door Shell RH", METAL, "8708", "14500.00", "1200.00", "4200.00"),
            ("FNDL", "Front Fender LH", METAL, "8708", "3900.00", "600.00", "2100.00"),
            ("WSGL", "Windshield Glass", GLASS, "7007", "7600.00", "900.00", "0.00"),
            ("EOIL", "Engine Oil 0W-16 (3.5 L)", CONSUMABLE, "2710", "1450.00", "0.00", "0.00"),
            ("CLNT", "Coolant (2 L)", CONSUMABLE, "3820", "650.00", "0.00", "0.00"),
            ("NBKT", "Nuts, Bolts & Clips Kit", CONSUMABLE, "7318", "380.00", "0.00", "0.00"),
        ],
    )
    + _rate_card(
        "Hyundai",
        "Creta",
        "HYC",
        [
            ("FBMP", "Front Bumper", RPN, "8708", "6400.00", "750.00", "2600.00"),
            ("RBMP", "Rear Bumper", RPN, "8708", "6900.00", "700.00", "2700.00"),
            ("FOGL", "Fog Lamp Assembly LH", RPN, "8512", "2350.00", "400.00", "0.00"),
            ("HDLL", "Headlamp Assembly LH", RPN, "8512", "14800.00", "500.00", "0.00"),
            ("GRIL", "Radiator Grille", RPN, "8708", "4900.00", "350.00", "0.00"),
            ("ORVR", "ORVM Assembly RH", RPN, "8708", "5600.00", "300.00", "0.00"),
            ("BNET", "Bonnet", METAL, "8708", "13200.00", "1100.00", "4100.00"),
            ("FDRR", "Front Door Shell RH", METAL, "8708", "18600.00", "1500.00", "4800.00"),
            ("FNDR", "Front Fender RH", METAL, "8708", "5400.00", "700.00", "2400.00"),
            ("WSGL", "Windshield Glass", GLASS, "7007", "11900.00", "1100.00", "0.00"),
            ("EOIL", "Engine Oil 5W-30 (4 L)", CONSUMABLE, "2710", "2100.00", "0.00", "0.00"),
            ("CLNT", "Coolant (3 L)", CONSUMABLE, "3820", "780.00", "0.00", "0.00"),
            ("NBKT", "Nuts, Bolts & Clips Kit", CONSUMABLE, "7318", "450.00", "0.00", "0.00"),
        ],
    )
    + _rate_card(
        "Tata Motors",
        "Nexon EV",
        "TNE",
        [
            ("FBMP", "Front Bumper", RPN, "8708", "7200.00", "750.00", "2700.00"),
            ("RBMP", "Rear Bumper", RPN, "8708", "6800.00", "700.00", "2600.00"),
            ("FOGL", "Fog Lamp Assembly LH", RPN, "8512", "2600.00", "400.00", "0.00"),
            ("HDLL", "LED Headlamp Assembly LH", RPN, "8512", "18500.00", "550.00", "0.00"),
            ("CPFL", "Charging Port Flap", RPN, "8708", "1850.00", "250.00", "800.00"),
            ("ORVR", "ORVM Assembly RH", RPN, "8708", "6200.00", "300.00", "0.00"),
            ("HVBP", "High-Voltage Battery Pack 45 kWh", RPN, "8507", "585000.00", "8500.00", "0.00"),
            ("BNET", "Bonnet", METAL, "8708", "12400.00", "1100.00", "4000.00"),
            ("FDRR", "Front Door Shell RH", METAL, "8708", "17900.00", "1500.00", "4700.00"),
            ("FNDR", "Front Fender RH", METAL, "8708", "4800.00", "700.00", "2300.00"),
            ("WSGL", "Windshield Glass (Acoustic)", GLASS, "7007", "10400.00", "1100.00", "0.00"),
            ("RGOL", "Reduction Gear Oil (1 L)", CONSUMABLE, "2710", "680.00", "0.00", "0.00"),
            ("CLNT", "Battery Thermal Coolant (4 L)", CONSUMABLE, "3820", "950.00", "0.00", "0.00"),
            ("BRFL", "Brake Fluid DOT 4 (0.5 L)", CONSUMABLE, "3819", "420.00", "0.00", "0.00"),
            ("NBKT", "Nuts, Bolts & Clips Kit", CONSUMABLE, "7318", "450.00", "0.00", "0.00"),
        ],
    )
    + _rate_card(
        "Honda",
        "City",
        "HCC",
        [
            ("FBMP", "Front Bumper", RPN, "8708", "5900.00", "700.00", "2500.00"),
            ("RBMP", "Rear Bumper", RPN, "8708", "6300.00", "650.00", "2500.00"),
            ("FOGL", "Fog Lamp Assembly LH", RPN, "8512", "2150.00", "350.00", "0.00"),
            ("HDLL", "LED Headlamp Assembly LH", RPN, "8512", "12600.00", "500.00", "0.00"),
            ("GRIL", "Front Grille", RPN, "8708", "3600.00", "300.00", "0.00"),
            ("ORVR", "ORVM Assembly RH", RPN, "8708", "4900.00", "300.00", "0.00"),
            ("SPLR", "Rear Boot Spoiler", FIBERGLASS, "8708", "3400.00", "350.00", "1200.00"),
            ("BNET", "Bonnet", METAL, "8708", "11800.00", "1000.00", "3900.00"),
            ("FDRR", "Front Door Shell RH", METAL, "8708", "16900.00", "1400.00", "4500.00"),
            ("FNDR", "Front Fender RH", METAL, "8708", "4600.00", "650.00", "2200.00"),
            ("WSGL", "Windshield Glass", GLASS, "7007", "9800.00", "1000.00", "0.00"),
            ("EOIL", "Engine Oil 0W-20 (3.7 L)", CONSUMABLE, "2710", "1950.00", "0.00", "0.00"),
            ("CLNT", "Coolant (2.5 L)", CONSUMABLE, "3820", "720.00", "0.00", "0.00"),
            ("ACGS", "AC Refrigerant R134a Recharge", CONSUMABLE, "2903", "1200.00", "0.00", "0.00"),
            ("NBKT", "Nuts, Bolts & Clips Kit", CONSUMABLE, "7318", "400.00", "0.00", "0.00"),
        ],
    )
    + _rate_card(
        "Royal Enfield",
        "Classic 350",
        "REC",
        [
            ("FTNK", "Fuel Tank", METAL, "8714", "8900.00", "400.00", "2800.00"),
            ("FMDG", "Front Mudguard", METAL, "8714", "1650.00", "200.00", "900.00"),
            ("RMDG", "Rear Mudguard", METAL, "8714", "1450.00", "200.00", "850.00"),
            ("SPNL", "Side Panel LH", METAL, "8714", "1250.00", "150.00", "650.00"),
            ("CRGD", "Engine Crash Guard", METAL, "8714", "2350.00", "200.00", "0.00"),
            ("CLLV", "Clutch Lever", METAL, "8714", "280.00", "80.00", "0.00"),
            ("BRLV", "Front Brake Lever", METAL, "8714", "290.00", "80.00", "0.00"),
            ("HDLP", "Headlamp Assembly", RPN, "8512", "2950.00", "250.00", "0.00"),
            ("TLLP", "Tail Lamp Assembly", RPN, "8512", "850.00", "120.00", "0.00"),
            ("INDF", "Front Indicator LH", RPN, "8512", "380.00", "80.00", "0.00"),
            ("RVMR", "Rear View Mirror RH", RPN, "8714", "420.00", "50.00", "0.00"),
            ("TYRF", "Front Tyre 100/90-19", RPN, "4011", "2450.00", "150.00", "0.00"),
            ("EOIL", "Engine Oil 15W-50 (2.2 L)", CONSUMABLE, "2710", "980.00", "0.00", "0.00"),
            ("BRFL", "Brake Fluid DOT 4 (0.25 L)", CONSUMABLE, "3819", "210.00", "0.00", "0.00"),
            ("NBKT", "Nuts, Bolts & Washers Kit", CONSUMABLE, "7318", "180.00", "0.00", "0.00"),
        ],
    )
)


# =============================================================================
# Idempotent upsert
# =============================================================================

ModelT = TypeVar("ModelT", bound=Base)


@dataclass(frozen=True, slots=True)
class SeedSummary:
    customers_created: int
    vehicles_created: int
    policies_created: int
    part_rates_created: int
    records_updated: int

    @property
    def total_created(self) -> int:
        return (
            self.customers_created
            + self.vehicles_created
            + self.policies_created
            + self.part_rates_created
        )


async def _upsert(
    session: AsyncSession,
    model: type[ModelT],
    lookup: dict[str, Any],
    values: dict[str, Any],
) -> tuple[ModelT, bool]:
    """Insert ``model`` if no row matches ``lookup``; otherwise refresh its fields.

    Returns ``(instance, created)``.
    """
    stmt = select(model).filter_by(**lookup)
    existing = (await session.execute(stmt)).scalar_one_or_none()
    if existing is None:
        instance = model(**lookup, **values)
        session.add(instance)
        await session.flush()
        return instance, True
    for field_name, value in values.items():
        if getattr(existing, field_name) != value:
            setattr(existing, field_name, value)
    await session.flush()
    return existing, False


async def seed_database(session: AsyncSession) -> SeedSummary:
    """Upsert all seed customers, vehicles, policies and OEM rate-card lines.

    Safe to run repeatedly; commits once at the end.
    """
    counts = {"customers": 0, "vehicles": 0, "policies": 0, "part_rates": 0, "updated": 0}

    def _tally(bucket: str, created: bool) -> None:
        counts[bucket if created else "updated"] += 1

    for profile in SEED_PROFILES:
        customer_values = asdict(profile.customer)
        customer, created = await _upsert(
            session, Customer, {"mobile": customer_values.pop("mobile")}, customer_values
        )
        _tally("customers", created)

        vehicle_values = asdict(profile.vehicle)
        vehicle, created = await _upsert(
            session,
            Vehicle,
            {"registration_number": vehicle_values.pop("registration_number")},
            vehicle_values,
        )
        _tally("vehicles", created)

        policy_values = asdict(profile.policy)
        policy_values |= {"customer_id": customer.id, "vehicle_id": vehicle.id}
        _, created = await _upsert(
            session,
            Policy,
            {"policy_number": policy_values.pop("policy_number")},
            policy_values,
        )
        _tally("policies", created)

    for rate in OEM_RATE_CARD:
        rate_values = asdict(rate)
        lookup = {key: rate_values.pop(key) for key in ("make", "model", "part_code")}
        _, created = await _upsert(session, OEMPartRate, lookup, rate_values)
        _tally("part_rates", created)

    await session.commit()
    return SeedSummary(
        customers_created=counts["customers"],
        vehicles_created=counts["vehicles"],
        policies_created=counts["policies"],
        part_rates_created=counts["part_rates"],
        records_updated=counts["updated"],
    )


async def main() -> SeedSummary:
    settings = get_settings()
    engine = build_engine(settings)
    try:
        await create_all_tables(engine)
        async with build_sessionmaker(engine)() as session:
            summary = await seed_database(session)
    finally:
        await engine.dispose()

    print(
        f"Seeded {settings.database_url.split('@')[-1]} -> "
        f"customers +{summary.customers_created}, vehicles +{summary.vehicles_created}, "
        f"policies +{summary.policies_created}, OEM part rates +{summary.part_rates_created}, "
        f"existing records refreshed: {summary.records_updated}"
    )
    return summary


if __name__ == "__main__":
    asyncio.run(main())

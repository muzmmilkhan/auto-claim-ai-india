"""Deterministic IRDAI / Indian Motor Tariff claim settlement engine.

**No LLM ever touches this module.** Agents only *observe* (damage parts, invoice
lines, fraud signals); every rupee of depreciation, GST, deductible and payout is
computed here with ``Decimal`` arithmetic and explained line by line for the
immutable IRDAI audit trail.

Rule set (``RULE_VERSION``)
---------------------------
1. Part depreciation (only when the policy has **no** Zero-Depreciation add-on):

   ======================  =========================================================
   Material                Depreciation
   ======================  =========================================================
   RUBBER_PLASTIC_NYLON    50%  (bumpers, mouldings, lamps, tyres/tubes, batteries)
   GLASS                   30%  (platform rule set; see ``MATERIAL_DEPRECIATION``)
   FIBERGLASS              30%
   METAL                   by vehicle age on the accident date (``METAL_AGE_SLABS``)
   CONSUMABLE              0% when covered (Consumables add-on), else 100% excluded
   ======================  =========================================================

   Metal age slabs follow the Indian Motor Tariff "not exceeding" wording: a vehicle
   exactly 6 months old is still in the Nil slab; one day older moves to 5%.
   Age is measured from the date of first registration to the accident date.

2. Labour and painting are never depreciated.
3. Rate-card reconciliation: a garage unit price more than ``rate_card_tolerance``
   (10%) above the OEM rate card is capped **down to the OEM rate-card price**.
   Prices within tolerance are allowed as quoted. Labour/paint lines that carry a
   ``part_code`` are benchmarked against that part's labour/paint rate.
   When the rate card disagrees with the invoice/agent material classification, the
   rate card wins (protects against model misclassification).
4. GST: 28% on parts, 18% on labour/painting, 18% on consumables (rate-card GST rate
   is used when the line matches the rate card). GST is applied on the depreciated,
   capped taxable value.
5. Compulsory deductible: private car < 1500 cc ₹1,000; >= 1500 cc ₹2,000;
   two-wheeler ₹100; electric private cars (no cc rating) fall in the ₹1,000 slab.
   The policy's voluntary deductible is added on top.
6. Net payable = max(0, gross assessed − deductibles), capped at the policy IDV.
   Gross assessed above 75% of IDV flags a Constructive Total Loss for surveyor review.

All amounts are rounded per line to paise with ROUND_HALF_UP.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.config import Settings, get_settings
from backend.app.schemas.claim_schemas import (
    InvoiceLineItem,
    LineItemSettlement,
    LineItemType,
    MaterialCategory,
    OEMPartRateRead,
    PolicyRead,
    SettlementBreakdown,
    VehicleClass,
    VehicleRead,
)

RULE_VERSION = "IN-MOTOR-TARIFF-2026.1"

PAISE = Decimal("0.01")
ZERO = Decimal("0.00")
HUNDRED = Decimal("100")

MATERIAL_DEPRECIATION: Mapping[MaterialCategory, Decimal] = {
    MaterialCategory.RUBBER_PLASTIC_NYLON: Decimal("50"),
    MaterialCategory.GLASS: Decimal("30"),
    MaterialCategory.FIBERGLASS: Decimal("30"),
    MaterialCategory.CONSUMABLE: Decimal("0"),
}

# (age NOT EXCEEDING n months, metal depreciation %). Beyond the last slab: 50%.
METAL_AGE_SLABS: tuple[tuple[int, Decimal], ...] = (
    (6, Decimal("0")),
    (12, Decimal("5")),
    (24, Decimal("10")),
    (36, Decimal("15")),
    (48, Decimal("25")),
    (60, Decimal("35")),
    (120, Decimal("40")),
)
METAL_DEPRECIATION_OVER_10_YEARS = Decimal("50")

COMPULSORY_DEDUCTIBLE_CAR_BELOW_1500CC = Decimal("1000.00")
COMPULSORY_DEDUCTIBLE_CAR_1500CC_AND_ABOVE = Decimal("2000.00")
COMPULSORY_DEDUCTIBLE_TWO_WHEELER = Decimal("100.00")
CC_THRESHOLD = 1500


# =============================================================================
# Errors
# =============================================================================


class MotorEngineError(ValueError):
    """Base class for deterministic rule-engine input errors."""


class PolicyNotInForceError(MotorEngineError):
    """Accident date falls outside the policy period or the policy is inactive."""


class InvalidVehicleAgeError(MotorEngineError):
    """Accident date precedes the vehicle registration date."""


# =============================================================================
# Inputs
# =============================================================================


class _EngineModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class VehicleProfile(_EngineModel):
    vehicle_class: VehicleClass
    registration_date: date
    cubic_capacity_cc: int | None = Field(default=None, gt=0)
    is_electric: bool = False

    @model_validator(mode="after")
    def _cc_required_for_ice(self) -> VehicleProfile:
        if self.cubic_capacity_cc is None and not self.is_electric:
            raise ValueError("cubic_capacity_cc is required for non-electric vehicles")
        return self

    @classmethod
    def from_vehicle(cls, vehicle: VehicleRead) -> VehicleProfile:
        return cls(
            vehicle_class=vehicle.vehicle_class,
            registration_date=vehicle.registration_date,
            cubic_capacity_cc=vehicle.cubic_capacity_cc,
            is_electric=vehicle.cubic_capacity_cc is None,
        )


class PolicyCoverage(_EngineModel):
    policy_number: str
    start_date: date
    end_date: date
    idv_inr: Decimal = Field(gt=0)
    zero_depreciation: bool
    consumables_cover: bool
    voluntary_deductible_inr: Decimal = Field(default=ZERO, ge=0)
    is_active: bool = True

    @classmethod
    def from_policy(cls, policy: PolicyRead) -> PolicyCoverage:
        return cls(
            policy_number=policy.policy_number,
            start_date=policy.start_date,
            end_date=policy.end_date,
            idv_inr=policy.idv_inr,
            zero_depreciation=policy.zero_depreciation,
            consumables_cover=policy.consumables_cover,
            voluntary_deductible_inr=policy.voluntary_deductible_inr,
            is_active=policy.is_active,
        )


class RateCardEntry(_EngineModel):
    part_code: str
    part_name: str
    material_category: MaterialCategory
    oem_price_inr: Decimal = Field(ge=0)
    gst_rate_percent: Decimal = Field(ge=0, le=28)
    labour_charge_inr: Decimal = Field(default=ZERO, ge=0)
    paint_charge_inr: Decimal = Field(default=ZERO, ge=0)

    @classmethod
    def from_rate(cls, rate: OEMPartRateRead) -> RateCardEntry:
        return cls(
            part_code=rate.part_code,
            part_name=rate.part_name,
            material_category=rate.material_category,
            oem_price_inr=rate.oem_price_inr,
            gst_rate_percent=rate.gst_rate_percent,
            labour_charge_inr=rate.labour_charge_inr,
            paint_charge_inr=rate.paint_charge_inr,
        )


class ClaimLineInput(_EngineModel):
    description: str = Field(min_length=1)
    item_type: LineItemType
    unit_price_inr: Decimal = Field(ge=0)
    quantity: Decimal = Field(default=Decimal("1"), gt=0)
    material_category: MaterialCategory | None = None
    part_code: str | None = None

    @model_validator(mode="after")
    def _material_rules(self) -> ClaimLineInput:
        if self.item_type is LineItemType.CONSUMABLE:
            object.__setattr__(self, "material_category", MaterialCategory.CONSUMABLE)
        elif self.item_type is LineItemType.PART and self.material_category is None:
            raise ValueError("PART lines require a material_category")
        elif self.item_type in (LineItemType.LABOUR, LineItemType.PAINT):
            object.__setattr__(self, "material_category", None)
        return self

    @classmethod
    def from_invoice_item(cls, item: InvoiceLineItem) -> ClaimLineInput:
        """Convert an agent-extracted invoice line (floats) into exact Decimals."""
        return cls(
            description=item.description,
            item_type=item.item_type,
            unit_price_inr=Decimal(str(item.unit_price_inr)).quantize(PAISE, ROUND_HALF_UP),
            quantity=Decimal(str(item.quantity)),
            material_category=item.material_category,
            part_code=item.part_code,
        )


@dataclass(frozen=True, slots=True)
class EngineConfig:
    rule_version: str = RULE_VERSION
    rate_card_tolerance_percent: Decimal = Decimal("10")
    gst_parts_percent: Decimal = Decimal("28")
    gst_labour_percent: Decimal = Decimal("18")
    gst_consumables_percent: Decimal = Decimal("18")
    constructive_total_loss_idv_percent: Decimal = Decimal("75")

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> EngineConfig:
        s = settings or get_settings()
        return cls(
            rule_version=s.rule_version,
            rate_card_tolerance_percent=s.rate_card_tolerance_percent,
            gst_parts_percent=s.gst_rate_parts_percent,
            gst_labour_percent=s.gst_rate_labour_percent,
            gst_consumables_percent=s.gst_rate_consumables_percent,
            constructive_total_loss_idv_percent=s.constructive_total_loss_idv_percent,
        )


# =============================================================================
# Pure rule functions
# =============================================================================


def money(value: Decimal | int | str) -> Decimal:
    """Quantise to paise using ROUND_HALF_UP (never pass floats)."""
    if isinstance(value, float):
        raise TypeError("float amounts are not allowed in the motor engine; use Decimal/str")
    return Decimal(value).quantize(PAISE, rounding=ROUND_HALF_UP)


def percent_of(amount: Decimal, pct: Decimal) -> Decimal:
    return money(amount * pct / HUNDRED)


def format_inr(amount: Decimal) -> str:
    """Format with Indian digit grouping: Decimal('123456.7') -> '₹1,23,456.70'."""
    q = money(amount)
    sign = "-" if q < 0 else ""
    whole, frac = f"{abs(q):.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups: list[str] = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join([*groups, tail])
    return f"{sign}₹{whole}.{frac}"


def add_months(start: date, months: int) -> date:
    """Calendar month addition, clamping to month end (31 Jan + 1 month = 28/29 Feb)."""
    month_index = start.month - 1 + months
    year = start.year + month_index // 12
    month = month_index % 12 + 1
    day = min(start.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def vehicle_age_months(registration_date: date, accident_date: date) -> int:
    """Completed calendar months between first registration and accident."""
    if accident_date < registration_date:
        raise InvalidVehicleAgeError(
            f"accident date {accident_date} precedes registration date {registration_date}"
        )
    months = (accident_date.year - registration_date.year) * 12 + (
        accident_date.month - registration_date.month
    )
    if add_months(registration_date, months) > accident_date:
        months -= 1
    return months


def metal_depreciation_percent(registration_date: date, accident_date: date) -> Decimal:
    """Metal-part depreciation slab using exact 'not exceeding N months' boundaries."""
    if accident_date < registration_date:
        raise InvalidVehicleAgeError(
            f"accident date {accident_date} precedes registration date {registration_date}"
        )
    for slab_months, pct in METAL_AGE_SLABS:
        if accident_date <= add_months(registration_date, slab_months):
            return pct
    return METAL_DEPRECIATION_OVER_10_YEARS


def depreciation_percent(
    material: MaterialCategory | None,
    *,
    zero_depreciation: bool,
    registration_date: date,
    accident_date: date,
) -> Decimal:
    """Depreciation % for a part line; labour/paint (material None) is never depreciated."""
    if material is None or zero_depreciation:
        return Decimal("0")
    if material is MaterialCategory.METAL:
        return metal_depreciation_percent(registration_date, accident_date)
    return MATERIAL_DEPRECIATION[material]


def compulsory_deductible(vehicle: VehicleProfile) -> Decimal:
    if vehicle.vehicle_class is VehicleClass.TWO_WHEELER:
        return COMPULSORY_DEDUCTIBLE_TWO_WHEELER
    if vehicle.cubic_capacity_cc is None:  # electric private car
        return COMPULSORY_DEDUCTIBLE_CAR_BELOW_1500CC
    if vehicle.cubic_capacity_cc < CC_THRESHOLD:
        return COMPULSORY_DEDUCTIBLE_CAR_BELOW_1500CC
    return COMPULSORY_DEDUCTIBLE_CAR_1500CC_AND_ABOVE


def gst_rate_percent(
    item_type: LineItemType, config: EngineConfig, rate_card: RateCardEntry | None = None
) -> Decimal:
    if item_type in (LineItemType.LABOUR, LineItemType.PAINT):
        return config.gst_labour_percent
    if rate_card is not None:
        return rate_card.gst_rate_percent
    if item_type is LineItemType.CONSUMABLE:
        return config.gst_consumables_percent
    return config.gst_parts_percent


def rate_card_reference_unit(line: ClaimLineInput, rate_card: RateCardEntry) -> Decimal | None:
    """OEM benchmark unit price for the line type; None if the rate card has no benchmark."""
    reference = {
        LineItemType.PART: rate_card.oem_price_inr,
        LineItemType.CONSUMABLE: rate_card.oem_price_inr,
        LineItemType.LABOUR: rate_card.labour_charge_inr,
        LineItemType.PAINT: rate_card.paint_charge_inr,
    }[line.item_type]
    return reference if reference > 0 else None


def apply_rate_card_cap(
    quoted_unit: Decimal, reference_unit: Decimal | None, tolerance_percent: Decimal
) -> tuple[Decimal, bool]:
    """Return ``(allowed_unit_price, capped)``.

    A quote more than ``tolerance_percent`` above the reference is capped to the
    reference price; anything within tolerance is allowed as quoted.
    """
    if reference_unit is None:
        return quoted_unit, False
    ceiling = reference_unit * (HUNDRED + tolerance_percent) / HUNDRED
    if quoted_unit > ceiling:
        return reference_unit, True
    return quoted_unit, False


def is_policy_in_force(policy: PolicyCoverage, accident_date: date) -> bool:
    return policy.is_active and policy.start_date <= accident_date <= policy.end_date


# =============================================================================
# Settlement
# =============================================================================


@dataclass(slots=True)
class _Totals:
    quoted: Decimal = ZERO
    allowed: Decimal = ZERO
    depreciation: Decimal = ZERO
    excluded: Decimal = ZERO
    gst: Decimal = ZERO
    payable: Decimal = ZERO
    notes: list[str] = field(default_factory=list)


def _settle_line(
    line: ClaimLineInput,
    *,
    rate_card: RateCardEntry | None,
    policy: PolicyCoverage,
    vehicle: VehicleProfile,
    accident_date: date,
    config: EngineConfig,
) -> LineItemSettlement:
    qty = line.quantity
    quoted_unit = money(line.unit_price_inr)
    quoted_amount = money(quoted_unit * qty)
    notes: list[str] = []

    material = line.material_category
    if rate_card is not None and line.item_type in (LineItemType.PART, LineItemType.CONSUMABLE):
        if material is not rate_card.material_category:
            notes.append(
                f"material reclassified {material.value if material else 'NONE'} -> "
                f"{rate_card.material_category.value} per OEM rate card {rate_card.part_code}"
            )
        material = rate_card.material_category
    item_type = LineItemType.CONSUMABLE if material is MaterialCategory.CONSUMABLE else line.item_type

    gst_pct = gst_rate_percent(item_type, config, rate_card)

    # 1. Consumables exclusion
    if item_type is LineItemType.CONSUMABLE and not policy.consumables_cover:
        notes.append(
            f"consumable excluded 100% ({format_inr(quoted_amount)}): "
            "policy has no Consumables add-on"
        )
        return LineItemSettlement(
            description=line.description,
            item_type=item_type,
            material_category=material,
            part_code=line.part_code,
            quantity=qty,
            quoted_amount_inr=quoted_amount,
            rate_card_amount_inr=None,
            allowed_amount_inr=ZERO,
            rate_card_capped=False,
            depreciation_percent=Decimal("0.00"),
            depreciation_amount_inr=ZERO,
            gst_rate_percent=money(gst_pct),
            gst_amount_inr=ZERO,
            payable_amount_inr=ZERO,
            excluded=True,
            explanation="; ".join(notes),
        )

    # 2. Rate-card reconciliation
    reference_unit = (
        rate_card_reference_unit(line.model_copy(update={"item_type": item_type}), rate_card)
        if rate_card is not None
        else None
    )
    allowed_unit, capped = apply_rate_card_cap(
        quoted_unit, reference_unit, config.rate_card_tolerance_percent
    )
    rate_card_amount = money(reference_unit * qty) if reference_unit is not None else None
    allowed_amount = money(allowed_unit * qty)
    if capped:
        notes.append(
            f"garage quote {format_inr(quoted_amount)} exceeds OEM rate card "
            f"{format_inr(rate_card_amount or ZERO)} by more than "
            f"{config.rate_card_tolerance_percent}%; capped to {format_inr(allowed_amount)} "
            f"(disallowed {format_inr(quoted_amount - allowed_amount)})"
        )
    elif reference_unit is None:
        notes.append(
            f"quoted {format_inr(quoted_amount)} allowed as quoted: "
            "no OEM rate-card benchmark (surveyor to verify)"
        )
    else:
        notes.append(
            f"quoted {format_inr(quoted_amount)} allowed (within {config.rate_card_tolerance_percent}% "
            f"of rate card {format_inr(rate_card_amount or ZERO)})"
        )

    # 3. Depreciation
    dep_pct = depreciation_percent(
        material if item_type in (LineItemType.PART, LineItemType.CONSUMABLE) else None,
        zero_depreciation=policy.zero_depreciation,
        registration_date=vehicle.registration_date,
        accident_date=accident_date,
    )
    dep_amount = percent_of(allowed_amount, dep_pct)
    if item_type in (LineItemType.LABOUR, LineItemType.PAINT):
        notes.append("labour/paint: no depreciation")
    elif policy.zero_depreciation:
        notes.append("Zero-Depreciation add-on: 0% depreciation")
    elif item_type is LineItemType.CONSUMABLE:
        notes.append("Consumables add-on: covered in full, 0% depreciation")
    elif material is MaterialCategory.METAL:
        notes.append(
            f"METAL depreciation {dep_pct}% for vehicle age "
            f"{vehicle_age_months(vehicle.registration_date, accident_date)} months: "
            f"-{format_inr(dep_amount)}"
        )
    else:
        notes.append(f"{material.value if material else ''} depreciation {dep_pct}%: -{format_inr(dep_amount)}")

    # 4. GST on depreciated taxable value
    taxable = allowed_amount - dep_amount
    gst_amount = percent_of(taxable, gst_pct)
    payable = money(taxable + gst_amount)
    notes.append(
        f"GST {gst_pct}% on {format_inr(taxable)} = {format_inr(gst_amount)}; "
        f"payable {format_inr(payable)}"
    )

    return LineItemSettlement(
        description=line.description,
        item_type=item_type,
        material_category=material,
        part_code=line.part_code,
        quantity=qty,
        quoted_amount_inr=quoted_amount,
        rate_card_amount_inr=rate_card_amount,
        allowed_amount_inr=allowed_amount,
        rate_card_capped=capped,
        depreciation_percent=money(dep_pct),
        depreciation_amount_inr=dep_amount,
        gst_rate_percent=money(gst_pct),
        gst_amount_inr=gst_amount,
        payable_amount_inr=payable,
        excluded=False,
        explanation="; ".join(notes),
    )


def build_rate_card_index(entries: Iterable[RateCardEntry]) -> dict[str, RateCardEntry]:
    index: dict[str, RateCardEntry] = {}
    for entry in entries:
        if entry.part_code in index:
            raise MotorEngineError(f"duplicate rate card part_code {entry.part_code}")
        index[entry.part_code] = entry
    return index


def settle_claim(
    *,
    lines: Sequence[ClaimLineInput],
    policy: PolicyCoverage,
    vehicle: VehicleProfile,
    accident_date: date,
    rate_card: Mapping[str, RateCardEntry] | Iterable[RateCardEntry] = (),
    config: EngineConfig | None = None,
) -> SettlementBreakdown:
    """Compute the full deterministic settlement for one claim.

    Raises:
        PolicyNotInForceError: accident outside policy period / inactive policy.
        InvalidVehicleAgeError: accident before vehicle registration.
        MotorEngineError: no claim lines supplied.
    """
    cfg = config or EngineConfig()
    if not lines:
        raise MotorEngineError("at least one claim line is required")
    if not is_policy_in_force(policy, accident_date):
        raise PolicyNotInForceError(
            f"policy {policy.policy_number} not in force on {accident_date} "
            f"(period {policy.start_date}..{policy.end_date}, active={policy.is_active})"
        )
    age_months = vehicle_age_months(vehicle.registration_date, accident_date)
    index = rate_card if isinstance(rate_card, Mapping) else build_rate_card_index(rate_card)

    settled: list[LineItemSettlement] = []
    totals = _Totals()
    for line in lines:
        entry = index.get(line.part_code) if line.part_code else None
        result = _settle_line(
            line,
            rate_card=entry,
            policy=policy,
            vehicle=vehicle,
            accident_date=accident_date,
            config=cfg,
        )
        settled.append(result)
        totals.quoted += result.quoted_amount_inr
        totals.allowed += result.allowed_amount_inr
        totals.depreciation += result.depreciation_amount_inr
        totals.gst += result.gst_amount_inr
        totals.payable += result.payable_amount_inr
        if result.excluded:
            totals.excluded += result.quoted_amount_inr

    compulsory = compulsory_deductible(vehicle)
    voluntary = money(policy.voluntary_deductible_inr)
    gross = money(totals.payable)
    after_deductibles = max(ZERO, gross - compulsory - voluntary)
    idv = money(policy.idv_inr)
    idv_capped = after_deductibles > idv
    net = min(after_deductibles, idv)
    ctl = gross > percent_of(idv, cfg.constructive_total_loss_idv_percent)

    vehicle_desc = (
        "two-wheeler"
        if vehicle.vehicle_class is VehicleClass.TWO_WHEELER
        else ("electric private car" if vehicle.cubic_capacity_cc is None
              else f"private car {vehicle.cubic_capacity_cc} cc")
    )
    totals.notes.append(f"gross assessed loss {format_inr(gross)} across {len(settled)} lines")
    if totals.depreciation:
        totals.notes.append(f"total depreciation deducted {format_inr(totals.depreciation)}")
    if totals.excluded:
        totals.notes.append(f"consumables excluded {format_inr(totals.excluded)} (pre-GST)")
    capped_total = sum(
        (r.quoted_amount_inr - r.allowed_amount_inr for r in settled if r.rate_card_capped), ZERO
    )
    if capped_total:
        totals.notes.append(f"rate-card cap disallowed {format_inr(capped_total)} (pre-GST)")
    totals.notes.append(f"compulsory deductible {format_inr(compulsory)} ({vehicle_desc})")
    if voluntary:
        totals.notes.append(f"voluntary deductible {format_inr(voluntary)}")
    if idv_capped:
        totals.notes.append(f"net payable limited to IDV {format_inr(idv)}")
    if ctl:
        totals.notes.append(
            f"gross loss exceeds {cfg.constructive_total_loss_idv_percent}% of IDV "
            f"{format_inr(idv)}: constructive total loss review required"
        )
    totals.notes.append(f"net payable {format_inr(net)}")

    return SettlementBreakdown(
        rule_version=cfg.rule_version,
        line_items=settled,
        total_quoted_inr=money(totals.quoted),
        total_allowed_pre_tax_inr=money(totals.allowed),
        total_depreciation_inr=money(totals.depreciation),
        total_excluded_inr=money(totals.excluded),
        total_gst_inr=money(totals.gst),
        gross_assessed_inr=gross,
        compulsory_deductible_inr=compulsory,
        voluntary_deductible_inr=voluntary,
        net_payable_inr=net,
        vehicle_age_months=age_months,
        idv_inr=idv,
        idv_capped=idv_capped,
        constructive_total_loss=ctl,
        notes=totals.notes,
    )


def build_audit_payload(
    breakdown: SettlementBreakdown, *, model_version: str | None = None
) -> dict[str, Any]:
    """JSON-safe payload for ``AuditLog.payload`` with full line-item math."""
    return {
        "rule_version": breakdown.rule_version,
        "model_version": model_version,
        "net_payable_inr": str(breakdown.net_payable_inr),
        "settlement": breakdown.model_dump(mode="json"),
        "line_explanations": [
            f"[{i}] {item.description}: {item.explanation}"
            for i, item in enumerate(breakdown.line_items)
        ],
        "claim_notes": list(breakdown.notes),
    }

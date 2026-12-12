"""Pydantic v2 schemas for the Indian motor claim settlement domain.

This module is the single source of truth for:

* Domain enums shared by the DB models, the deterministic IRDAI rule engine and the
  Google ADK agents.
* Indian identifier validation (vehicle registration, Driving Licence, GSTIN, UPI VPA,
  mobile number, PIN code, VIN).
* API request/response DTOs (FNOL intake, policy/vehicle reads, surveyor decisions).
* Strict ``output_schema`` contracts for every ADK specialist agent. Agents only
  *observe and extract*; every rupee figure that drives a payout is computed by
  ``backend/app/rules/indian_motor_engine.py`` and reported via ``SettlementBreakdown``.

Money convention: all computed rupee values are ``Decimal`` quantised to 2 places.
Agent-extracted amounts (read off a garage invoice image) are ``float`` because Gemini
structured output only supports JSON ``number``; the rule engine converts them to
``Decimal`` via ``str()`` before any arithmetic.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

# =============================================================================
# Enums
# =============================================================================


class VehicleClass(StrEnum):
    PRIVATE_CAR = "PRIVATE_CAR"
    TWO_WHEELER = "TWO_WHEELER"


class FuelType(StrEnum):
    PETROL = "PETROL"
    DIESEL = "DIESEL"
    CNG = "CNG"
    ELECTRIC = "ELECTRIC"
    HYBRID = "HYBRID"


class MaterialCategory(StrEnum):
    """IRDAI Motor Tariff depreciation buckets."""

    RUBBER_PLASTIC_NYLON = "RUBBER_PLASTIC_NYLON"
    GLASS = "GLASS"
    FIBERGLASS = "FIBERGLASS"
    METAL = "METAL"
    CONSUMABLE = "CONSUMABLE"


class LineItemType(StrEnum):
    PART = "PART"
    LABOUR = "LABOUR"
    PAINT = "PAINT"
    CONSUMABLE = "CONSUMABLE"


class IncidentType(StrEnum):
    COLLISION = "COLLISION"
    FLOOD_WATERLOGGING = "FLOOD_WATERLOGGING"
    FIRE = "FIRE"
    THEFT = "THEFT"
    VANDALISM = "VANDALISM"
    NATURAL_CALAMITY = "NATURAL_CALAMITY"
    ANIMAL_COLLISION = "ANIMAL_COLLISION"


class DamageSeverity(StrEnum):
    MINOR = "MINOR"
    MODERATE = "MODERATE"
    SEVERE = "SEVERE"
    TOTAL_LOSS = "TOTAL_LOSS"


class DamageType(StrEnum):
    SCRATCH = "SCRATCH"
    SCUFF = "SCUFF"
    DENT = "DENT"
    CRACK = "CRACK"
    SHATTER = "SHATTER"
    BREAK = "BREAK"
    DEFORMATION = "DEFORMATION"
    WATER_INGRESS = "WATER_INGRESS"
    BURN = "BURN"


class RepairAction(StrEnum):
    REPAIR = "REPAIR"
    REPLACE = "REPLACE"


class ClaimStatus(StrEnum):
    FNOL_RECEIVED = "FNOL_RECEIVED"
    AI_PROCESSING = "AI_PROCESSING"
    STP_APPROVED = "STP_APPROVED"
    HITL_PENDING = "HITL_PENDING"
    SURVEYOR_APPROVED = "SURVEYOR_APPROVED"
    SURVEYOR_ADJUSTED = "SURVEYOR_ADJUSTED"
    REJECTED = "REJECTED"
    PAID = "PAID"


class RoutingDecision(StrEnum):
    STP_APPROVE = "STP_APPROVE"
    HITL_ESCALATE = "HITL_ESCALATE"
    REJECTED = "REJECTED"


class DocumentType(StrEnum):
    DAMAGE_PHOTO = "DAMAGE_PHOTO"
    GARAGE_INVOICE = "GARAGE_INVOICE"
    RC_COPY = "RC_COPY"
    DRIVING_LICENCE = "DRIVING_LICENCE"
    POLICE_FIR = "POLICE_FIR"


class FraudRecommendation(StrEnum):
    CLEAR = "CLEAR"
    REVIEW = "REVIEW"
    SIU_REFER = "SIU_REFER"


class SurveyorAction(StrEnum):
    APPROVE = "APPROVE"
    ADJUST = "ADJUST"
    REJECT = "REJECT"


class PayoutChannel(StrEnum):
    UPI = "UPI"
    IMPS = "IMPS"
    NEFT = "NEFT"


# =============================================================================
# Indian identifier validators
# =============================================================================

# Standard series: MH-12-AB-1234 / DL-3C-AB-1234 ; Bharat series: 22-BH-1234-AA
_REG_STANDARD = re.compile(r"^[A-Z]{2}-\d{1,2}[A-Z]?-[A-Z]{1,3}-\d{4}$")
_REG_BHARAT = re.compile(r"^\d{2}-BH-\d{4}-[A-Z]{1,2}$")
# Driving Licence: SS RR YYYY NNNNNNN  (state, RTO, year of issue, serial) = 15 chars
_DL_NUMBER = re.compile(r"^[A-Z]{2}\d{2}(19|20)\d{2}\d{7}$")
_GSTIN = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_UPI_VPA = re.compile(r"^[a-zA-Z0-9.\-_]{2,256}@[a-zA-Z][a-zA-Z0-9]{1,63}$")
_INDIAN_MOBILE = re.compile(r"^[6-9]\d{9}$")
_PINCODE = re.compile(r"^[1-9]\d{5}$")
_VIN = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")
_POLICY_NUMBER = re.compile(r"^[A-Z0-9][A-Z0-9/\-]{5,39}$")


def normalise_registration_number(value: str) -> str:
    """Normalise 'mh 12 ab 1234' / 'MH12AB1234' to canonical 'MH-12-AB-1234'.

    When the input is already separated into 4 tokens (e.g. Delhi 'DL 3C AB 1234')
    the tokens are preserved, because the compact form is ambiguous for RTO codes
    that carry a letter suffix.
    """
    upper = value.strip().upper()
    tokens = [t for t in re.split(r"[\s\-]+", upper) if t]
    if len(tokens) == 4:
        return "-".join(tokens)
    raw = "".join(tokens)
    bharat = re.fullmatch(r"(\d{2})BH(\d{4})([A-Z]{1,2})", raw)
    if bharat:
        return f"{bharat.group(1)}-BH-{bharat.group(2)}-{bharat.group(3)}"
    standard = re.fullmatch(r"([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{4})", raw)
    if standard:
        state, rto, series, number = standard.groups()
        return f"{state}-{rto.zfill(2)}-{series}-{number}"
    return upper


def validate_registration_number(value: str) -> str:
    canonical = normalise_registration_number(value)
    if not (_REG_STANDARD.fullmatch(canonical) or _REG_BHARAT.fullmatch(canonical)):
        raise ValueError(f"invalid Indian vehicle registration number: {value!r}")
    return canonical


def validate_dl_number(value: str) -> str:
    canonical = re.sub(r"[\s\-]", "", value.strip().upper())
    if not _DL_NUMBER.fullmatch(canonical):
        raise ValueError(f"invalid Indian Driving Licence number: {value!r}")
    return canonical


def validate_gstin(value: str) -> str:
    canonical = value.strip().upper()
    if not _GSTIN.fullmatch(canonical):
        raise ValueError(f"invalid GSTIN: {value!r}")
    return canonical


def validate_upi_vpa(value: str) -> str:
    canonical = value.strip()
    if not _UPI_VPA.fullmatch(canonical):
        raise ValueError(f"invalid UPI VPA: {value!r}")
    return canonical.lower()


def validate_indian_mobile(value: str) -> str:
    digits = re.sub(r"[\s\-]", "", value.strip())
    digits = re.sub(r"^(\+91|0091|91)(?=\d{10}$)", "", digits)
    digits = digits.removeprefix("0") if len(digits) == 11 else digits
    if not _INDIAN_MOBILE.fullmatch(digits):
        raise ValueError(f"invalid Indian mobile number: {value!r}")
    return digits


def validate_pincode(value: str) -> str:
    canonical = value.strip()
    if not _PINCODE.fullmatch(canonical):
        raise ValueError(f"invalid Indian PIN code: {value!r}")
    return canonical


def validate_vin(value: str) -> str:
    canonical = value.strip().upper()
    if not _VIN.fullmatch(canonical):
        raise ValueError(f"invalid 17-character chassis number (VIN): {value!r}")
    return canonical


def validate_policy_number(value: str) -> str:
    canonical = value.strip().upper()
    if not _POLICY_NUMBER.fullmatch(canonical):
        raise ValueError(f"invalid policy number: {value!r}")
    return canonical


RegistrationNumber = Annotated[str, AfterValidator(validate_registration_number)]
DLNumber = Annotated[str, AfterValidator(validate_dl_number)]
GSTIN = Annotated[str, AfterValidator(validate_gstin)]
UpiVpa = Annotated[str, AfterValidator(validate_upi_vpa)]
IndianMobile = Annotated[str, AfterValidator(validate_indian_mobile)]
Pincode = Annotated[str, AfterValidator(validate_pincode)]
ChassisNumber = Annotated[str, AfterValidator(validate_vin)]
PolicyNumber = Annotated[str, AfterValidator(validate_policy_number)]

InrAmount = Annotated[Decimal, Field(ge=Decimal("0"), max_digits=14, decimal_places=2)]
Percent = Annotated[Decimal, Field(ge=Decimal("0"), le=Decimal("100"), max_digits=5, decimal_places=2)]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _ReadModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# =============================================================================
# Reference data reads (customer / vehicle / policy / OEM rate card)
# =============================================================================


class CustomerRead(_ReadModel):
    id: UUID
    full_name: str
    mobile: str
    email: str
    city: str
    state: str
    pincode: str
    upi_vpa: str
    dl_number: str
    dl_valid_until: date


class VehicleRead(_ReadModel):
    id: UUID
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


class PolicyRead(_ReadModel):
    id: UUID
    policy_number: str
    customer_id: UUID
    vehicle_id: UUID
    insurer_name: str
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
    is_active: bool

    def covers(self, on_date: date) -> bool:
        return self.is_active and self.start_date <= on_date <= self.end_date


class OEMPartRateRead(_ReadModel):
    id: UUID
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


# =============================================================================
# FNOL intake (Customer Portal → API)
# =============================================================================


class ClaimCreateRequest(_StrictModel):
    """First Notice of Loss submitted by the policyholder."""

    policy_number: PolicyNumber
    registration_number: RegistrationNumber
    incident_type: IncidentType
    incident_at: datetime
    incident_city: str = Field(min_length=2, max_length=80)
    incident_pincode: Pincode
    incident_narrative: str = Field(min_length=20, max_length=4000)
    driver_dl_number: DLNumber
    police_fir_number: str | None = Field(default=None, max_length=40)
    airbags_deployed: bool = False
    vehicle_drivable: bool = True
    payout_upi_vpa: UpiVpa | None = None

    @field_validator("incident_at")
    @classmethod
    def _incident_not_in_future(cls, value: datetime) -> datetime:
        aware = value if value.tzinfo else value.replace(tzinfo=UTC)
        if aware > datetime.now(UTC):
            raise ValueError("incident_at cannot be in the future")
        return aware

    @model_validator(mode="after")
    def _theft_requires_fir(self) -> ClaimCreateRequest:
        if self.incident_type is IncidentType.THEFT and not self.police_fir_number:
            raise ValueError("police_fir_number is mandatory for THEFT claims")
        return self


_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_CLAIM_NUMBER = re.compile(r"^CLM-[A-Z]{2,4}-\d{4}-\d{3,6}$")


class DamagePhotoRef(_StrictModel):
    """A damage photo captured by the guided FNOL flow and stored in GCS."""

    uri: str | None = Field(
        default=None,
        description="gs://, https://, file:// or local path. None when only metadata is sent.",
    )
    mime_type: str = Field(default="image/jpeg", pattern=r"^image/[a-z0-9.+-]+$")
    sha256: str = Field(description="Lower-case hex SHA-256 of the image bytes.")
    angle: str | None = Field(default=None, max_length=60, description="e.g. 'front-left 45°'.")
    caption: str | None = Field(
        default=None, max_length=600, description="Guided-capture annotation for this photo."
    )

    @field_validator("sha256")
    @classmethod
    def _hex_digest(cls, value: str) -> str:
        digest = value.strip().lower()
        if not _SHA256_HEX.fullmatch(digest):
            raise ValueError("sha256 must be a 64-character hex digest")
        return digest


class InvoiceDocumentRef(_StrictModel):
    """GST garage estimate / invoice document (PDF or image) stored in GCS."""

    uri: str
    mime_type: str = Field(default="application/pdf", pattern=r"^(application/pdf|image/[a-z0-9.+-]+)$")


class ClaimSubmission(ClaimCreateRequest):
    """Input contract of the ADK claim-settlement workflow (FNOL + evidence).

    Sent as JSON text in the user message. Damage photos (images) and the garage
    invoice (PDF) may additionally be attached inline to the same message.
    """

    claim_number: str
    damage_photos: list[DamagePhotoRef] = Field(default_factory=list, max_length=20)
    garage_invoice: InvoiceDocumentRef | None = None
    garage_invoice_text: str | None = Field(
        default=None, max_length=20000, description="Text/OCR of the GST garage invoice."
    )

    @field_validator("claim_number")
    @classmethod
    def _claim_number_format(cls, value: str) -> str:
        canonical = value.strip().upper()
        if not _CLAIM_NUMBER.fullmatch(canonical):
            raise ValueError(f"invalid claim number {value!r}; expected e.g. CLM-IND-2026-001")
        return canonical


class PayoutInstruction(_StrictModel):
    """Instruction handed to the NPCI rail adapter (executed by the backend, not the agent)."""

    channel: PayoutChannel
    beneficiary_name: str
    upi_vpa: UpiVpa
    amount_inr: InrAmount
    remarks: str = Field(max_length=50)


class ClaimDecision(_StrictModel):
    """Final, auditable output of the claim-settlement workflow."""

    claim_number: str
    status: ClaimStatus
    decision: RoutingDecision
    reasons: list[str] = Field(min_length=1)
    siu_referral: bool = False
    net_payable_inr: InrAmount | None = None
    settlement: SettlementBreakdown | None = None
    payout: PayoutInstruction | None = None
    surveyor_brief: str | None = None
    rule_version: str
    model_version: str | None = None
    audit_payload: dict = Field(default_factory=dict)


class ClaimDocumentRead(_ReadModel):
    id: UUID
    claim_id: UUID
    document_type: DocumentType
    gcs_uri: str
    content_type: str
    sha256: str
    size_bytes: int
    uploaded_at: datetime


# =============================================================================
# ADK specialist agent output schemas (strict — used for routing & payout inputs)
# =============================================================================


class DamagedPart(_StrictModel):
    part_name: str = Field(description="Human-readable part, e.g. 'Front Bumper'.")
    part_code: str | None = Field(
        default=None, description="OEM rate-card part code if confidently matched."
    )
    material_category: MaterialCategory
    damage_type: DamageType
    repair_action: RepairAction
    severity: DamageSeverity
    confidence: Probability


class DamageAssessmentOutput(_StrictModel):
    """Output of DamageVisionAgent (Gemini multimodal over damage photos)."""

    overall_severity: DamageSeverity
    damaged_parts: list[DamagedPart] = Field(min_length=0, max_length=40)
    airbags_deployed: bool
    structural_damage_suspected: bool
    water_ingress_suspected: bool
    photos_sufficient: bool = Field(
        description="False if photos are blurry, cropped, or do not show the damage."
    )
    narrative_consistent_with_damage: bool
    overall_confidence: Probability
    summary: str = Field(max_length=1500)


class InvoiceLineItem(_StrictModel):
    description: str
    item_type: LineItemType
    part_code: str | None = None
    material_category: MaterialCategory | None = Field(
        default=None, description="Required for PART and CONSUMABLE items."
    )
    hsn_sac_code: str | None = None
    # ge (JSON "minimum") rather than gt: Gemini's response Schema rejects exclusiveMinimum.
    quantity: float = Field(ge=0.001)
    unit_price_inr: float = Field(ge=0, description="Pre-tax unit price as printed.")
    gst_rate_percent: float = Field(ge=0, le=28)

    @model_validator(mode="after")
    def _parts_need_material(self) -> InvoiceLineItem:
        if self.item_type in (LineItemType.PART, LineItemType.CONSUMABLE) and (
            self.material_category is None
        ):
            raise ValueError("material_category is required for PART/CONSUMABLE items")
        if self.item_type is LineItemType.CONSUMABLE:
            self.material_category = MaterialCategory.CONSUMABLE
        return self


class InvoiceExtractionOutput(_StrictModel):
    """Output of InvoiceDocumentAgent (Gemini over PDF/image GST garage invoice)."""

    garage_name: str
    garage_gstin: str | None = None
    garage_city: str | None = None
    invoice_number: str
    invoice_date: date
    vehicle_registration_number: str | None = None
    line_items: list[InvoiceLineItem] = Field(min_length=1, max_length=200)
    printed_subtotal_inr: float = Field(ge=0)
    printed_gst_total_inr: float = Field(ge=0)
    printed_grand_total_inr: float = Field(ge=0)
    extraction_confidence: Probability


class FraudSignal(_StrictModel):
    code: str = Field(description="Machine code, e.g. DUPLICATE_IMAGE_HASH.")
    description: str
    weight: Probability


class FraudAssessmentOutput(_StrictModel):
    """Output of FraudRiskAgent (Gemini + typed lookup tools)."""

    fraud_score: Probability
    recommendation: FraudRecommendation
    signals: list[FraudSignal] = Field(default_factory=list)
    duplicate_image_detected: bool
    weather_corroborates_incident: bool | None = None
    prior_claims_last_3_years: int = Field(ge=0)
    ncb_claim_consistent: bool
    rationale: str = Field(max_length=1500)


# =============================================================================
# Deterministic settlement (produced ONLY by indian_motor_engine.py)
# =============================================================================


class LineItemSettlement(_StrictModel):
    description: str
    item_type: LineItemType
    material_category: MaterialCategory | None
    part_code: str | None
    quantity: Decimal
    quoted_amount_inr: InrAmount
    rate_card_amount_inr: InrAmount | None
    allowed_amount_inr: InrAmount
    rate_card_capped: bool
    depreciation_percent: Percent
    depreciation_amount_inr: InrAmount
    gst_rate_percent: Percent
    gst_amount_inr: InrAmount
    payable_amount_inr: InrAmount
    excluded: bool
    explanation: str


class SettlementBreakdown(_StrictModel):
    rule_version: str
    line_items: list[LineItemSettlement]
    total_quoted_inr: InrAmount
    total_allowed_pre_tax_inr: InrAmount
    total_depreciation_inr: InrAmount
    total_excluded_inr: InrAmount
    total_gst_inr: InrAmount
    gross_assessed_inr: InrAmount
    compulsory_deductible_inr: InrAmount
    voluntary_deductible_inr: InrAmount
    net_payable_inr: InrAmount
    vehicle_age_months: int = Field(ge=0)
    idv_inr: InrAmount
    idv_capped: bool = Field(description="True if net payable was limited to the policy IDV.")
    constructive_total_loss: bool = Field(
        description="True if gross assessed loss exceeds 75% of IDV (IRDAI CTL threshold)."
    )
    notes: list[str] = Field(
        default_factory=list, description="Human-readable explanation of every claim-level deduction."
    )


class RoutingOutcome(_StrictModel):
    decision: RoutingDecision
    reasons: list[str] = Field(min_length=1)
    siu_referral: bool = False


# =============================================================================
# Claim status & surveyor HITL
# =============================================================================


class ClaimRead(_ReadModel):
    id: UUID
    claim_number: str
    policy_id: UUID
    status: ClaimStatus
    incident_type: IncidentType
    incident_at: datetime
    incident_city: str
    incident_pincode: str
    incident_narrative: str
    routing_decision: RoutingDecision | None
    fraud_score: float | None
    net_payable_inr: Decimal | None
    approved_payout_inr: Decimal | None
    payout_utr: str | None
    created_at: datetime
    updated_at: datetime


class ClaimStatusResponse(_StrictModel):
    claim_number: str
    status: ClaimStatus
    routing_decision: RoutingDecision | None = None
    routing_reasons: list[str] = Field(default_factory=list)
    settlement: SettlementBreakdown | None = None
    damage_assessment: DamageAssessmentOutput | None = None
    fraud_assessment: FraudAssessmentOutput | None = None
    payout_utr: str | None = None


class SurveyorLineAdjustment(_StrictModel):
    line_index: int = Field(ge=0)
    approved_amount_inr: InrAmount
    reason: str = Field(min_length=5, max_length=500)


class SurveyorDecisionRequest(_StrictModel):
    surveyor_id: str = Field(min_length=3, max_length=64)
    action: SurveyorAction
    remarks: str = Field(min_length=10, max_length=2000)
    adjustments: list[SurveyorLineAdjustment] = Field(default_factory=list)

    @model_validator(mode="after")
    def _adjust_requires_lines(self) -> SurveyorDecisionRequest:
        if self.action is SurveyorAction.ADJUST and not self.adjustments:
            raise ValueError("ADJUST action requires at least one line adjustment")
        if self.action is not SurveyorAction.ADJUST and self.adjustments:
            raise ValueError("adjustments are only allowed with the ADJUST action")
        return self


class AuditLogRead(_ReadModel):
    id: UUID
    claim_id: UUID
    sequence: int
    event_type: str
    actor: str
    rule_version: str
    model_version: str | None
    routing_decision: RoutingDecision | None
    routing_reason: str
    payload: dict
    record_hash: str
    previous_hash: str | None
    created_at: datetime


# ClaimDecision is declared before SettlementBreakdown; resolve the forward reference.
ClaimDecision.model_rebuild()

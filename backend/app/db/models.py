"""SQLAlchemy 2.x async ORM models (Cloud SQL for PostgreSQL; SQLite for tests).

Tables
------
customers         Policyholders (KYC-light: mobile, UPI VPA, Driving Licence)
vehicles          RC details as returned by Vahan (registration, chassis, cc/kWh)
policies          Motor OD policy + add-ons (Zero-Dep, Consumables, Engine Protect, RTI)
oem_part_rates    OEM rate card in INR per make/model/part (cap for garage quotes)
claims            Claim header + AI routing decision + deterministic payout
claim_documents   Damage photos / GST invoices / RC / DL stored in GCS (sha256 hashed)
claim_line_items  Per-line settlement math persisted from the IRDAI rule engine
audit_logs        Immutable, hash-chained IRDAI audit trail (no UPDATE / DELETE)

Money is stored as NUMERIC(14, 2). Enums are stored as VARCHAR with CHECK constraints
(``native_enum=False``) so the schema is identical on PostgreSQL and SQLite.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    event,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, Mapper, mapped_column, relationship

from backend.app.schemas.claim_schemas import (
    ClaimStatus,
    DamageSeverity,
    DocumentType,
    FuelType,
    IncidentType,
    LineItemType,
    MaterialCategory,
    RoutingDecision,
    VehicleClass,
)

MONEY = Numeric(14, 2)
PERCENT = Numeric(5, 2)
JSON_DOC = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(UTC)


def _enum(enum_cls: type, name: str) -> Enum:
    return Enum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=32,
        values_callable=lambda members: [m.value for m in members],
        validate_strings=True,
    )


class Base(DeclarativeBase):
    type_annotation_map = {
        Decimal: MONEY,
        datetime: DateTime(timezone=True),
        date: Date,
        dict[str, Any]: JSON_DOC,
        uuid.UUID: Uuid,
    }


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        default=utcnow, onupdate=utcnow, nullable=False
    )


# =============================================================================
# Reference data
# =============================================================================


class Customer(TimestampMixin, Base):
    __tablename__ = "customers"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    full_name: Mapped[str] = mapped_column(String(120))
    mobile: Mapped[str] = mapped_column(String(10), unique=True)
    email: Mapped[str] = mapped_column(String(254), unique=True)
    city: Mapped[str] = mapped_column(String(80))
    state: Mapped[str] = mapped_column(String(80))
    pincode: Mapped[str] = mapped_column(String(6))
    upi_vpa: Mapped[str] = mapped_column(String(320))
    dl_number: Mapped[str] = mapped_column(String(15), unique=True)
    dl_valid_until: Mapped[date]

    policies: Mapped[list[Policy]] = relationship(back_populates="customer")


class Vehicle(TimestampMixin, Base):
    __tablename__ = "vehicles"
    __table_args__ = (
        CheckConstraint(
            "(cubic_capacity_cc IS NOT NULL) OR (battery_capacity_kwh IS NOT NULL)",
            name="ck_vehicles_powertrain_spec",
        ),
        CheckConstraint("manufacturing_year BETWEEN 1990 AND 2100", name="ck_vehicles_mfg_year"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    registration_number: Mapped[str] = mapped_column(String(16), unique=True, index=True)
    make: Mapped[str] = mapped_column(String(60))
    model: Mapped[str] = mapped_column(String(60))
    variant: Mapped[str] = mapped_column(String(80))
    vehicle_class: Mapped[VehicleClass] = mapped_column(_enum(VehicleClass, "vehicle_class"))
    fuel_type: Mapped[FuelType] = mapped_column(_enum(FuelType, "fuel_type"))
    cubic_capacity_cc: Mapped[int | None] = mapped_column(Integer)
    battery_capacity_kwh: Mapped[Decimal | None] = mapped_column(Numeric(6, 2))
    manufacturing_year: Mapped[int] = mapped_column(Integer)
    registration_date: Mapped[date]
    chassis_number: Mapped[str] = mapped_column(String(17), unique=True)
    engine_number: Mapped[str] = mapped_column(String(32), unique=True)
    rto_code: Mapped[str] = mapped_column(String(8))
    colour: Mapped[str] = mapped_column(String(40))

    policies: Mapped[list[Policy]] = relationship(back_populates="vehicle")


class Policy(TimestampMixin, Base):
    __tablename__ = "policies"
    __table_args__ = (
        CheckConstraint("end_date > start_date", name="ck_policies_period"),
        CheckConstraint("ncb_percent IN (0, 20, 25, 35, 45, 50)", name="ck_policies_ncb_slab"),
        CheckConstraint("voluntary_deductible_inr >= 0", name="ck_policies_vol_deductible"),
        CheckConstraint("idv_inr > 0", name="ck_policies_idv"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    policy_number: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    customer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("customers.id", ondelete="RESTRICT"))
    vehicle_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("vehicles.id", ondelete="RESTRICT"))
    insurer_name: Mapped[str] = mapped_column(String(120))
    start_date: Mapped[date]
    end_date: Mapped[date]
    idv_inr: Mapped[Decimal]
    ncb_percent: Mapped[Decimal] = mapped_column(PERCENT, default=Decimal("0"))
    zero_depreciation: Mapped[bool] = mapped_column(Boolean, default=False)
    consumables_cover: Mapped[bool] = mapped_column(Boolean, default=False)
    engine_protect: Mapped[bool] = mapped_column(Boolean, default=False)
    return_to_invoice: Mapped[bool] = mapped_column(Boolean, default=False)
    voluntary_deductible_inr: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    premium_paid_inr: Mapped[Decimal]
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    customer: Mapped[Customer] = relationship(back_populates="policies")
    vehicle: Mapped[Vehicle] = relationship(back_populates="policies")
    claims: Mapped[list[Claim]] = relationship(back_populates="policy")


class OEMPartRate(TimestampMixin, Base):
    """OEM list price per part (pre-GST, INR) — caps inflated garage quotes."""

    __tablename__ = "oem_part_rates"
    __table_args__ = (
        UniqueConstraint("make", "model", "part_code", name="uq_oem_part_rates_make_model_part"),
        CheckConstraint("oem_price_inr >= 0", name="ck_oem_part_rates_price"),
        CheckConstraint("gst_rate_percent IN (5, 12, 18, 28)", name="ck_oem_part_rates_gst"),
        Index("ix_oem_part_rates_make_model", "make", "model"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    make: Mapped[str] = mapped_column(String(60))
    model: Mapped[str] = mapped_column(String(60))
    part_code: Mapped[str] = mapped_column(String(32))
    part_name: Mapped[str] = mapped_column(String(120))
    material_category: Mapped[MaterialCategory] = mapped_column(
        _enum(MaterialCategory, "material_category")
    )
    hsn_code: Mapped[str] = mapped_column(String(8))
    oem_price_inr: Mapped[Decimal]
    gst_rate_percent: Mapped[Decimal] = mapped_column(PERCENT)
    labour_charge_inr: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    paint_charge_inr: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))


# =============================================================================
# Claims
# =============================================================================


class Claim(TimestampMixin, Base):
    __tablename__ = "claims"
    __table_args__ = (
        CheckConstraint(
            "fraud_score IS NULL OR (fraud_score >= 0 AND fraud_score <= 1)",
            name="ck_claims_fraud_score",
        ),
        Index("ix_claims_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    claim_number: Mapped[str] = mapped_column(String(24), unique=True, index=True)
    policy_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("policies.id", ondelete="RESTRICT"))
    status: Mapped[ClaimStatus] = mapped_column(
        _enum(ClaimStatus, "claim_status"), default=ClaimStatus.FNOL_RECEIVED
    )
    incident_type: Mapped[IncidentType] = mapped_column(_enum(IncidentType, "incident_type"))
    incident_at: Mapped[datetime]
    incident_city: Mapped[str] = mapped_column(String(80))
    incident_pincode: Mapped[str] = mapped_column(String(6))
    incident_narrative: Mapped[str] = mapped_column(Text)
    driver_dl_number: Mapped[str] = mapped_column(String(15))
    police_fir_number: Mapped[str | None] = mapped_column(String(40))
    airbags_deployed: Mapped[bool] = mapped_column(Boolean, default=False)
    vehicle_drivable: Mapped[bool] = mapped_column(Boolean, default=True)
    payout_upi_vpa: Mapped[str | None] = mapped_column(String(320))

    # AI + rule-engine outcomes
    damage_severity: Mapped[DamageSeverity | None] = mapped_column(
        _enum(DamageSeverity, "damage_severity")
    )
    routing_decision: Mapped[RoutingDecision | None] = mapped_column(
        _enum(RoutingDecision, "routing_decision")
    )
    routing_reasons: Mapped[list[str]] = mapped_column(JSON_DOC, default=list)
    fraud_score: Mapped[float | None]
    damage_assessment: Mapped[dict[str, Any] | None]
    invoice_extraction: Mapped[dict[str, Any] | None]
    fraud_assessment: Mapped[dict[str, Any] | None]
    settlement: Mapped[dict[str, Any] | None]
    net_payable_inr: Mapped[Decimal | None]
    approved_payout_inr: Mapped[Decimal | None]
    payout_utr: Mapped[str | None] = mapped_column(String(22))
    paid_at: Mapped[datetime | None]
    assigned_surveyor_id: Mapped[str | None] = mapped_column(String(64))

    policy: Mapped[Policy] = relationship(back_populates="claims")
    documents: Mapped[list[ClaimDocument]] = relationship(
        back_populates="claim", cascade="all, delete-orphan", order_by="ClaimDocument.uploaded_at"
    )
    line_items: Mapped[list[ClaimLineItem]] = relationship(
        back_populates="claim", cascade="all, delete-orphan", order_by="ClaimLineItem.line_index"
    )
    audit_logs: Mapped[list[AuditLog]] = relationship(order_by="AuditLog.sequence", viewonly=True)


class ClaimDocument(Base):
    __tablename__ = "claim_documents"
    __table_args__ = (Index("ix_claim_documents_sha256", "sha256"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    claim_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("claims.id", ondelete="CASCADE"))
    document_type: Mapped[DocumentType] = mapped_column(_enum(DocumentType, "document_type"))
    gcs_uri: Mapped[str] = mapped_column(String(1024))
    content_type: Mapped[str] = mapped_column(String(100))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)
    uploaded_at: Mapped[datetime] = mapped_column(default=utcnow)

    claim: Mapped[Claim] = relationship(back_populates="documents")


class ClaimLineItem(Base):
    """One settled invoice line — mirrors ``LineItemSettlement`` from the rule engine."""

    __tablename__ = "claim_line_items"
    __table_args__ = (
        UniqueConstraint("claim_id", "line_index", name="uq_claim_line_items_claim_line"),
        CheckConstraint("depreciation_percent BETWEEN 0 AND 100", name="ck_line_items_dep_pct"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    claim_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("claims.id", ondelete="CASCADE"))
    line_index: Mapped[int] = mapped_column(Integer)
    description: Mapped[str] = mapped_column(String(255))
    item_type: Mapped[LineItemType] = mapped_column(_enum(LineItemType, "line_item_type"))
    material_category: Mapped[MaterialCategory | None] = mapped_column(
        _enum(MaterialCategory, "line_material_category")
    )
    part_code: Mapped[str | None] = mapped_column(String(32))
    quantity: Mapped[Decimal] = mapped_column(Numeric(8, 2))
    quoted_amount_inr: Mapped[Decimal]
    rate_card_amount_inr: Mapped[Decimal | None]
    allowed_amount_inr: Mapped[Decimal]
    rate_card_capped: Mapped[bool] = mapped_column(Boolean, default=False)
    depreciation_percent: Mapped[Decimal] = mapped_column(PERCENT)
    depreciation_amount_inr: Mapped[Decimal]
    gst_rate_percent: Mapped[Decimal] = mapped_column(PERCENT)
    gst_amount_inr: Mapped[Decimal]
    payable_amount_inr: Mapped[Decimal]
    excluded: Mapped[bool] = mapped_column(Boolean, default=False)
    explanation: Mapped[str] = mapped_column(Text)
    surveyor_approved_amount_inr: Mapped[Decimal | None]
    surveyor_reason: Mapped[str | None] = mapped_column(Text)

    claim: Mapped[Claim] = relationship(back_populates="line_items")


# =============================================================================
# Immutable IRDAI audit trail
# =============================================================================


class ImmutableAuditLogError(RuntimeError):
    """Raised when code attempts to UPDATE or DELETE an AuditLog row."""


class AuditLog(Base):
    """Append-only, SHA-256 hash-chained decision record per claim.

    ``record_hash = sha256(previous_hash | canonical_json(fields))`` makes any
    retroactive edit detectable. ORM-level UPDATE/DELETE is blocked by mapper events;
    Phase 6 adds a matching PostgreSQL trigger for defence in depth.
    """

    __tablename__ = "audit_logs"
    __table_args__ = (
        UniqueConstraint("claim_id", "sequence", name="uq_audit_logs_claim_sequence"),
        Index("ix_audit_logs_claim_id", "claim_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    claim_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("claims.id", ondelete="RESTRICT"))
    sequence: Mapped[int] = mapped_column(Integer)
    event_type: Mapped[str] = mapped_column(String(64))
    actor: Mapped[str] = mapped_column(String(64))
    rule_version: Mapped[str] = mapped_column(String(40))
    model_version: Mapped[str | None] = mapped_column(String(80))
    routing_decision: Mapped[RoutingDecision | None] = mapped_column(
        _enum(RoutingDecision, "audit_routing_decision")
    )
    routing_reason: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON_DOC, default=dict)
    previous_hash: Mapped[str | None] = mapped_column(String(64))
    record_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

    claim: Mapped[Claim] = relationship(viewonly=True)

    def canonical_content(self) -> str:
        created = ""
        if self.created_at is not None:
            # SQLite returns naive datetimes; values are always written in UTC.
            aware = self.created_at if self.created_at.tzinfo else self.created_at.replace(tzinfo=UTC)
            created = aware.astimezone(UTC).isoformat()
        content = {
            "claim_id": str(self.claim_id),
            "sequence": self.sequence,
            "event_type": self.event_type,
            "actor": self.actor,
            "rule_version": self.rule_version,
            "model_version": self.model_version,
            "routing_decision": self.routing_decision.value if self.routing_decision else None,
            "routing_reason": self.routing_reason,
            "payload": self.payload or {},
            "created_at": created,
        }
        return json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)

    def compute_hash(self) -> str:
        chained = f"{self.previous_hash or 'GENESIS'}|{self.canonical_content()}"
        return hashlib.sha256(chained.encode("utf-8")).hexdigest()

    def verify(self) -> bool:
        return self.record_hash == self.compute_hash()


@event.listens_for(AuditLog, "before_insert")
def _seal_audit_log(_mapper: Mapper[AuditLog], _connection: Any, target: AuditLog) -> None:
    if target.created_at is None:
        target.created_at = utcnow()
    if target.payload is None:
        target.payload = {}
    target.record_hash = target.compute_hash()


@event.listens_for(AuditLog, "before_update")
def _block_audit_update(_mapper: Mapper[AuditLog], _connection: Any, target: AuditLog) -> None:
    raise ImmutableAuditLogError(f"AuditLog {target.id} is immutable and cannot be updated")


@event.listens_for(AuditLog, "before_delete")
def _block_audit_delete(_mapper: Mapper[AuditLog], _connection: Any, target: AuditLog) -> None:
    raise ImmutableAuditLogError(f"AuditLog {target.id} is immutable and cannot be deleted")

"""Typed tools and deterministic data adapters for the claim-settlement workflow.

Three groups live here:

1. **Reference data** (`ClaimReference`, `ReferenceDataRepository`): policy, vehicle,
   insured and OEM rate card for a claim. The default `SeedReferenceRepository`
   serves the Phase 1 seed fleet; the FastAPI backend can plug in a Cloud SQL
   implementation of the same Protocol.
2. **Fraud intelligence tools** for `FraudRiskAgent` (`check_image_hash_history`,
   `check_weather_flood_zone`, `check_iib_claim_history`). They are plain typed
   Python functions (ADK wraps them as `FunctionTool`s) over a pluggable
   `FraudDataProvider`; the default in-memory provider holds realistic Indian mock
   data (IIB claim history, IMD rainfall alerts, a recycled-photo hash archive).
   Every comparison a tool returns (NCB consistency, rainfall threshold, hash match)
   is computed here in Python — the LLM only reads the results.
3. **Evidence helpers**: parse the FNOL user message (JSON + inline attachments) and
   resolve GCS / local media into Gemini `Part`s for multimodal reasoning.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

from google.genai import types
from pydantic import BaseModel, ConfigDict

from backend.app.config import Settings, get_settings
from backend.app.db.seed import OEM_RATE_CARD, SEED_PROFILES
from backend.app.rules.indian_motor_engine import (
    PolicyCoverage,
    RateCardEntry,
    VehicleProfile,
)
from backend.app.schemas.claim_schemas import (
    ClaimSubmission,
    FuelType,
    VehicleClass,
    normalise_registration_number,
)

MAX_INLINE_MEDIA_BYTES = 20 * 1024 * 1024
IMD_HEAVY_RAIN_MM = Decimal("64.5")  # IMD "heavy rainfall" threshold (24 h)


# =============================================================================
# Reference data
# =============================================================================


class ClaimReference(BaseModel):
    """Everything the workflow needs to know about the insured, vehicle and policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_number: str
    insurer_name: str
    insured_name: str
    insured_upi_vpa: str
    insured_dl_number: str
    insured_dl_valid_until: date
    registration_number: str
    make: str
    model: str
    variant: str
    vehicle_class: VehicleClass
    fuel_type: FuelType
    cubic_capacity_cc: int | None
    manufacturing_year: int
    registration_date: date
    policy_start_date: date
    policy_end_date: date
    policy_active: bool
    idv_inr: Decimal
    ncb_percent: Decimal
    zero_depreciation: bool
    consumables_cover: bool
    engine_protect: bool
    return_to_invoice: bool
    voluntary_deductible_inr: Decimal
    rate_card: list[RateCardEntry]

    def policy_coverage(self) -> PolicyCoverage:
        return PolicyCoverage(
            policy_number=self.policy_number,
            start_date=self.policy_start_date,
            end_date=self.policy_end_date,
            idv_inr=self.idv_inr,
            zero_depreciation=self.zero_depreciation,
            consumables_cover=self.consumables_cover,
            voluntary_deductible_inr=self.voluntary_deductible_inr,
            is_active=self.policy_active,
        )

    def vehicle_profile(self) -> VehicleProfile:
        return VehicleProfile(
            vehicle_class=self.vehicle_class,
            registration_date=self.registration_date,
            cubic_capacity_cc=self.cubic_capacity_cc,
            is_electric=self.fuel_type is FuelType.ELECTRIC,
        )

    def rate_card_catalogue(self) -> str:
        """Plain-text OEM catalogue the specialists use to map parts to codes."""
        rows = [
            f"- {e.part_code} | {e.part_name} | {e.material_category.value}"
            for e in self.rate_card
        ]
        return f"OEM rate card catalogue for {self.make} {self.model}:\n" + "\n".join(rows)


class ReferenceDataRepository(Protocol):
    def get_claim_reference(self, policy_number: str) -> ClaimReference | None: ...


class SeedReferenceRepository:
    """Serves the Phase 1 seed fleet (mirrors what `backend.app.db.seed` loads into SQL)."""

    def __init__(self) -> None:
        self._by_policy: dict[str, ClaimReference] = {}
        for profile in SEED_PROFILES:
            c, v, p = profile.customer, profile.vehicle, profile.policy
            card = [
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
                if (r.make, r.model) == (v.make, v.model)
            ]
            self._by_policy[p.policy_number] = ClaimReference(
                policy_number=p.policy_number,
                insurer_name=p.insurer_name,
                insured_name=c.full_name,
                insured_upi_vpa=c.upi_vpa,
                insured_dl_number=c.dl_number,
                insured_dl_valid_until=c.dl_valid_until,
                registration_number=v.registration_number,
                make=v.make,
                model=v.model,
                variant=v.variant,
                vehicle_class=v.vehicle_class,
                fuel_type=v.fuel_type,
                cubic_capacity_cc=v.cubic_capacity_cc,
                manufacturing_year=v.manufacturing_year,
                registration_date=v.registration_date,
                policy_start_date=p.start_date,
                policy_end_date=p.end_date,
                policy_active=p.is_active,
                idv_inr=p.idv_inr,
                ncb_percent=p.ncb_percent,
                zero_depreciation=p.zero_depreciation,
                consumables_cover=p.consumables_cover,
                engine_protect=p.engine_protect,
                return_to_invoice=p.return_to_invoice,
                voluntary_deductible_inr=p.voluntary_deductible_inr,
                rate_card=card,
            )

    def get_claim_reference(self, policy_number: str) -> ClaimReference | None:
        return self._by_policy.get(policy_number.strip().upper())


# =============================================================================
# Fraud intelligence data (IIB, IMD weather, image-hash archive)
# =============================================================================


def _label_sha256(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


# A photo first submitted on an earlier claim for a different vehicle; reused in a
# new claim it is the classic "recycled photo" fraud pattern.
RECYCLED_PHOTO_SHA256 = _label_sha256("IIB-ARCHIVE/CLM-IND-2025-0917/rear_bumper_01.jpg")


@dataclass(frozen=True, slots=True)
class ImageHashRecord:
    sha256: str
    claim_number: str
    registration_number: str
    first_seen: date


@dataclass(frozen=True, slots=True)
class WeatherEvent:
    pincode_prefixes: tuple[str, ...]
    start: date
    end: date
    rainfall_mm_24h: Decimal
    imd_alert: str
    description: str


@dataclass(frozen=True, slots=True)
class IIBPriorClaim:
    claim_reference: str
    loss_date: date
    insurer: str
    nature_of_loss: str
    paid_amount_inr: Decimal


@dataclass(frozen=True, slots=True)
class IIBRecord:
    registration_number: str
    prior_claims: tuple[IIBPriorClaim, ...]
    eligible_ncb_percent: Decimal | None


class FraudDataProvider(Protocol):
    def find_image_hashes(self, hashes: Sequence[str]) -> list[ImageHashRecord]: ...

    def register_image_hashes(
        self, claim_number: str, registration_number: str, hashes: Sequence[str], seen_on: date
    ) -> None: ...

    def weather_on(self, pincode: str, on_date: date) -> WeatherEvent | None: ...

    def is_flood_prone(self, pincode: str) -> bool: ...

    def iib_record(self, registration_number: str) -> IIBRecord | None: ...


@dataclass
class InMemoryFraudDataProvider:
    """Mock IIB / IMD / image-archive data for local development, tests and evals."""

    image_archive: dict[str, ImageHashRecord] = field(
        default_factory=lambda: {
            RECYCLED_PHOTO_SHA256: ImageHashRecord(
                sha256=RECYCLED_PHOTO_SHA256,
                claim_number="CLM-IND-2025-0917",
                registration_number="MH-04-KL-2290",
                first_seen=date(2025, 9, 17),
            )
        }
    )
    weather_events: tuple[WeatherEvent, ...] = (
        WeatherEvent(("400",), date(2026, 7, 14), date(2026, 7, 17), Decimal("312.4"), "RED",
                     "IMD red alert: extremely heavy rainfall over Mumbai & suburbs"),
        WeatherEvent(("600",), date(2026, 11, 28), date(2026, 12, 2), Decimal("245.0"), "ORANGE",
                     "North-east monsoon depression: very heavy rainfall over Chennai"),
        WeatherEvent(("560",), date(2026, 10, 18), date(2026, 10, 19), Decimal("110.2"), "YELLOW",
                     "Heavy thunderstorm rainfall over Bengaluru urban"),
        WeatherEvent(("110",), date(2026, 7, 28), date(2026, 7, 28), Decimal("91.0"), "YELLOW",
                     "Heavy monsoon spell over Delhi NCR"),
    )
    flood_prone_pincodes: frozenset[str] = frozenset(
        {"400012", "400022", "400053", "400054", "400070", "600042", "600091", "560103", "110003"}
    )
    iib_records: dict[str, IIBRecord] = field(
        default_factory=lambda: {
            "DL-3C-CA-5678": IIBRecord(
                registration_number="DL-3C-CA-5678",
                prior_claims=(
                    IIBPriorClaim("IIB/OD/2025/DL/448812", date(2025, 11, 2), "Sahyadri General Insurance",
                                  "Rear-end collision, bumper + boot lid", Decimal("42300.00")),
                    IIBPriorClaim("IIB/OD/2024/DL/301977", date(2024, 6, 15), "Sahyadri General Insurance",
                                  "Side swipe, RH doors", Decimal("27650.00")),
                ),
                eligible_ncb_percent=Decimal("0"),
            ),
            "MH-01-DE-9012": IIBRecord(
                registration_number="MH-01-DE-9012",
                prior_claims=(
                    IIBPriorClaim("IIB/OD/2024/MH/775120", date(2024, 12, 10), "Bharat Digital General Insurance",
                                  "Windshield replacement (stone chip)", Decimal("9800.00")),
                ),
                eligible_ncb_percent=Decimal("20"),
            ),
        }
    )

    def find_image_hashes(self, hashes: Sequence[str]) -> list[ImageHashRecord]:
        return [self.image_archive[h] for h in dict.fromkeys(hashes) if h in self.image_archive]

    def register_image_hashes(
        self, claim_number: str, registration_number: str, hashes: Sequence[str], seen_on: date
    ) -> None:
        for digest in hashes:
            self.image_archive.setdefault(
                digest, ImageHashRecord(digest, claim_number, registration_number, seen_on)
            )

    def weather_on(self, pincode: str, on_date: date) -> WeatherEvent | None:
        for event in self.weather_events:
            if pincode.startswith(event.pincode_prefixes) and event.start <= on_date <= event.end:
                return event
        return None

    def is_flood_prone(self, pincode: str) -> bool:
        return pincode in self.flood_prone_pincodes

    def iib_record(self, registration_number: str) -> IIBRecord | None:
        return self.iib_records.get(normalise_registration_number(registration_number))


# -----------------------------------------------------------------------------
# Deterministic checks shared by the tools and the routing guardrails
# -----------------------------------------------------------------------------


def duplicate_image_matches(
    provider: FraudDataProvider, hashes: Sequence[str], current_claim_number: str
) -> list[ImageHashRecord]:
    """Archive matches belonging to a *different* claim (re-submissions are not fraud)."""
    current = current_claim_number.strip().upper()
    return [r for r in provider.find_image_hashes(hashes) if r.claim_number != current]


def prior_claims_within(record: IIBRecord | None, years: int, on_date: date) -> list[IIBPriorClaim]:
    if record is None:
        return []
    cutoff = date(on_date.year - years, on_date.month, min(on_date.day, 28))
    return [c for c in record.prior_claims if cutoff <= c.loss_date <= on_date]


def ncb_is_consistent(record: IIBRecord | None, claimed_ncb_percent: Decimal) -> bool:
    if record is None or record.eligible_ncb_percent is None:
        return True
    return claimed_ncb_percent <= record.eligible_ncb_percent


def _parse_iso_date(value: str) -> date:
    return date.fromisoformat(value.strip()[:10])


def build_fraud_tools(provider: FraudDataProvider) -> list[Callable[..., dict[str, Any]]]:
    """Return the three typed FraudRiskAgent tools bound to ``provider``."""

    def check_image_hash_history(
        image_sha256_hashes: list[str], current_claim_number: str
    ) -> dict[str, Any]:
        """Checks damage-photo SHA-256 hashes against the insurer/IIB photo archive.

        Args:
          image_sha256_hashes: SHA-256 hex digests of every damage photo in this claim.
          current_claim_number: The claim being assessed, e.g. CLM-IND-2026-004.

        Returns:
          duplicate_found plus every archived match (prior claim number, vehicle, first-seen date).
        """
        matches = duplicate_image_matches(provider, image_sha256_hashes, current_claim_number)
        return {
            "checked_hashes": len(image_sha256_hashes),
            "duplicate_found": bool(matches),
            "matches": [
                {
                    "sha256": m.sha256,
                    "prior_claim_number": m.claim_number,
                    "prior_registration_number": m.registration_number,
                    "first_seen": m.first_seen.isoformat(),
                }
                for m in matches
            ],
        }

    def check_weather_flood_zone(pincode: str, incident_date: str) -> dict[str, Any]:
        """Looks up IMD rainfall alerts and flood-prone status for an Indian PIN code.

        Args:
          pincode: 6-digit Indian PIN code of the incident location.
          incident_date: Incident date in ISO format (YYYY-MM-DD).

        Returns:
          24h rainfall (mm), IMD alert level, flood-prone locality flag and whether the
          weather corroborates a flood / waterlogging claim (rainfall >= 64.5 mm).
        """
        on_date = _parse_iso_date(incident_date)
        event = provider.weather_on(pincode, on_date)
        rainfall = event.rainfall_mm_24h if event else Decimal("0")
        return {
            "pincode": pincode,
            "incident_date": on_date.isoformat(),
            "rainfall_mm_24h": float(rainfall),
            "imd_alert": event.imd_alert if event else "NONE",
            "event_description": event.description if event else "No significant weather event recorded",
            "flood_prone_locality": provider.is_flood_prone(pincode),
            "heavy_rainfall_corroborated": rainfall >= IMD_HEAVY_RAIN_MM,
        }

    def check_iib_claim_history(
        registration_number: str, claimed_ncb_percent: int, incident_date: str
    ) -> dict[str, Any]:
        """Queries Insurance Information Bureau (IIB) claim history for a vehicle.

        Args:
          registration_number: Vehicle registration, e.g. DL-3C-CA-5678.
          claimed_ncb_percent: No Claim Bonus % declared on the current policy.
          incident_date: Incident date in ISO format (YYYY-MM-DD).

        Returns:
          Prior own-damage claims in the last 3 years, NCB the vehicle is eligible for,
          and whether the declared NCB is consistent with the claim history.
        """
        on_date = _parse_iso_date(incident_date)
        record = provider.iib_record(registration_number)
        recent = prior_claims_within(record, 3, on_date)
        eligible = record.eligible_ncb_percent if record else None
        return {
            "registration_number": normalise_registration_number(registration_number),
            "prior_claims_last_3_years": len(recent),
            "prior_claims": [
                {
                    "claim_reference": c.claim_reference,
                    "loss_date": c.loss_date.isoformat(),
                    "insurer": c.insurer,
                    "nature_of_loss": c.nature_of_loss,
                    "paid_amount_inr": str(c.paid_amount_inr),
                }
                for c in recent
            ],
            "claimed_ncb_percent": claimed_ncb_percent,
            "eligible_ncb_percent": int(eligible) if eligible is not None else claimed_ncb_percent,
            "ncb_consistent": ncb_is_consistent(record, Decimal(claimed_ncb_percent)),
        }

    return [check_image_hash_history, check_weather_flood_zone, check_iib_claim_history]


FRAUD_TOOL_NAMES: tuple[str, ...] = (
    "check_image_hash_history",
    "check_weather_flood_zone",
    "check_iib_claim_history",
)


# =============================================================================
# Evidence: FNOL message parsing & media resolution
# =============================================================================


class ClaimMessageError(ValueError):
    """The user message could not be parsed into a ClaimSubmission."""


@dataclass(frozen=True, slots=True)
class AttachedPhoto:
    part: types.Part
    sha256: str


@dataclass(frozen=True, slots=True)
class ParsedClaimMessage:
    submission: ClaimSubmission
    attached_photos: tuple[AttachedPhoto, ...]
    attached_invoices: tuple[types.Part, ...]

    @property
    def all_photo_hashes(self) -> list[str]:
        hashes = [p.sha256 for p in self.submission.damage_photos]
        hashes += [p.sha256 for p in self.attached_photos]
        return list(dict.fromkeys(hashes))


_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_json_object(text: str) -> dict[str, Any]:
    fenced = _JSON_FENCE.search(text)
    candidate = fenced.group(1) if fenced else text
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        raise ClaimMessageError("message must contain the claim as a JSON object")
    try:
        loaded = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ClaimMessageError(f"claim JSON is malformed: {exc.msg} (line {exc.lineno})") from exc
    if not isinstance(loaded, dict):
        raise ClaimMessageError("claim JSON must be an object")
    return loaded


def parse_claim_message(content: types.Content | None) -> ParsedClaimMessage:
    """Split an FNOL user message into the typed submission and inline attachments."""
    if content is None or not content.parts:
        raise ClaimMessageError("empty claim message")
    texts: list[str] = []
    photos: list[AttachedPhoto] = []
    invoices: list[types.Part] = []
    for part in content.parts:
        if part.text:
            texts.append(part.text)
        blob = part.inline_data
        if blob is not None and blob.data:
            mime = (blob.mime_type or "").lower()
            if mime.startswith("image/"):
                photos.append(AttachedPhoto(part=part, sha256=sha256_hex(blob.data)))
            elif mime == "application/pdf":
                invoices.append(part)
        file_data = part.file_data
        if file_data is not None and file_data.file_uri:
            mime = (file_data.mime_type or "").lower()
            if mime == "application/pdf":
                invoices.append(part)
    if not texts:
        raise ClaimMessageError("claim message has no JSON text part")
    raw = _extract_json_object("\n".join(texts))
    try:
        submission = ClaimSubmission.model_validate(raw)
    except ValueError as exc:
        raise ClaimMessageError(f"invalid claim submission: {exc}") from exc
    return ParsedClaimMessage(submission, tuple(photos), tuple(invoices))


def resolve_media_part(
    uri: str | None, mime_type: str, *, settings: Settings | None = None
) -> types.Part | None:
    """Resolve a stored document into a Gemini Part.

    * ``file://`` / local paths → inline bytes.
    * ``gs://bucket/object`` → in LOCAL_MOCK_MODE the mock GCS directory
      (``LOCAL_STORAGE_DIR/bucket/object``) is read inline; otherwise the GCS URI is
      passed to Gemini on Vertex AI as ``file_data`` (no download needed).
    * ``https://`` → ``file_data`` URI.
    * Anything else (e.g. an app-local reference) → None; captions are used instead.
    """
    if not uri:
        return None
    cfg = settings or get_settings()
    if uri.startswith("gs://"):
        if cfg.local_mock_mode:
            local = cfg.local_storage_dir / uri.removeprefix("gs://")
            return _inline_file(local, mime_type)
        return types.Part.from_uri(file_uri=uri, mime_type=mime_type)
    if uri.startswith(("https://", "http://")):
        return types.Part.from_uri(file_uri=uri, mime_type=mime_type)
    if uri.startswith("file://"):
        return _inline_file(Path(uri.removeprefix("file://")), mime_type)
    if "://" in uri:
        return None
    return _inline_file(Path(uri), mime_type)


def _inline_file(path: Path, mime_type: str) -> types.Part | None:
    if not path.is_file() or path.stat().st_size > MAX_INLINE_MEDIA_BYTES:
        return None
    return types.Part.from_bytes(data=path.read_bytes(), mime_type=mime_type)


def unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))

"""Typed application settings for the AI Auto Claim Settlement Platform (India).

All configuration is read from environment variables (or a local `.env` file) via
pydantic-settings. Defaults are chosen so the full stack runs locally in
`LOCAL_MOCK_MODE` without any GCP billing account or paid Indian API credentials,
while data-residency defaults honour the DPDP Act (Mumbai, `asia-south1`).
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# GCP regions physically located in India (Mumbai, Delhi). Personal data of Indian
# policyholders must stay in-country under the DPDP Act 2023 data-residency posture.
INDIA_GCP_REGIONS: frozenset[str] = frozenset({"asia-south1", "asia-south2"})


class AppEnvironment(StrEnum):
    LOCAL = "local"
    TEST = "test"
    STAGING = "staging"
    PRODUCTION = "production"


class Settings(BaseSettings):
    """Runtime configuration. Field names map 1:1 to upper-case env vars."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------ app
    app_name: str = "auto-claim-ai-india"
    app_env: AppEnvironment = AppEnvironment.LOCAL
    log_level: str = "INFO"
    api_cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    # When true, GCS / Pub/Sub / Indian rails (Vahan, IIB, NPCI) use local adapters.
    local_mock_mode: bool = True
    local_storage_dir: Path = PROJECT_ROOT / ".local_storage"

    # ------------------------------------------------------------------ GCP
    gcp_project_id: str = "auto-claim-ai-india-dev"
    gcp_region: str = "asia-south1"
    gcs_bucket_claims: str = "auto-claim-ai-india-claim-docs"
    pubsub_topic_claim_events: str = "claim-events"
    pubsub_subscription_claim_worker: str = "claim-events-worker"
    bigquery_dataset: str = "irdai_claims_analytics"

    # ------------------------------------------------------------------ Gemini / ADK
    google_genai_use_vertexai: bool = True
    google_api_key: str | None = None
    gemini_flash_model: str = "gemini-2.5-flash"
    gemini_pro_model: str = "gemini-2.5-pro"

    # ------------------------------------------------------------------ Database
    database_url: str = "postgresql+asyncpg://claims:claims@localhost:5432/auto_claims"
    database_echo: bool = False

    # ------------------------------------------------------------------ IRDAI rules
    rule_version: str = "IN-MOTOR-TARIFF-2026.1"
    rate_card_tolerance_percent: Decimal = Decimal("10")
    gst_rate_parts_percent: Decimal = Decimal("28")
    gst_rate_labour_percent: Decimal = Decimal("18")
    gst_rate_consumables_percent: Decimal = Decimal("18")
    constructive_total_loss_idv_percent: Decimal = Decimal("75")

    # ------------------------------------------------------------------ STP routing
    stp_max_payout_inr: Decimal = Decimal("50000")
    fraud_escalation_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    min_damage_confidence_for_stp: float = Field(default=0.80, ge=0.0, le=1.0)

    @field_validator("gcp_region")
    @classmethod
    def _enforce_india_data_residency(cls, value: str) -> str:
        if value not in INDIA_GCP_REGIONS:
            raise ValueError(
                f"gcp_region '{value}' violates DPDP data residency; "
                f"allowed regions: {sorted(INDIA_GCP_REGIONS)}"
            )
        return value

    @field_validator("database_url")
    @classmethod
    def _require_async_driver(cls, value: str) -> str:
        allowed_prefixes = ("postgresql+asyncpg://", "sqlite+aiosqlite://")
        if not value.startswith(allowed_prefixes):
            raise ValueError(
                "database_url must use an async driver: 'postgresql+asyncpg://' "
                "(Cloud SQL / local Postgres) or 'sqlite+aiosqlite://' (tests)"
            )
        return value

    @model_validator(mode="after")
    def _production_requires_real_gcp(self) -> Settings:
        if self.app_env is AppEnvironment.PRODUCTION and self.local_mock_mode:
            raise ValueError("LOCAL_MOCK_MODE must be false when APP_ENV=production")
        return self

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite+aiosqlite://")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached Settings instance."""
    return Settings()

---
paths:
  - "backend/**/*.py"
  - "infra/**/*"
  - "docker-compose.yml"
---

# GCP-Only & Local Mock Adapter Rules

1. **Strict GCP Service Mapping:**
   - **LLM / Vision Inference:** Vertex AI / Google GenAI SDK (`google-genai`) using `gemini-2.5-flash` and `gemini-2.5-pro`.
   - **Object Storage:** Google Cloud Storage (`google-cloud-storage`) with a local filesystem fallback (`LOCAL_MOCK_MODE=true`) so uploads work locally without a billing account.
   - **Event Bus:** Google Cloud Pub/Sub (`google-cloud-pubsub`) with an in-memory async event queue fallback when `LOCAL_MOCK_MODE=true`.
   - **Transactional DB:** Cloud SQL for PostgreSQL (`asyncpg` + SQLAlchemy 2.0 async) — runs against local Postgres in `docker-compose.yml`.
   - **Analytics Warehouse:** BigQuery schema (`infra/bigquery_schema.sql`) for IRDAI claim turnaround and fraud metrics.
   - **Compute & Hosting:** Cloud Run (`Dockerfile`) + Vertex AI Agent Engine (`adk deploy`).

2. **Zero External Paid Dependencies for POC:**
   - Implement clean interface classes in `backend/app/services/india_rails.py` for:
     - `VahanRCClient` (returns realistic Indian vehicle registration data: `MH-12-AB-1234`, chassis/engine numbers, fuel type, registration date, cubic capacity).
     - `ParivahanDLClient` (validates Driving Licence number & expiry).
     - `IIBHistoryClient` (returns prior claim count & No Claim Bonus verification).
     - `NPCIInstantPayoutClient` (simulates instant UPI/IMPS transfer with UTR reference number).
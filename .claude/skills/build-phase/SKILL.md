---
name: build-phase
description: Build the AI Auto Insurance Claim Settlement Platform step-by-step with full tests and zero stubs. Usage: /build-phase <1|2|3|4|5|6>
---

Execute the requested build phase for `auto-claim-ai-india` completely before moving on:

- **Phase 1 (Foundation & Indian Seed Data):** Create `pyproject.toml` (using `uv`), `.env.example`, `backend/app/config.py`, `backend/app/db/models.py`, `backend/app/schemas/claim_schemas.py`, and `backend/app/db/seed.py` (with 5 Indian vehicles/policies: Maruti Baleno, Hyundai Creta, Tata Nexon EV, Honda City, and Royal Enfield Classic 350, plus an OEM part rate card in INR).
- **Phase 2 (Deterministic IRDAI Motor Engine):** Implement `backend/app/rules/indian_motor_engine.py` and `backend/tests/test_motor_engine.py`. Run `uv run pytest backend/tests/test_motor_engine.py` and verify 100% pass.
- **Phase 3 (Google ADK 2.0 Multi-Agent Graph Workflow):** Build `agents/claim_settlement/` (`tools.py`, `specialists.py`, `workflow.py`, `agent.py`, `eval_set.json`) and `backend/tests/test_workflow.py`. Verify `adk web` compatibility and run `uv run pytest`.
- **Phase 4 (FastAPI Backend & GCP/India Mock Services):** Build `backend/app/services/gcs_service.py`, `pubsub_service.py`, `india_rails.py`, `backend/app/api/claims.py`, `surveyor.py`, and `backend/app/main.py` with SSE/polling status updates.
- **Phase 5 (Next.js 15 Customer & Surveyor UI):** Build `frontend/` with Customer FNOL intake (guided damage upload + instant AI payout breakdown) and Surveyor HITL Copilot dashboard (side-by-side damage vs. GST invoice table + approve/adjust action).
- **Phase 6 (Docker Compose & GCP Deployment):** Create `docker-compose.yml`, `Dockerfile`s, `infra/bigquery_schema.sql`, and `infra/deploy_gcp.sh` targeting `asia-south1`.

After completing the phase, print a clear summary of files created, test results, and the exact command to run/inspect the AI layer.
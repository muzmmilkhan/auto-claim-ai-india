# CLAUDE.md — AI Auto Insurance Claim Settlement Platform (India)

## Project Mission & Learning Focus
Build an end-to-end, production-grade **ACKO-style AI Auto Insurance Claim Settlement Platform for India**.
- **Primary Goal:** Deep hands-on mastery of **Google ADK 2.0** (Graph Workflows, multi-agent coordination, typed tools, multimodal Gemini reasoning, and ADK evaluations) on **Google Cloud Platform (GCP)**.
- **Non-AI Layers (Frontend, DB, External Indian APIs):** Keep clean, modular, and production-structured, using realistic **local Indian mock data/adapters** so the entire system runs end-to-end without paid Vahan, IIB, or NPCI credentials.

## Non-Negotiable Architecture Invariants
1. **Google ADK 2.0 Only:** Use `google-adk>=2.0.0` (Python 3.12+). NEVER use LangChain, CrewAI, AutoGen, LlamaIndex, or deprecated ADK 1.x patterns (such as manually appending to `session.events`).
2. **GCP-Only Cloud Stack:** Use ONLY Google Cloud primitives (Vertex AI / Gemini API, Google Cloud Storage, Cloud Pub/Sub, Cloud SQL PostgreSQL, BigQuery, Cloud Run / Vertex AI Agent Engine). Never introduce AWS (S3, SQS, Bedrock) or Azure services.
3. **Deterministic Indian Math (Zero LLM Arithmetic):** LLMs/Agents NEVER calculate rupee payouts, depreciation percentages, GST splits, or deductibles. All financial calculations MUST run inside deterministic Python functions (`backend/app/rules/indian_motor_engine.py`).
4. **Strict Separation of Layers:**
   - `agents/claim_settlement/` -> Pure Google ADK 2.0 agents, graph workflows, tools, and eval datasets (can be inspected directly via `adk web` and tested via `adk eval`).
   - `backend/` -> FastAPI REST/SSE API, SQLAlchemy async models, deterministic IRDAI motor rules, and GCP/India mock adapters.
   - `frontend/` -> Next.js 15 (TypeScript + Tailwind) with Customer FNOL Portal and Surveyor HITL Copilot UI.

## Verification & Definition of Done
- Before finishing any task, run `uv run pytest` and ensure all unit and ADK workflow tests pass.
- Every AI agent output used for routing or payout MUST validate against a strict Pydantic v2 `output_schema`.
- Never write `# TODO`, `pass`, or stubbed functions. Every file created must be complete and runnable.
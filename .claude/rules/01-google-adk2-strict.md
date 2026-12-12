---
paths:
  - "agents/**/*.py"
  - "backend/tests/**/*.py"
---

# Google ADK 2.0 Strict Implementation Rules

Follow Google ADK 2.0 (Python GA) conventions strictly so you never hallucinate ADK 1.x or third-party APIs:

1. **Package & Entrypoint:**
   - Install `google-adk>=2.0.0` via `uv`.
   - Every ADK agent package under `agents/claim_settlement/` MUST export `root_agent` in `agents/claim_settlement/agent.py` so `adk web agents/` and `adk eval` work out of the box.

2. **ADK 2.0 Graph Workflow vs. Collaborative Agents:**
   - Because insurance claims require deterministic branching and auditability, model the top-level claim pipeline as an ADK 2.0 Graph Workflow (`WorkflowGraph` / `Node` from `google.adk.workflows` or `BaseNode` subclasses) combined with typed `Agent` specialist nodes.
   - Use conditional edges (`condition_fn`) in Python to route between `STP_APPROVE` (Green Lane), `HITL_ESCALATE` (Surveyor Queue), and `REJECTED`—never let an LLM decide final payout approval via free-form text.
   - Never manually mutate `session.events.append(...)`; always yield or return proper ADK `Event` / `EventActions` objects or structured `output_schema` results.

3. **Specialist Agent Design (Learning-Friendly & Modular):**
   - `DamageVisionAgent`: Uses `gemini-2.5-flash` with multimodal image inputs + `output_schema=DamageAssessmentOutput`.
   - `InvoiceDocumentAgent`: Uses `gemini-2.5-flash` with PDF/image garage invoice inputs + `output_schema=InvoiceExtractionOutput`.
   - `FraudRiskAgent`: Uses `gemini-2.5-flash` + typed Python tools (`check_image_hash_history`, `check_weather_flood_zone`, `check_iib_claim_history`) + `output_schema=FraudAssessmentOutput`.

4. **Observability & Evals:**
   - Include an `eval_set.json` inside `agents/claim_settlement/` compatible with `adk eval` covering at least: (a) minor bumper scratch STP pass, (b) inflated garage invoice cap, and (c) recycled-photo fraud escalation.
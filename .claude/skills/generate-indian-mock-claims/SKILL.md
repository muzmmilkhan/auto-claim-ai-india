---
name: generate-indian-mock-claims
description: Generate realistic Indian motor insurance claim test fixtures (RC, DL, GST garage invoice JSON, damage descriptions, and expected STP vs HITL outcomes).
---

Create or update `backend/tests/fixtures/indian_claims_fixtures.py` and `agents/claim_settlement/eval_set.json` with 4 complete Indian claim scenarios:

1. **Scenario A — Green Lane STP Instant Payout (`CLM-IND-2026-001`):**
   - Vehicle: 2024 Maruti Suzuki Baleno (1197cc, `MH-12-XY-4821`), Zero-Dep = `True`, Consumables = `True`.
   - Damage: Minor front bumper scuff + cracked left fog lamp (`MINOR`, no airbag deployment).
   - Garage Estimate: ₹11,800 (matches OEM rate card within 5%).
   - Expected Outcome: `STP_APPROVE`, instant UPI payout of ₹10,800 (after ₹1,000 compulsory deductible).

2. **Scenario B — Non-Zero-Dep Depreciation + Inflated Garage Quote (`CLM-IND-2026-002`):**
   - Vehicle: 2021 Hyundai Creta (1497cc, `KA-05-MN-7732`, 4.5 years old), Zero-Dep = `False`, Consumables = `False`.
   - Damage: Dented metal front right door (35% metal depreciation) + cracked plastic bumper (50% plastic depreciation) + windshield glass (30% glass depreciation) + engine oil/nuts (`CONSUMABLE`, excluded).
   - Garage Estimate: ₹24,500 (includes ₹4,000 inflated bumper quote capped by rate card).
   - Expected Outcome: Exact deterministic depreciation deductions calculated and logged in `AuditLog`.

3. **Scenario C — High-Severity Structural / Monsoon Hydrostatic Lock (`CLM-IND-2026-003`):**
   - Vehicle: 2023 Tata Nexon (`MH-01-DE-9012`), `Engine Protect = False`.
   - Damage: Severe front collision with airbag deployment OR monsoon waterlogging engine seizure (`SEVERE`).
   - Expected Outcome: `HITL_ESCALATE` to Surveyor Queue with detailed AI adjuster summary.

4. **Scenario D — Fraud Flagged / Recycled Photo (`CLM-IND-2026-004`):**
   - Duplicate image hash or incident narrative contradicting damage pattern (`fraud_score >= 0.75`).
   - Expected Outcome: `HITL_ESCALATE` with SIU fraud flags highlighted.
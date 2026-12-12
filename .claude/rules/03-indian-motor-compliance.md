---
paths:
  - "backend/app/rules/**/*.py"
  - "backend/app/db/**/*.py"
---

# Indian Motor Insurance & IRDAI Compliance Rules

All domain logic in `backend/app/rules/indian_motor_engine.py` MUST follow Indian Motor Tariff & IRDAI rules:

1. **Part Material Depreciation (Applied ONLY when `zero_depreciation == False`):**
   - `RUBBER_PLASTIC_NYLON` (bumpers, mouldings, tyres/tubes/batteries): **50%**
   - `GLASS` (windshield, door glass, rear glass): **30%**
   - `FIBERGLASS`: **30%**
   - `METAL` (doors, bonnet, fenders, structural panels) — based on vehicle age on accident date:
     - `< 6 months`: **0%**
     - `6 months to 1 year`: **5%**
     - `1 year to 2 years`: **10%**
     - `2 years to 3 years`: **15%**
     - `3 years to 4 years`: **25%**
     - `4 years to 5 years`: **35%**
     - `5 years to 10 years`: **40%**
     - `> 10 years`: **50%**
   - When `zero_depreciation == True`: **0%** depreciation on all covered parts.

2. **Consumables Add-on (`consumables_cover`):**
   - Items tagged `CONSUMABLE` (engine oil, coolant, nuts/bolts, washers, AC gas, brake fluid) are **100% excluded** unless `consumables_cover == True`.

3. **Compulsory & Voluntary Deductibles (Excess):**
   - Private Car `< 1500cc`: **₹1,000** compulsory deductible.
   - Private Car `>= 1500cc`: **₹2,000** compulsory deductible.
   - Two-Wheeler: **₹100** compulsory deductible.
   - Add `voluntary_deductible_inr` from policy record.

4. **GST & Rate Card Reconciliation:**
   - Apply Indian GST rules (`18%` on labor/painting, `28%` on auto parts) and cap any garage-quoted part price that exceeds the seeded OEM rate card by more than `10%`.

5. **DPDP Act & IRDAI Audit Trail:**
   - Store all data in `asia-south1` (Mumbai) by default.
   - Persist an immutable `AuditLog` record containing `rule_version`, `model_version`, line-item depreciation math, and routing reason for every claim decision.
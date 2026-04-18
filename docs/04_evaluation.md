# Evaluation Plan — Predictive Attrition

## 1. Held-out test set
Final evaluation on a 20% stratified holdout (Stratified on `Attrition` + `nationality_group`).

## 2. Primary scorecard
| Model | PR-AUC | Recall@10% | C-index | Brier | ECE |
|-------|--------|-----------|---------|-------|-----|
| Logistic (baseline) | – | – | n/a | – | – |
| Cox PH | n/a | – | – | – | – |
| XGBoost + isotonic | – | – | n/a | – | – |
| **Ensemble** | – | – | – | – | – |

## 3. Calibration
Reliability diagram + Brier decomposition (reliability + resolution + uncertainty).

## 4. Fairness audit
For each protected attribute (`Gender`, `nationality_group`, `tenure_bucket`):
- Selection rate, TPR, FPR, FNR per subgroup
- Max subgroup recall gap (the **go/no-go gate** — must be ≤ 5 pts)
- Equalized-odds difference + demographic-parity difference
- If gate fails → apply `ThresholdOptimizer` with `EqualizedOdds` + re-measure

## 5. Slice analysis
- `Department` (Sales, R&D, HR)
- `JobRole` (top 5)
- `OverTime` on/off
- Tenure bucket (0–2, 2–5, 5–10, 10+ years)

## 6. Error analysis
- Confusion matrix at operating threshold (set by Recall@10% budget)
- SHAP waterfall for **5 TP · 5 FP · 5 FN** — included in the appendix screenshots

## 7. Robustness
- Drop `OverTime` → measure PR-AUC decay
- Inject 10% label noise → measure PR-AUC decay
- Simulate nationality-mix shift (50% → 30% / 70% split) → measure fairness recomputation

## 8. Business impact simulation
- Sort test employees by predicted risk.
- Assume HRBP acts on top-10% weekly; save rate 25%; avg retention value = 1.5× annual salary.
- Expected annual retained cost avoided = (headcount flagged × save rate × value). Populate after test run.

## 9. Deployment readiness checklist
- [ ] PR-AUC and Recall@10% beat baseline targets
- [ ] C-index ≥ 0.72
- [ ] Subgroup recall gap ≤ 5 pts (or mitigated via ThresholdOptimizer)
- [ ] SHAP top-3 returned by `/predict`
- [ ] Model card with fairness section published at `mlops/model_card.md`
- [ ] UI banner: "decision aid, not auto-action"
- [ ] Monthly retrain workflow in CI

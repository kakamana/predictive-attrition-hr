# Model Card — Predictive Attrition Ensemble

## Intended use
Decision-aid for HR Business Partners: rank employees by **90-day flight risk** and report **expected months to quit** + **top-3 reasons** per prediction. Never a trigger for automated employment decisions.

## Training data
Public IBM HR Analytics (1,470 employees) + O*NET 28.1 skills + abilities joined by SOC + reproducible Dubai-context overlay (nationality, contract, housing). See `data/data_card.md`.

## Model family
- Calibrated XGBoost (isotonic) — who
- Cox Proportional Hazards — when
- SHAP — why
- Fairlearn ThresholdOptimizer (Equalized Odds) if bias gate fails

## Metrics (held-out test, to be filled)
| Metric | Target |
|--------|--------|
| PR-AUC | ≥ 0.55 |
| Recall @ top-10% | ≥ 58% |
| C-index | ≥ 0.72 |
| Subgroup recall gap | ≤ 5 pts |
| p95 latency (CPU) | < 150 ms |

## Limitations
- Public sample is US-centric; Dubai overlay is distributional, not individual.
- `Gender` encoded binary in source data; subgroup analysis limited to that.
- Model correlates signals — causal claims are out of scope.

## Ethical considerations
- Decision-aid disclaimer returned on every API response.
- SHAP top-3 makes every prediction auditable by the HRBP.
- Fairness gate blocks release if subgroup recall gap > 5 pts.

## Retraining
- Monthly GH Action; retrain on PSI > 0.2 or recall drop > 5 pts.

## Ownership
- On-call DS: Asad
- Runbook: `mlops/runbook.md`

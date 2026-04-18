# Feasibility Study — Predictive Attrition

## 1. Data feasibility

### Primary: IBM HR Analytics Employee Attrition
- **URL:** https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
- **Size:** 1,470 rows, 35 columns, binary `Attrition` label.
- **License:** Open; widely used for HR benchmarks.
- **Fit:** canonical public baseline; every result in this project can be replicated by anyone.

### Augmentation: O*NET 28.1 Skills & Abilities
- **URL:** https://www.onetonline.org/ · taxonomy: https://www.onetcenter.org/database.html
- **Role mapping:** each IBM `JobRole` is mapped to an O*NET SOC code; skill / ability vectors joined.
- **Why:** adds portable *work-content* signal that generalizes beyond the specific IBM sample.

### Synthetic overlay: Dubai HR realism layer
- **Who adds it:** `src/attrition_risk/data.py::augment_dubai_context`.
- **What it adds:** nationality mix (Emirati, South Asian, Western, Other); contract type; bilingual-skills flag; housing allowance tier. Values drawn from published UAE labor-market distributions, not from any individual record.
- **Why:** demonstrates the domain fit without introducing PII; preserves reproducibility.

## 2. Technical feasibility
- **Algorithmic shortlist**
  - Classifier: logistic (baseline) · XGBoost (main) · Balanced RF (stretch)
  - Time-to-event: Cox PH (baseline) · Random Survival Forest (stretch)
  - Fairness: Fairlearn post-processing (equalized odds)
- **Compute:** 1 CPU, training under 5 minutes, inference < 50 ms.
- **Serving:** FastAPI + calibrated XGBoost pickle (~5 MB) + Cox lifelines object.

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small container | ~$8 |
| Storage | ~$1 |
| MLflow (self-hosted) | $0 |
| **Total** | **~$9 / mo** |

**Value:** retaining one mid-level hire saves ~1.5× annual salary (SHRM). A handful of successful retention interventions per quarter covers the model's existence many times over.

## 4. Operational feasibility
- **Retraining:** monthly scheduled GH Action; trigger retrain if recall@10% drops > 5 pts.
- **Monitoring:** Evidently drift; Fairlearn subgroup metrics; recall decomposition.
- **Human-in-the-loop:** every alert requires HRBP acknowledgement before an intervention action is logged.

## 5. Ethical / legal feasibility
- **Fairness:** recall parity gate ≤ 5 pts across nationality and gender. Block release otherwise.
- **Explainability:** SHAP top-3 in every API response; model card published.
- **Dignity-by-design:** model is a **decision aid for HRBPs**, never an auto-action trigger. UI and API docs explicitly state this.
- **PII:** features in the model are anonymized attributes; identifiers never leave the data warehouse.
- **Regulatory:** UAE PDPL + EU GDPR-equivalent right-to-explanation requirements met.

## 6. Recommendation
**Go.** Public benchmark data, open tooling, trivial infra cost, clear fairness gate, dignity-first framing. The main risk — disparate impact — is mitigated by a hard gate in CI, not a soft nice-to-have.

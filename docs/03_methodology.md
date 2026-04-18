# Methodology — Predictive Attrition

Three questions, one stack:
1. **Who** — XGBoost binary classifier with isotonic calibration.
2. **When** — Cox Proportional Hazards on tenure + event.
3. **Why** — SHAP top-3 per prediction, plus Fairlearn subgroup audit.

---

## 1. EDA plan
- Attrition base rate overall and by `Department`, `JobRole`, `OverTime`, `BusinessTravel`, `MaritalStatus`.
- Kaplan–Meier survival curves by `JobRole` — the sanity plot.
- Univariate stats: `MonthlyIncome`, `YearsAtCompany`, `DistanceFromHome`, `EnvironmentSatisfaction`, `StockOptionLevel`.
- Correlation + Cramer's V to flag near-duplicate encoders (e.g. `JobLevel` vs `JobRole`).
- Subgroup base-rate deltas (proxy fairness check before modeling).

## 2. Feature engineering
- **Income-to-role ratio:** `MonthlyIncome / median(MonthlyIncome | JobRole)` — captures under-paid outliers in a role.
- **Tenure-normalized promotions:** `YearsSinceLastPromotion / YearsAtCompany`.
- **Skill vector (O*NET):** 25 normalized skill + 52 ability scores per SOC code, joined on `JobRole → SOC`.
- **Dubai overlay features:** nationality group, contract type, bilingual flag, housing-tier.
- **Target-encoded (CV-safe):** `JobRole`, `EducationField`.
- **Preprocessor:** `StandardScaler` (numeric) + `OneHotEncoder(handle_unknown="ignore")` (categorical).

## 3. Who will quit — XGBoost classifier

Binary target $y \in \{0,1\}$ = attrition within 90 days.

Objective and split-gain identical to CLV project:

$$ \text{Gain} = \tfrac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma $$

**Calibration:** isotonic regression on the validation fold so that reported probabilities are reliable — non-negotiable for HR decision-aid use.

## 4. When — Cox Proportional Hazards

For tenure-in-months $T$ and event indicator $\delta$,

$$ h(t \mid x) = h_0(t)\, \exp(\beta^\top x) $$

with partial likelihood

$$ L(\beta) = \prod_{i:\delta_i=1} \frac{\exp(\beta^\top x_i)}{\sum_{j \in R(t_i)} \exp(\beta^\top x_j)}. $$

We check **proportional-hazards assumption** via Schoenfeld residuals; interactions with time are added if an assumption violation is detected (e.g. for `OverTime`).

## 5. Why — SHAP + Fairlearn

### 5.1 SHAP (local)
For each flagged employee, return the top-3 features by absolute SHAP value with a natural-language template per feature (*"Overtime flag is on, increasing risk"*, *"Distance from home is above 20 km, increasing risk"*, …).

### 5.2 Fairlearn subgroup audit
Protected attributes: `Gender`, `nationality_group`, `tenure_bucket`.
Metrics: `selection_rate`, `true_positive_rate`, `false_positive_rate` per subgroup; disparities relative to the most-advantaged group.

Gate: **`recall` gap across subgroups ≤ 5 percentage points** before release. If violated, apply **Fairlearn `ThresholdOptimizer`** with `EqualizedOdds` constraint on the classifier output.

## 6. Cross-validation
- **Temporal-aware split** — when real time-stamps are absent (as in IBM HR), we apply a proxy split by employee id bucket (5-fold Stratified) plus a **nationality-aware fold** so each subgroup is represented in every fold.
- **Nested CV** for XGBoost hyperparameters (Optuna TPE, 40 trials, objective = val PR-AUC).

## 7. Evaluation metrics
| Model | Primary | Secondary |
|-------|---------|-----------|
| XGBoost + isotonic | PR-AUC, Recall@10% | Brier, ECE, ROC-AUC |
| Cox PH | C-index | IBS, Schoenfeld p-value |
| Fairness audit | max subgroup recall gap | equalized-odds difference |

## 8. Interpretability
- **Global:** SHAP bar + beeswarm.
- **Local:** SHAP waterfall samples (5 TP, 5 FP, 5 FN) in `docs/04_evaluation.md`.
- **Cox coefficient forest plot** with 95% CIs.
- **What-if:** freeze all other features, toggle `OverTime` off, re-score → quantify hazard delta — framed as a managerial intervention lever.

## 9. References
- Chen & Guestrin, *XGBoost*, 2016.
- Cox, *Regression Models and Life-Tables*, 1972.
- Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* (SHAP), 2017.
- Agarwal et al., *A Reductions Approach to Fair Classification* (Fairlearn), 2018.
- Hardt, Price, Srebro, *Equality of Opportunity in Supervised Learning*, 2016.

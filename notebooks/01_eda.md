# Notebook 01 — EDA: IBM HR + O*NET + Dubai Overlay

>>> `from attrition_risk.data import make_training_frame; df = make_training_frame()`

## 1. Base-rate pass
- Overall attrition rate
- Rate by `Department`, `JobRole`, `OverTime`, `BusinessTravel`, `MaritalStatus`

## 2. Survival sanity check
- KM curves by `JobRole` (top-5 roles)
- Median tenure at quit for each group

## 3. Numeric feature distributions
- Histograms + Q-Q plots for `MonthlyIncome`, `DistanceFromHome`, `YearsAtCompany`, `YearsSinceLastPromotion`

## 4. Correlation / redundancy
- Corr matrix on numeric
- Cramer's V on categorical pairs (`JobLevel` vs `JobRole` suspect duplicates)

## 5. Subgroup pre-screen (proxy fairness)
- Attrition rate by `Gender`, `nationality_group`, `contract_type`
- Is the base-rate difference large enough to worry about disparate impact?

## 6. Hypotheses for modeling
1. `OverTime` is the single biggest lever.
2. Low `JobSatisfaction` + long `YearsSinceLastPromotion` is a dangerous combo.
3. O*NET skill-vector mean adds signal beyond `JobRole` alone.
4. `nationality_group` is informative but must be audited for fairness, not used as a causal target.

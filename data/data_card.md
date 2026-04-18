# Data Card — H1 Predictive Attrition

## Dataset composition

| Layer | Source | Rows × cols | Purpose |
|-------|--------|-------------|---------|
| Base | **IBM HR Analytics** (Kaggle) | 1,470 × 35 | Public canonical attrition benchmark |
| Skills join | **O*NET 28.1** | 25 skills + 52 abilities per SOC | Role-level work-content signal |
| Overlay | Synthetic Dubai context (`src/attrition_risk/data.py`) | adds 4 cols | Dubai HR realism — nationality mix, contract type, bilingual, housing-tier |

## Fields used by the model
Numeric: `Age, DailyRate, DistanceFromHome, Education, EnvironmentSatisfaction, HourlyRate, JobInvolvement, JobLevel, JobSatisfaction, MonthlyIncome, NumCompaniesWorked, PercentSalaryHike, PerformanceRating, RelationshipSatisfaction, StockOptionLevel, TotalWorkingYears, TrainingTimesLastYear, WorkLifeBalance, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager` + 25 O*NET skill scores + 52 O*NET ability scores.
Categorical: `BusinessTravel, Department, EducationField, Gender, JobRole, MaritalStatus, OverTime, nationality_group, contract_type, bilingual_flag, housing_tier`.
Target: `Attrition_90d` ∈ {0, 1}.

## Known biases
- IBM sample skews US-centric. The O*NET join is global but US-SOC-based.
- Gender is binary in the source; the model reports fairness at that granularity only.
- The synthetic Dubai overlay **does not** come from any individual record; it samples from published UAE labor-statistics distributions.

## PII
None. No names, emails, employee IDs, photographs, or national IDs are used.

## Splits
- Train 60% · val 20% · test 20%
- Stratified on `Attrition_90d` × `nationality_group` to keep subgroups balanced across folds.

## Reproducing
```bash
python -m attrition_risk.data  # downloads IBM HR + O*NET, builds processed parquet
```
The loader caches the downloads in `data/raw/`. Deterministic overlay seed = 42.

## Licensing
- IBM HR Analytics — open on Kaggle; standard dataset license.
- O*NET — public domain (US DoL).
- Synthetic overlay — MIT (this repo).

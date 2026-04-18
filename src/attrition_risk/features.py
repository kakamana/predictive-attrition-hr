"""Feature engineering for predictive attrition."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "Age", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
    "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
    "skill_vec_mean", "ability_vec_mean",
]

CATEGORICAL_FEATURES = [
    "BusinessTravel", "Department", "EducationField", "Gender", "JobRole",
    "MaritalStatus", "OverTime",
    "nationality_group", "contract_type", "housing_tier",
]


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived numeric features that often carry signal in attrition modeling."""
    out = df.copy()
    role_median = out.groupby("JobRole")["MonthlyIncome"].transform("median")
    out["income_to_role_median"] = out["MonthlyIncome"] / role_median
    out["promo_tenure_ratio"] = (
        out["YearsSinceLastPromotion"] / out["YearsAtCompany"].replace(0, 1)
    )
    return out


EXTRA_NUMERIC = ["income_to_role_median", "promo_tenure_ratio", "bilingual_flag"]


def build_feature_pipeline() -> Pipeline:
    numeric = Pipeline(steps=[("scaler", StandardScaler())])
    categorical = Pipeline(
        steps=[("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES + EXTRA_NUMERIC),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("pre", pre)])

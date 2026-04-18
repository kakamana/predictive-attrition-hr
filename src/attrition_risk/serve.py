"""Inference wrapper with SHAP top-3 explanations for each employee."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import models

EXPLANATION_TEMPLATES = {
    "OverTime": "frequent overtime is flagged",
    "income_to_role_median": "pay is below role median",
    "DistanceFromHome": "long commute",
    "YearsSinceLastPromotion": "long time since last promotion",
    "JobSatisfaction": "low job-satisfaction score",
    "EnvironmentSatisfaction": "low environment-satisfaction score",
    "WorkLifeBalance": "poor work-life-balance score",
    "YearsAtCompany": "short tenure",
    "StockOptionLevel": "no stock options",
    "promo_tenure_ratio": "promotion pace slower than peers",
}


@lru_cache(maxsize=1)
def _load_artifacts():
    return dict(
        clf=models.load("churn_clf.pkl"),
        cox=models.load("cox_ph.pkl"),
    )


def _top_shap_reasons(clf, row: pd.DataFrame, k: int = 3) -> list[str]:
    try:
        import shap  # lazy
    except ImportError:
        return []
    explainer = shap.Explainer(clf.named_steps["xgb"])
    # Explain on the preprocessed matrix to stay shape-safe
    X = clf.named_steps["preproc"].transform(row)
    sv = explainer(X)
    vals = sv.values[0]
    feat_names = clf.named_steps["preproc"].get_feature_names_out()
    idx = np.argsort(-np.abs(vals))[:k]
    reasons = []
    for i in idx:
        raw = feat_names[i].split("__")[-1]
        base = raw.split("_")[0]
        reasons.append(EXPLANATION_TEMPLATES.get(base, raw))
    return reasons


def predict_employee(employee: dict) -> dict:
    art = _load_artifacts()
    X = pd.DataFrame([employee])

    p = float(art["clf"].predict_proba(X)[:, 1][0])

    duration = max(float(employee.get("YearsAtCompany", 1)), 0.1)
    surv = art["cox"].predict_survival_function(
        pd.DataFrame([{k: employee[k] for k in [
            "Age", "MonthlyIncome", "JobSatisfaction", "EnvironmentSatisfaction",
            "WorkLifeBalance", "DistanceFromHome", "YearsAtCompany",
            "YearsSinceLastPromotion",
        ]} | {"OverTime": 1 if employee.get("OverTime") == "Yes" else 0}])
    ).iloc[:, 0]
    exp_months = float(np.trapz(surv.values, surv.index))

    reasons = _top_shap_reasons(art["clf"], X, k=3)
    return dict(
        quit_probability_90d=p,
        expected_months_to_quit=exp_months,
        top_risk_factors=reasons,
    )

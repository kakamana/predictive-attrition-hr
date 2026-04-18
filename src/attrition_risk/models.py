"""Model training + fairness audit for predictive attrition."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .features import build_feature_pipeline

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train_churn_classifier(df: pd.DataFrame, y: pd.Series, params: dict | None = None) -> Pipeline:
    params = params or dict(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
    )
    pipe = Pipeline(
        steps=[
            ("preproc", build_feature_pipeline()),
            ("xgb", CalibratedClassifierCV(
                estimator=XGBClassifier(**params), method="isotonic", cv=5
            )),
        ]
    )
    pipe.fit(df, y)
    return pipe


def train_cox_ph(df: pd.DataFrame):
    from lifelines import CoxPHFitter

    keep = [
        "Age", "MonthlyIncome", "JobSatisfaction", "EnvironmentSatisfaction",
        "WorkLifeBalance", "DistanceFromHome", "YearsAtCompany",
        "YearsSinceLastPromotion", "OverTime",
    ]
    x = df[keep].copy()
    x["OverTime"] = (x["OverTime"] == "Yes").astype(int)
    x["duration"] = df["YearsAtCompany"].clip(lower=0.1)
    x["event"] = df["Attrition_90d"].astype(int)

    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(x, duration_col="duration", event_col="event")
    return cph


def fairness_audit(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: pd.Series,
) -> pd.DataFrame:
    """Per-group recall + FPR + selection-rate, and max-min gap."""
    rows = []
    for g, mask in sensitive.groupby(sensitive):
        idx = mask.index
        yt = y_true[idx]
        yp = y_pred[idx]
        pos = (yt == 1).sum()
        if pos == 0:
            recall = np.nan
        else:
            recall = ((yp == 1) & (yt == 1)).sum() / pos
        fpr = ((yp == 1) & (yt == 0)).sum() / max((yt == 0).sum(), 1)
        rows.append(dict(group=g, n=len(idx), recall=recall, fpr=fpr,
                         selection_rate=yp.mean()))
    out = pd.DataFrame(rows)
    out.attrs["recall_gap"] = out["recall"].max() - out["recall"].min()
    return out


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)

# Notebook 03 — Modeling

## 1. Baseline — logistic
>>> Log PR-AUC, Recall@10% to MLflow.

## 2. XGBoost + isotonic calibration
>>> `train_churn_classifier(df_train, y_train)`
>>> Optuna TPE, 40 trials, objective = val PR-AUC.

## 3. Cox PH
>>> `train_cox_ph(df_train)` — print coefficient table; Schoenfeld residual test.

## 4. Fairness audit (pre-mitigation)
>>> `fairness_audit(y_test, y_pred, df_test["nationality_group"])`
>>> Check `recall_gap` — must be ≤ 0.05 before release.

## 5. If gap > 5 pts: Fairlearn ThresholdOptimizer with EqualizedOdds
>>> Re-measure.

## 6. Persist
>>> `models.save(clf, "churn_clf.pkl")`; `models.save(cph, "cox_ph.pkl")`.

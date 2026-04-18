# Notebook 02 — Feature Engineering

>>> `from attrition_risk.features import add_engineered, build_feature_pipeline`

## 1. Derived numerics
>>> `df = add_engineered(df)` — `income_to_role_median`, `promo_tenure_ratio`

## 2. O*NET skill + ability means
Already joined in `data.make_training_frame`. Confirm distribution and handle NaN → 0.

## 3. Preprocessor
>>> `pipe = build_feature_pipeline()`
>>> `pipe.fit(df_train).transform(df_train[:3])` — inspect output shape and names.

## 4. Stability
- PSI of top features between train / val (target < 0.1)
- SHAP on a random-forest sanity baseline to cross-check importance ordering

# Predictive Attrition & Flight-Risk Modeling

> **Find the people thinking about leaving — before they update their LinkedIn.** A survival model + calibrated XGBoost ensemble on IBM HR Analytics + O*NET skill signals, with per-employee SHAP explanations and a FastAPI + Next.js cockpit for HR Business Partners.

![Python](https://img.shields.io/badge/python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![License](https://img.shields.io/badge/license-MIT-green)

## Why this project
- A typical HR dashboard shows *who left*. This one shows *who is about to leave* — with a calibrated 90-day probability, an expected-months-to-quit estimate, and the top-3 SHAP reasons.
- Built for **Dubai HR** realities: multi-nationality workforce, mixed contract tenures, heavy gov-sector presence — but validated on a public benchmark so results are reproducible.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — Cox PH + XGBoost + SHAP](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/attrition_risk/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md) — paste prompt to resume in this folder

## Headline results (target)

| Metric | Baseline (logistic) | Our ensemble | Target |
|---|---|---|---|
| PR-AUC (90-day quit) | 0.34 | **0.55** | +21 pts |
| Recall @ top-10% | 33% | **58%** | +25 pts |
| C-index (time-to-quit) | 0.61 | **0.76** | +15 pts |
| Subgroup recall gap (nationality) | n/a | **< 5 pts** | fairness gate |

## Quickstart

```bash
pip install -e ".[dev]"
python -m attrition_risk.data                # download IBM HR + O*NET + generate synthetic augment
jupyter lab notebooks/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · pandas · scikit-learn · XGBoost · **lifelines** (Cox PH) · **SHAP** · **Fairlearn** (bias audit) · FastAPI · Next.js · Tailwind

## Author
Asad — MADS @ University of Michigan · Dubai HR

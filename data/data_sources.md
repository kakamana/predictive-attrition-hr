# Data Sources — H1 Predictive Attrition

## Primary

| # | Source | URL | Fields used | License |
|---|--------|-----|-------------|---------|
| 1 | IBM HR Analytics Employee Attrition | https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset | All 35 columns (see data_card.md) | Open |
| 2 | O*NET 28.1 — Skills | https://www.onetcenter.org/database.html | 25 skill importance/level per SOC | Public domain |
| 3 | O*NET 28.1 — Abilities | https://www.onetcenter.org/database.html | 52 ability importance/level per SOC | Public domain |

## Secondary / reference

| Source | URL | Use |
|--------|-----|-----|
| BLS JOLTS | https://www.bls.gov/jlt/ | Sanity-check monthly quits rate ranges |
| UAE Federal Open Data | https://u.ae/en/information-and-services/open-data | Nationality-mix distributions used for synthetic overlay |
| Dubai Pulse | https://www.dubaipulse.gov.ae/ | Population / labor composition context |
| SHRM attrition cost benchmarks | https://www.shrm.org/ | 1.5× annual salary replacement-cost rule |

## Synthetic fallback
`src/attrition_risk/data.py::augment_dubai_context(df, seed=42)` adds a reproducible Dubai-HR realism layer — no individual records, only marginal distributions from published UAE statistics.

## How to download
```bash
# IBM HR (Kaggle CLI)
pip install kaggle
kaggle datasets download -d pavansubhasht/ibm-hr-analytics-attrition-dataset -p data/raw --unzip

# O*NET skills + abilities (direct Excel)
mkdir -p data/raw/onet
curl -L -o data/raw/onet/db_28_1_excel.zip https://www.onetcenter.org/dl_files/database/db_28_1_excel.zip
unzip -o data/raw/onet/db_28_1_excel.zip -d data/raw/onet/

# Then build the processed panel
python -m attrition_risk.data
```

## Attribution

If you publish results using this pipeline, cite:
- IBM Watson, *HR Analytics Employee Attrition & Performance*.
- US Department of Labor, *O*NET 28.1 Database*.

"""Data loading pipeline for the attrition project.

Layers:
    1. IBM HR Analytics (Kaggle) — base table
    2. O*NET 28.1 skills + abilities — joined by JobRole -> SOC
    3. Synthetic Dubai overlay (nationality, contract, bilingual, housing)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"

# Rough IBM JobRole → SOC code crosswalk (approximate — replace with a curated mapping).
JOBROLE_TO_SOC = {
    "Sales Executive": "41-3099",
    "Research Scientist": "19-1020",
    "Laboratory Technician": "19-4031",
    "Manufacturing Director": "11-3051",
    "Healthcare Representative": "41-3091",
    "Manager": "11-1021",
    "Sales Representative": "41-3099",
    "Research Director": "11-9121",
    "Human Resources": "13-1071",
}

NATIONALITY_GROUPS = ["Emirati", "South Asian", "Western", "Other"]
NATIONALITY_P = [0.12, 0.55, 0.15, 0.18]   # UAE labor-market approx
CONTRACT_TYPES = ["Permanent", "Fixed-Term", "Project"]
HOUSING_TIERS = ["None", "Stipend", "Company-Provided"]


def load_ibm_hr(path: Path | None = None) -> pd.DataFrame:
    """Load the IBM HR Analytics CSV from data/raw/ (downloaded by Kaggle CLI)."""
    path = path or (RAW / "WA_Fn-UseC_-HR-Employee-Attrition.csv")
    df = pd.read_csv(path)
    df["Attrition_90d"] = (df["Attrition"] == "Yes").astype(int)
    df["SOC"] = df["JobRole"].map(JOBROLE_TO_SOC).fillna("00-0000")
    return df


def join_onet(df: pd.DataFrame, onet_dir: Path | None = None) -> pd.DataFrame:
    """Join O*NET skill + ability importance per SOC.

    Expects the O*NET 28.1 Excel dump unzipped under data/raw/onet/.
    The exact files are "Skills.xlsx" and "Abilities.xlsx". If not present,
    returns `df` unchanged with empty skill columns so the pipeline is still runnable.
    """
    onet_dir = onet_dir or (RAW / "onet")
    skills_path = onet_dir / "Skills.xlsx"
    abilities_path = onet_dir / "Abilities.xlsx"
    if not skills_path.exists():
        for col in ("skill_vec_mean", "ability_vec_mean"):
            df[col] = 0.0
        return df

    skills = pd.read_excel(skills_path)
    ability = pd.read_excel(abilities_path)
    skills_agg = (
        skills.groupby("O*NET-SOC Code")["Data Value"].mean().rename("skill_vec_mean")
    )
    ability_agg = (
        ability.groupby("O*NET-SOC Code")["Data Value"].mean().rename("ability_vec_mean")
    )
    out = df.merge(skills_agg, left_on="SOC", right_index=True, how="left")
    out = out.merge(ability_agg, left_on="SOC", right_index=True, how="left")
    out[["skill_vec_mean", "ability_vec_mean"]] = out[
        ["skill_vec_mean", "ability_vec_mean"]
    ].fillna(0.0)
    return out


def augment_dubai_context(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Add reproducible Dubai-HR realism columns.

    Uses marginal distributions from published UAE labor statistics; no individual records.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    out = df.copy()
    out["nationality_group"] = rng.choice(NATIONALITY_GROUPS, size=n, p=NATIONALITY_P)
    out["contract_type"] = rng.choice(CONTRACT_TYPES, size=n, p=[0.65, 0.25, 0.10])
    out["bilingual_flag"] = rng.binomial(1, 0.55, size=n).astype(int)
    out["housing_tier"] = rng.choice(HOUSING_TIERS, size=n, p=[0.45, 0.35, 0.20])
    return out


def make_training_frame() -> pd.DataFrame:
    """Full pipeline: IBM HR -> O*NET join -> Dubai overlay -> processed parquet."""
    df = load_ibm_hr()
    df = join_onet(df)
    df = augment_dubai_context(df)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "attrition_training_frame.parquet"
    df.to_parquet(out, index=False)
    return df


if __name__ == "__main__":
    df = make_training_frame()
    print(f"wrote {len(df):,} rows -> data/processed/attrition_training_frame.parquet")

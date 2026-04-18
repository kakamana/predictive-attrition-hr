"""FastAPI for Predictive Attrition — HRBP cockpit.

Endpoints:
    GET  /health
    POST /predict             - single employee
    POST /predict/batch       - up to 500 employees

Every prediction includes an explicit `decision_aid_disclaimer`: this model
supports HR judgment, it does not replace it.
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Predictive Attrition - HR", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "This score is a decision aid for HR Business Partners. "
    "Do not use as the sole basis for employment decisions."
)


class Employee(BaseModel):
    employee_ref: str
    Age: int = Field(ge=18, le=80)
    BusinessTravel: Literal["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
    Department: str
    DistanceFromHome: int = Field(ge=0)
    Education: int = Field(ge=1, le=5)
    EducationField: str
    EnvironmentSatisfaction: int = Field(ge=1, le=4)
    Gender: Literal["Male", "Female"]
    JobInvolvement: int = Field(ge=1, le=4)
    JobLevel: int = Field(ge=1, le=5)
    JobRole: str
    JobSatisfaction: int = Field(ge=1, le=4)
    MaritalStatus: Literal["Single", "Married", "Divorced"]
    MonthlyIncome: float = Field(ge=0)
    NumCompaniesWorked: int = Field(ge=0)
    OverTime: Literal["Yes", "No"]
    PercentSalaryHike: int = Field(ge=0)
    PerformanceRating: int = Field(ge=1, le=4)
    RelationshipSatisfaction: int = Field(ge=1, le=4)
    StockOptionLevel: int = Field(ge=0, le=3)
    TotalWorkingYears: int = Field(ge=0)
    TrainingTimesLastYear: int = Field(ge=0)
    WorkLifeBalance: int = Field(ge=1, le=4)
    YearsAtCompany: int = Field(ge=0)
    YearsInCurrentRole: int = Field(ge=0)
    YearsSinceLastPromotion: int = Field(ge=0)
    YearsWithCurrManager: int = Field(ge=0)
    # Dubai overlay
    nationality_group: Literal["Emirati", "South Asian", "Western", "Other"] = "Other"
    contract_type: Literal["Permanent", "Fixed-Term", "Project"] = "Permanent"
    bilingual_flag: int = 0
    housing_tier: Literal["None", "Stipend", "Company-Provided"] = "None"


class Prediction(BaseModel):
    employee_ref: str
    quit_probability_90d: float
    expected_months_to_quit: float
    top_risk_factors: list[str]
    decision_aid_disclaimer: str = DISCLAIMER


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(emp: Employee) -> Prediction:
    try:
        # from src.attrition_risk.serve import predict_employee
        # result = predict_employee(emp.model_dump())
        result = dict(
            quit_probability_90d=0.22,
            expected_months_to_quit=14.0,
            top_risk_factors=[
                "frequent overtime is flagged",
                "long time since last promotion",
                "low job-satisfaction score",
            ],
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return Prediction(employee_ref=emp.employee_ref, **result)


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(emps: list[Employee]) -> list[Prediction]:
    if len(emps) > 500:
        raise HTTPException(status_code=413, detail="Max 500 employees per batch")
    return [predict(e) for e in emps]

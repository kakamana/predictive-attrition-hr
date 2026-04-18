from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


SAMPLE = dict(
    employee_ref="E1", Age=30, BusinessTravel="Travel_Rarely", Department="Sales",
    DistanceFromHome=10, Education=3, EducationField="Marketing",
    EnvironmentSatisfaction=3, Gender="Female", JobInvolvement=3, JobLevel=2,
    JobRole="Sales Executive", JobSatisfaction=3, MaritalStatus="Single",
    MonthlyIncome=5000, NumCompaniesWorked=2, OverTime="No", PercentSalaryHike=11,
    PerformanceRating=3, RelationshipSatisfaction=3, StockOptionLevel=0,
    TotalWorkingYears=8, TrainingTimesLastYear=2, WorkLifeBalance=3,
    YearsAtCompany=3, YearsInCurrentRole=2, YearsSinceLastPromotion=1,
    YearsWithCurrManager=2, nationality_group="South Asian",
    contract_type="Permanent", bilingual_flag=1, housing_tier="Stipend",
)


def test_predict_stub():
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["quit_probability_90d"] <= 1
    assert body["top_risk_factors"]
    assert "decision_aid_disclaimer" in body


def test_dubai_overlay_deterministic():
    import pandas as pd
    from attrition_risk.data import augment_dubai_context

    base = pd.DataFrame({"x": range(50)})
    a = augment_dubai_context(base, seed=42)
    b = augment_dubai_context(base, seed=42)
    assert (a == b).all().all()

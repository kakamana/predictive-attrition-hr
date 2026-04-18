"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type Prediction = {
  employee_ref: string;
  quit_probability_90d: number;
  expected_months_to_quit: number;
  top_risk_factors: string[];
  decision_aid_disclaimer: string;
};

const demoEmployee = {
  employee_ref: "E-1042",
  Age: 33,
  BusinessTravel: "Travel_Frequently",
  Department: "Sales",
  DistanceFromHome: 22,
  Education: 3,
  EducationField: "Marketing",
  EnvironmentSatisfaction: 2,
  Gender: "Female",
  JobInvolvement: 3,
  JobLevel: 2,
  JobRole: "Sales Executive",
  JobSatisfaction: 2,
  MaritalStatus: "Single",
  MonthlyIncome: 5400,
  NumCompaniesWorked: 3,
  OverTime: "Yes",
  PercentSalaryHike: 11,
  PerformanceRating: 3,
  RelationshipSatisfaction: 3,
  StockOptionLevel: 0,
  TotalWorkingYears: 9,
  TrainingTimesLastYear: 2,
  WorkLifeBalance: 2,
  YearsAtCompany: 4,
  YearsInCurrentRole: 2,
  YearsSinceLastPromotion: 3,
  YearsWithCurrManager: 2,
  nationality_group: "South Asian",
  contract_type: "Permanent",
  bilingual_flag: 1,
  housing_tier: "Stipend",
};

export default function Home() {
  const [pred, setPred] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);

  async function run() {
    setLoading(true);
    const res = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(demoEmployee),
    });
    setPred(await res.json());
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-3xl mx-auto">
      <h1 className="text-3xl font-bold">HR Flight-Risk Cockpit</h1>
      <p className="opacity-70 mb-6">
        Who is thinking about leaving — with the why, not just the who.
      </p>

      <button
        onClick={run}
        disabled={loading}
        className="rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
      >
        {loading ? "Scoring..." : "Score demo employee"}
      </button>

      {pred && (
        <>
          <div className="mt-8 grid grid-cols-2 gap-4">
            <Stat
              label="Quit P (90d)"
              value={(pred.quit_probability_90d * 100).toFixed(1) + "%"}
            />
            <Stat
              label="Expected months to quit"
              value={pred.expected_months_to_quit.toFixed(1)}
            />
          </div>
          <div className="mt-6 rounded-2xl border p-4">
            <div className="text-xs uppercase opacity-60">Top risk factors</div>
            <ul className="mt-2 list-disc list-inside">
              {pred.top_risk_factors.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
          </div>
          <p className="mt-6 text-xs opacity-60 italic">
            {pred.decision_aid_disclaimer}
          </p>
        </>
      )}
    </main>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl border p-4">
      <div className="text-xs uppercase tracking-wide opacity-60">{label}</div>
      <div className="text-2xl font-semibold mt-1">{value}</div>
    </div>
  );
}

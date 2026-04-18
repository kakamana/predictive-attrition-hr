# Business Requirements — Predictive Attrition / Flight-Risk

## 1. Problem Statement
HR Business Partners (HRBPs) in a large multi-nationality employer typically learn that an employee is leaving only **after** a resignation notice — often 30 days before the last working day. At that point, knowledge-transfer risk is acute, replacement costs are fully committed, and retention incentives have a success rate around 10–15%. Leadership wants a **90-day flight-risk system** that flags at-risk employees early, explains *why* (top-3 SHAP factors), and is auditable for fairness across nationality, gender, and tenure cohorts. Target user: HRBPs in the Dubai HR department.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| HR Business Partner | Retain critical employees | Retention interventions grounded in specific risk signals |
| Chief People Officer | Lower regrettable attrition % | 90-day rolling attrition down 15% |
| Diversity & Inclusion | Fair treatment across subgroups | Recall parity ≤ 5pt gap across nationality and gender |
| Data Protection Officer | PII + explanation compliance | SHAP top-3 shipped with each prediction; audit log |
| L&D | Target training at flight-risk roles | Weekly feed of at-risk role × skill clusters |

## 3. Business Objectives
1. Identify **58% of 90-day quitters within the top 10%** of predicted risk.
2. Deliver **expected months-to-quit** per flagged employee with C-index ≥ 0.72.
3. Every prediction returns **top-3 SHAP risk factors** in plain English.
4. **Fairness gate:** subgroup recall gap (nationality, gender) < 5 percentage points before go-live.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Recall @ top-10% | 90-day quitters in top decile of risk | ≥ 58% | 33% |
| PR-AUC | Precision-recall AUC | ≥ 0.55 | 0.34 |
| C-index | Time-to-quit concordance | ≥ 0.72 | 0.61 |
| Subgroup recall gap | max − min recall across nationality groups | ≤ 5 pts | – |
| Intervention success | % of flagged who stay after HRBP action | ≥ 25% (pilot target) | ~12% |

## 5. Scope
**In scope:** permanent employees with ≥ 90 days tenure; public IBM HR Analytics columns plus O*NET skill vectors per role; synthetic Dubai overlay for Emirati/expat representation.
**Out of scope:** short-term contractors, interns, new joiners < 90 days; PII beyond the anonymized features documented in `data/data_card.md`.

## 6. Constraints & Assumptions
- **PII / privacy:** no raw identifiers; features aggregated or hashed. Monthly access audit.
- **Explainability (GDPR-equivalent + UAE PDPL):** every flagged prediction ships SHAP top-3.
- **Latency:** p95 < 150 ms; daily batch + on-demand single-record API.
- **Compute:** CPU-only, single container.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Disparate impact across nationality | Medium | High | Fairlearn audit in CI; block release if gap > 5 pts |
| Label leakage via performance-review timing | High | High | Strict cutoff 90 days before label window |
| HRBP over-reliance ("the model said so") | Medium | Medium | UI shows SHAP + explicit "decision aid, not decision" banner |
| Concept drift post-reorg | Medium | High | Monthly PSI on top-5 features; retrain trigger |

## 8. Timeline
- **Week 1** — IBM HR loader + O*NET join + synthetic overlay; EDA
- **Week 2** — Baseline logistic + Cox PH; first Fairlearn pass
- **Week 3** — XGBoost + isotonic calibration + SHAP
- **Week 4** — API + UI + model card
- **Week 5** — Content (Medium / LinkedIn / YouTube); ship

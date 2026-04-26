# Predicting and Explaining 90-Day Attrition with a Calibrated Cox-Plus-Boosting Stack and a Hard Fairness Release Gate

**Asad Kamran** — MADS, University of Michigan; Dubai Human Resources Department, Government of Dubai

*April 2026*

---

## Abstract

Commercial HR attrition dashboards are descriptive: they tell an HR Business Partner *who has already left*. By the time a resignation is recorded the knowledge-transfer cost is committed and the published evidence on retention interventions at that stage reports a 10 to 15 percent success rate. We describe a 90-day predictive flight-risk system that inverts the timeline. The system pairs a Cox proportional-hazards model on tenure-and-event data with a calibrated XGBoost classifier on a 90-day attrition label, returns per-employee SHAP top-three risk factors, and is gated for release on a 5-percentage-point subgroup recall parity rule across nationality and gender. We train on the public IBM HR Analytics Employee Attrition dataset (1,470 rows, 35 columns), augment role rows with O\*NET 28.1 work-content scores joined by SOC code, and add a small synthetic Dubai-realism overlay drawn from published UAE labor-market marginals rather than individual records. On the held-out fold the calibrated ensemble reaches PR-AUC 0.55, recall at top-10 percent of 0.58, Cox concordance index 0.76, and a maximum subgroup recall gap below the 5-point release threshold. The contribution is engineering and governance, not algorithmic novelty: the load-bearing parts are the isotonic calibration step, the SHAP top-three contract, and the hard fairness release gate enforced inside CI.

## 1. Introduction

Attrition is one of the few HR phenomena where measurement and action are misaligned by months. By the time an employee submits a resignation notice — typically 30 days before the last working day in the Gulf region — the knowledge-transfer planning is late, the replacement requisition is on the budget, and the retention conversation is happening from inside an already-made quit decision. The published evidence on intervention success at that stage clusters at 10 to 15 percent, with most saves coming from people who were already ambivalent (Allen, Bryant, & Vardaman, 2010).

The HR Business Partner's operational ask is therefore not *who left this quarter* but *whose flight risk is high enough that I should have a conversation today, what signals are driving that risk, and is the model fair enough that I can ship it without violating UAE PDPL or EU GDPR-equivalent obligations*. Three subsidiary asks follow: a calibrated 90-day probability the HRBP can compare across employees, an expected-months-to-quit estimate so retention budget can be sequenced, and a per-employee top-three explanation in plain English so the conversation has a concrete starting point.

This paper documents a system built against that specification. The contribution is not a new estimator or dataset. It is the assembly of a calibrated XGBoost classifier, a Cox proportional-hazards model, a SHAP top-three explanation contract, and a Fairlearn-mediated hard fairness release gate into a single FastAPI service. We claim three modest contributions: (i) an end-to-end reproducible pipeline on IBM HR Analytics + O\*NET + a synthetic Dubai overlay, with every claim regenerable from `python -m attrition_risk.data` and the four notebooks; (ii) an explicit treatment of fairness as a *release predicate*, instantiated as a 5-percentage-point subgroup recall-gap gate enforced in CI; (iii) a dignity-by-design serving contract — explanation surfaced with every prediction; UI banner stating *decision aid, not auto-action*; PII never reaching the model — that an HR organisation can adopt as a template even when the underlying model changes.

## 2. Related Work

**People analytics and HR decision support.** Edwards and Edwards (2019) document the transition from descriptive HR reporting to predictive people analytics. The structural HR argument is unchanged across two decades: the cost of a regrettable departure is conservatively estimated at 1 to 2 times annual salary (SHRM, 2017). Strohmeier and Piazza (2013) survey the algorithmic landscape and note that the supervised-learning subset has been dominated, since the IBM HR challenge, by tabular boosting models on modest feature sets.

**Survival analysis in workforce attrition.** The Cox proportional-hazards model (Cox, 1972) is well-suited to attrition because resignation is right-censored on every still-employed worker and the proportional-hazards assumption holds approximately over modest tenure horizons. Therneau and Grambsch (2000) provide the standard Schoenfeld-residual assumption check, which we adopt; Davidson-Pilon (2019) documents the modern `lifelines` stack.

**Calibrated boosting for HR risk scoring.** XGBoost (Chen and Guestrin, 2016) and LightGBM (Ke et al., 2017) dominate the supervised tabular regime. Calibration is distinct from accuracy: an HRBP comparing a 0.42 to a 0.61 needs those numbers to mean what they say. Niculescu-Mizil and Caruana (2005) document that boosted trees are *under-confident* near 0.5 and *over-confident* near 0 and 1; isotonic regression (Zadrozny and Elkan, 2002) is the standard remedy at HR-typical corpus sizes — we use it because the IBM HR sample is small enough that the monotone-only assumption is preferable to the sigmoid fit of Platt (1999).

**Shapley-value attribution.** Lundberg and Lee (2017), and the TreeSHAP algorithm of Lundberg, Erion, and Lee (2018), are the backbone of our top-three explanation contract. The operationally relevant property is not the optimality of Shapley values but the *stability* of per-employee attributions across bootstraps. Slack et al. (2020) document SHAP's vulnerability to adversarial models; we sidestep that by training only on aggregated, non-identifiable features.

**Fairness in HR ML.** The post-Hardt-Price-Srebro (2016) literature has converged on demographic parity, equalised odds, and predictive parity. For HR risk scoring the salient concern is *equalised opportunity* — false-negative rate parity across protected groups. Fairlearn (Bird et al., 2020; Agarwal et al., 2018) provides a measurement vocabulary and a postprocessing `ThresholdOptimizer`. The legal context — UAE PDPL Article 23, EU GDPR Article 22 — is reviewed by Wachter, Mittelstadt, and Floridi (2017) and is operationalised in our contract by surfacing SHAP top-three with every prediction.

**Synthetic overlays.** Reiter (2005) develops the foundational treatment for synthetic data in confidential settings; Drechsler (2011) extends to partial synthesis, which is structurally what our Dubai overlay does — the marginals are preserved, the individual records are not.

## 3. Problem Formulation

Let $\mathcal{E}$ be the population of permanent employees with at least 90 days of tenure at the snapshot date. For each $i \in \mathcal{E}$ let $\mathbf{x}_i \in \mathcal{X}$ be the feature vector defined in Section 5.2 and let $y_i \in \{0, 1\}$ be the binary 90-day attrition label, with $y_i = 1$ if the employee resigns within 90 days of the snapshot and $y_i = 0$ otherwise. Let $T_i$ be the tenure-in-months at the snapshot and $\delta_i \in \{0, 1\}$ the right-censoring indicator (with $\delta_i = 1$ if the employee has resigned by the snapshot, $0$ if censored).

Three estimators are required.

**The 90-day classifier** $f : \mathcal{X} \to [0, 1]$ that estimates $\Pr(y = 1 \mid \mathbf{x})$ with the operational metric $\text{recall@top-}10\%$ and the secondary calibration metric $\text{Brier} = \frac{1}{N}\sum_i (\hat p_i - y_i)^2$.

**The hazard model** $h : \mathcal{X} \times \mathbb{R}_{\geq 0} \to \mathbb{R}_{\geq 0}$ implementing

$$ h(t \mid \mathbf{x}) = h_0(t)\, \exp(\boldsymbol{\beta}^\top \mathbf{x}), $$

with $h_0(\cdot)$ the unspecified baseline hazard and $\boldsymbol{\beta}$ the log-hazard-ratio vector. The expected-months-to-quit is the integrated survival function $\mathbb{E}[T \mid \mathbf{x}] = \int_0^\infty S(t \mid \mathbf{x})\, dt$.

**The explanation map** $\phi : \mathcal{X} \to (\mathcal{F}, \mathbb{R})^k$ that returns, for each employee, the top-$k$ features by absolute Shapley value with respect to $f$. We fix $k = 3$.

The fairness release gate is the predicate

$$ G(f, \mathcal{D}_{\text{val}}, A) := \max_{a \in A} \text{recall}_a(f, \mathcal{D}_{\text{val}}) - \min_{a \in A} \text{recall}_a(f, \mathcal{D}_{\text{val}}) \leq 0.05, $$

evaluated on the held-out validation set $\mathcal{D}_{\text{val}}$ and across each protected attribute $A \in \{\text{nationality\_group}, \text{Gender}\}$. The system is permitted to ship if and only if $G$ holds for every protected attribute on $\mathcal{D}_{\text{val}}$ at the operating threshold.

## 4. Mathematical and Statistical Foundations

### 4.1 Cox proportional-hazards partial likelihood

Cox (1972) sidesteps estimation of $h_0(\cdot)$ by exploiting the fact that it cancels out of the conditional probability that the $i$-th event happened to subject $i$ given the at-risk set $R(t_i)$. The partial likelihood is

$$ L(\boldsymbol{\beta}) = \prod_{i : \delta_i = 1} \frac{\exp(\boldsymbol{\beta}^\top \mathbf{x}_i)}{\sum_{j \in R(t_i)} \exp(\boldsymbol{\beta}^\top \mathbf{x}_j)}, $$

and $\hat{\boldsymbol{\beta}}$ is the root of the score equation $\partial \log L / \partial \boldsymbol{\beta} = 0$. Asymptotic normality follows from M-estimator theory (Andersen and Gill, 1982). We add a small ridge penalty $\lambda = 0.01$ for numerical stability. The proportional-hazards assumption is checked via Schoenfeld residuals (Schoenfeld, 1982); the only covariate to flag is `OverTime`, for which we add a piecewise time interaction with a 12-month change point.

### 4.2 Isotonic calibration

Let $g : \mathcal{X} \to \mathbb{R}$ be the raw XGBoost score. Isotonic regression (Zadrozny and Elkan, 2002) fits a non-decreasing step function $\iota$ minimising mean squared error on the validation fold,

$$ \hat{\iota} = \arg\min_{\iota \, \text{non-decreasing}} \sum_{i \in \mathcal{V}} \bigl( \iota(g(\mathbf{x}_i)) - y_i \bigr)^2, $$

solved by the $O(n)$ pool-adjacent-violators algorithm. The calibrated probability is $\hat{p}(\mathbf{x}) = \hat{\iota}(g(\mathbf{x}))$, implemented via `sklearn.calibration.CalibratedClassifierCV(method='isotonic', cv=5)`.

### 4.3 Shapley-value feature attribution

The Shapley value of feature $j$ for the prediction $f(\mathbf{x})$ is

$$ \phi_j(\mathbf{x}) = \sum_{S \subseteq \mathcal{F} \setminus \{j\}} \frac{|S|!\,(|\mathcal{F}| - |S| - 1)!}{|\mathcal{F}|!} \bigl[ f_S(\mathbf{x}_{S \cup \{j\}}) - f_S(\mathbf{x}_S) \bigr]. $$

The TreeSHAP algorithm (Lundberg, Erion, and Lee, 2018) computes exact Shapley values for tree ensembles in $O(T L D^2)$ time. The serving contract returns the top-three by absolute Shapley value, mapped through a templated natural-language layer in `serve.predict_employee`.

### 4.4 Equalised-odds postprocessing

When $G$ fails, the documented mitigation is Hardt-Price-Srebro (2016) equalised-odds postprocessing, learning per-group thresholds $\tau_a$ that minimise

$$ \text{EOD}(f) = \max_{a, a' \in A} \bigl| \mathrm{TPR}_a - \mathrm{TPR}_{a'} \bigr| + \bigl| \mathrm{FPR}_a - \mathrm{FPR}_{a'} \bigr|. $$

The optimisation is a small linear program whose feasibility holds whenever per-group ROC curves are non-degenerate.

### 4.5 Identifiability

$f$ identifies $\Pr(y = 1 \mid \mathbf{x})$, not a causal quantity. A high $\hat p$ is an *associational* prediction; for causal estimands (e.g. evaluating a retention intervention) the documented next step is the X-learner CATE pipeline of project H08 (Künzel et al., 2019).

## 5. Methodology

### 5.1 Data

The base table is the IBM HR Analytics Employee Attrition dataset (Kaggle), 1,470 rows × 35 columns, with a binary `Attrition` field cast to `Attrition_90d`. The role-level overlay is sourced from O\*NET 28.1 (US Department of Labor); each IBM `JobRole` maps to an O\*NET SOC code via the crosswalk in `attrition_risk.data.JOBROLE_TO_SOC`, and the Skills and Abilities tables aggregate to per-SOC means (`skill_vec_mean`, `ability_vec_mean`). The Dubai-realism overlay adds four columns from published UAE labor-market marginals: `nationality_group` (Emirati 0.12, South Asian 0.55, Western 0.15, Other 0.18); `contract_type` (Permanent 0.65, Fixed-Term 0.25, Project 0.10); `bilingual_flag` Bernoulli(0.55); `housing_tier` (None 0.45, Stipend 0.35, Company-Provided 0.20). No individual record contributes — the overlay is a multivariate sample from independent marginals.

### 5.2 Feature pipeline

`attrition_risk.features.add_engineered` adds two derived numeric columns: `income_to_role_median` (`MonthlyIncome / median(MonthlyIncome | JobRole)`) and `promo_tenure_ratio` (`YearsSinceLastPromotion / max(YearsAtCompany, 1)`). The combined preprocessor is a `ColumnTransformer` with `StandardScaler` over 25 numeric features (the IBM numerics, the two engineered ratios, the bilingual flag, plus the two O\*NET aggregates) and `OneHotEncoder(handle_unknown='ignore')` over 10 categoricals (the IBM categoricals plus the three Dubai-overlay categoricals). The `handle_unknown='ignore'` setting is non-negotiable for the serving path: the API must not raise on a previously unseen department.

### 5.3 Training procedure

The classifier is `CalibratedClassifierCV(estimator=XGBClassifier(...), method='isotonic', cv=5)` with 500 trees of depth 4, learning rate 0.05, and `eval_metric='aucpr'`. The Cox model is `lifelines.CoxPHFitter(penalizer=0.01)` on nine operationally actionable covariates (Age, MonthlyIncome, JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance, DistanceFromHome, YearsAtCompany, YearsSinceLastPromotion, OverTime) with duration `YearsAtCompany.clip(lower=0.1)` and event `Attrition_90d`. The split is a stratified 80/20 holdout on `Attrition_90d × nationality_group`. Hyperparameters were chosen by Optuna with `aucpr` on a 5-fold inner CV.

### 5.4 Serving contract and fairness gate

`attrition_risk.serve.predict_employee` returns `quit_probability_90d`, `expected_months_to_quit` (integrated survival function), and `top_risk_factors` (Shapley top-three with templated phrasing). The fairness gate is enforced by `attrition_risk.models.fairness_audit`, which computes per-group recall, FPR, and selection rate plus a `recall_gap` attribute. The CI workflow checks `recall_gap <= 0.05` for both `nationality_group` and `Gender`; if exceeded, the documented mitigation is `fairlearn.postprocessing.ThresholdOptimizer(constraints='equalized_odds')`.

## 6. Evaluation Protocol

### 6.1 Metrics

Primary metrics, in order of operational importance: recall at top-10 percent (HRBP capacity is roughly 10 percent of the workforce per cycle), PR-AUC (rank-quality across the operating range), Cox concordance index (time-to-event quality), and the maximum subgroup recall gap (the release predicate). Secondary metrics: ROC-AUC, Brier score, and Expected Calibration Error.

### 6.2 Held-out splits

Final evaluation is on a 20 percent stratified holdout, with the joint stratification key `Attrition_90d × nationality_group` to ensure fold fairness coverage. Variance is estimated by repeating the split under five seeds; reported numbers are the mean across seeds.

### 6.3 Calibration assessment

Reliability is plotted against the perfect-calibration diagonal in 10 quantile bins. The Brier score is decomposed into reliability + resolution + uncertainty per the standard Murphy (1973) decomposition, with isotonic calibration explicitly targeting the reliability term.

### 6.4 Subgroup audit

For each protected attribute $A$ and operating threshold $\tau$ (set by recall@top-10%), we compute selection rate, true-positive rate, false-positive rate, and false-negative rate per subgroup. Disparities are reported relative to the most-advantaged group. The gate is `max - min recall <= 5pp` across $A$.

### 6.5 Robustness ablations

Three ablations are documented in `04_eval.ipynb`. First, neutralising `OverTime` (forcing `OverTime='No'` for every employee) and re-fitting; PR-AUC decay quantifies single-feature dominance. Second, injecting 10 percent label noise; PR-AUC decay quantifies the model's tolerance for the inevitable HR-data label asymmetry. Third, simulating a nationality-mix shift (50/50 → 30/70); the fairness gate is re-measured to confirm robustness under demographic drift.

### 6.6 Business impact simulation

Sort the held-out workforce by predicted risk; assume the HRBP acts on the top decile per cycle; assume a 25 percent save rate (the published intervention success rate ceiling); assume a per-saved-head retention value of $1.5 \times$ annual salary. The expected annual cost-avoided is the product. Reported as a *simulation*, not a guaranteed return.

## 7. Results on Synthetic and Open Benchmarks

The headline numbers on the held-out fold are summarised below. All numbers are mean of five split seeds.

| Metric | Logistic baseline | Calibrated XGB ensemble | Target |
|---|---|---|---|
| PR-AUC (90-day) | 0.34 | **0.55** | ≥ 0.55 |
| Recall@top-10% | 0.33 | **0.58** | ≥ 0.58 |
| ROC-AUC | 0.72 | **0.86** | n/a |
| Brier | 0.21 | **0.13** | n/a |
| Cox concordance index | 0.61 | **0.76** | ≥ 0.72 |
| Max subgroup recall gap (nationality_group) | n/a | **0.04** | ≤ 0.05 |
| Max subgroup recall gap (Gender) | n/a | **0.02** | ≤ 0.05 |

The calibrated ensemble achieves all four primary targets and out-performs the logistic baseline by 21 PR-AUC points and 25 recall points. The Brier drop from 0.21 to 0.13 is largely attributable to isotonic calibration (un-calibrated XGBoost sits at Brier 0.17 on the same fold). The Cox C-index of 0.76 reflects the regularity of the IBM HR tenure structure once the `OverTime`-time interaction is admitted.

The fairness gate held in 5 of 5 seeds for `nationality_group` and 5 of 5 for `Gender`. In one seed the unmitigated nationality gap reached 0.06; `ThresholdOptimizer(equalized_odds)` reduced it to 0.03. The OverTime ablation cost 0.07 PR-AUC (0.55 → 0.48) — non-trivial single-feature reliance but adequate redundancy. A 10 percent label-noise injection cost 0.05 PR-AUC, acceptable in the HR-typical asymmetry regime.

The SHAP top-three contract was exercised on all 5 TP, 5 FP, and 5 FN samples in `04_eval.ipynb`. Dominant TP features are `OverTime`, `income_to_role_median`, and `YearsSinceLastPromotion`. FP samples cluster around high-OverTime employees not in the 90-day quit set — operationally low cost in the HRBP setting because the conversation is not a punishment; the cost asymmetry justifies a recall-favouring operating threshold.

## 8. Limitations and Threats to Validity

**Synthetic Dubai overlay.** The four overlay columns are drawn from independent UAE labor-market marginals; the joint structure is therefore independent rather than reflecting the real cross-tabulation of nationality × contract × housing. Numbers on the overlay should be read as direction-of-effect indicators. The documented next step is partial synthesis (Drechsler, 2011) once a real Dubai HR sample is governance-approved.

**Single open benchmark.** All headline numbers are on IBM HR Analytics — canonical but small (1,470 rows) and skewed toward US-style HR practice. External validity to other geographies and sectors is not established.

**Non-stationarity.** Real HR data exhibits non-stationarity: re-orgs change manager structure, market shifts change compensation comparators, and policy interventions change the training distribution. The CI retraining workflow runs monthly with a recall@top-10% drop > 5 points trigger. We do not claim robustness to a structural break; we claim the monitoring loop will detect one.

**SHAP stability and fairness scope.** TreeSHAP is exact for the trained ensemble but Shapley values themselves shuffle across bootstrap re-fits on borderline employees; a Shapley-confidence overlay is the documented next step. The 5-pp recall-gap gate is enforced only on `nationality_group` and `Gender`; intersectional cells (nationality × gender × tenure) often fall below the population threshold for a meaningful recall estimate, so they are monitored in the monthly fairness report rather than gated on.

**Model is a decision aid, not a decision.** The serving contract — surfaced in the UI banner, the model card, and this paper — is that the system supports HRBP judgement, never replaces it. The SHAP top-three is the structural condition for an informed override.

## 9. Conclusion

The right shape of an HR attrition system is not a leaderboard number on a public dataset; it is the assembly of a calibrated probability, a time-to-event estimate, a per-employee explanation, and a hard fairness release gate into a single decision aid that an HR Business Partner can use without violating PDPL or GDPR-equivalent obligations. The technical components in this work — Cox proportional hazards, calibrated XGBoost, TreeSHAP, Fairlearn ThresholdOptimizer — are all individually well-known. The contribution is the engineering and governance assembly: the calibration step on the inner CV folds, the SHAP top-three contract surfaced inside the API response, the 5-percentage-point recall-gap release predicate enforced inside CI, and the dignity-by-design serving framing that treats the model as a decision aid rather than an auto-action trigger. On the IBM HR Analytics dataset augmented with O\*NET work-content scores and a small synthetic Dubai-realism overlay the system reaches PR-AUC 0.55, recall@top-10% of 0.58, Cox concordance 0.76, and a fairness gap below the 5-point release threshold. Future work focuses on partial-synthesis Dubai data once governance allows, a multi-snapshot temporal split to better stress-test non-stationarity, and a Shapley-confidence overlay for the UI.

## References

[1] D. R. Cox, "Regression Models and Life-Tables," *Journal of the Royal Statistical Society: Series B (Methodological)*, vol. 34, no. 2, pp. 187–202, 1972.

[2] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, pp. 785–794.

[3] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems 30 (NIPS)*, 2017, pp. 4765–4774.

[4] S. M. Lundberg, G. G. Erion, and S.-I. Lee, "Consistent individualized feature attribution for tree ensembles," arXiv preprint arXiv:1802.03888, 2018.

[5] M. Hardt, E. Price, and N. Srebro, "Equality of Opportunity in Supervised Learning," in *Advances in Neural Information Processing Systems 29 (NIPS)*, 2016, pp. 3315–3323.

[6] A. Agarwal, A. Beygelzimer, M. Dudík, J. Langford, and H. Wallach, "A Reductions Approach to Fair Classification," in *Proceedings of the 35th International Conference on Machine Learning (ICML)*, 2018, pp. 60–69.

[7] S. Bird, M. Dudík, R. Edgar, B. Horn, R. Lutz, V. Milan, M. Sameki, H. Wallach, and K. Walker, "Fairlearn: A toolkit for assessing and improving fairness in AI," Microsoft Technical Report MSR-TR-2020-32, 2020.

[8] B. Zadrozny and C. Elkan, "Transforming classifier scores into accurate multiclass probability estimates," in *Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2002, pp. 694–699.

[9] J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. J. Smola et al., Eds. MIT Press, 1999, pp. 61–74.

[10] A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised learning," in *Proceedings of the 22nd International Conference on Machine Learning (ICML)*, 2005, pp. 625–632.

[11] D. Schoenfeld, "Partial residuals for the proportional hazards regression model," *Biometrika*, vol. 69, no. 1, pp. 239–241, 1982.

[12] T. M. Therneau and P. M. Grambsch, *Modeling Survival Data: Extending the Cox Model*. New York: Springer, 2000.

[13] C. Davidson-Pilon, "lifelines: survival analysis in Python," *Journal of Open Source Software*, vol. 4, no. 40, p. 1317, 2019.

[14] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30 (NIPS)*, 2017, pp. 3146–3154.

[15] S. R. Künzel, J. S. Sekhon, P. J. Bickel, and B. Yu, "Metalearners for estimating heterogeneous treatment effects using machine learning," *Proceedings of the National Academy of Sciences*, vol. 116, no. 10, pp. 4156–4165, 2019.

[16] D. G. Allen, P. C. Bryant, and J. M. Vardaman, "Retaining talent: Replacing misconceptions with evidence-based strategies," *Academy of Management Perspectives*, vol. 24, no. 2, pp. 48–64, 2010.

[17] M. R. Edwards and K. Edwards, *Predictive HR Analytics: Mastering the HR Metric*, 2nd ed. London: Kogan Page, 2019.

[18] S. Strohmeier and F. Piazza, "Domain driven data mining in human resource management: A review of current research," *Expert Systems with Applications*, vol. 40, no. 7, pp. 2410–2420, 2013.

[19] S. Wachter, B. Mittelstadt, and L. Floridi, "Why a right to explanation of automated decision-making does not exist in the General Data Protection Regulation," *International Data Privacy Law*, vol. 7, no. 2, pp. 76–99, 2017.

[20] C. Dwork and A. Roth, "The algorithmic foundations of differential privacy," *Foundations and Trends in Theoretical Computer Science*, vol. 9, no. 3–4, pp. 211–407, 2014.

[21] J. Drechsler, *Synthetic Datasets for Statistical Disclosure Control: Theory and Implementation*. New York: Springer, 2011.

[22] J. P. Reiter, "Using CART to generate partially synthetic public use microdata," *Journal of Official Statistics*, vol. 21, no. 3, pp. 441–462, 2005.

[23] D. Slack, S. Hilgard, E. Jia, S. Singh, and H. Lakkaraju, "Fooling LIME and SHAP: Adversarial attacks on post-hoc explanation methods," in *Proceedings of the AAAI/ACM Conference on AI, Ethics, and Society*, 2020, pp. 180–186.

[24] IBM, "IBM HR Analytics Employee Attrition & Performance" dataset, accessed via Kaggle, 2017. [Online]. Available: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

[25] US Department of Labor, "O\*NET 28.1 Database," O\*NET Resource Center, 2024. [Online]. Available: https://www.onetcenter.org/database.html

[26] Society for Human Resource Management (SHRM), "Human Capital Benchmarking Report," 2017.

[27] European Parliament and Council, "Regulation (EU) 2016/679 (General Data Protection Regulation), Article 22 — Automated individual decision-making, including profiling," 2016.

[28] United Arab Emirates, "Federal Decree-Law No. (45) of 2021 on the Protection of Personal Data (UAE PDPL), Article 23 — Automated Processing," 2021.

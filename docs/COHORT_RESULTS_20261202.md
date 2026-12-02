# Source data for manuscript tables and figures

These CSV files contain the manuscript’s plotting and table values for the December 2, 2026 cohort evaluation. Files used by more than one panel or table are listed once.

| Manuscript item | CSV | Contents |
|---|---|---|
| Table 2 | [main_benchmark.csv](../results/cohort_evaluation_20261202/main_benchmark.csv) | Mean NMSE and NMAE for each method and dataset. |
| Table 3 | [component_ablations.csv](../results/cohort_evaluation_20261202/figures/component_ablations.csv) | Mean NMSE and NMAE for full PSR and each E2 ablation. |
| Table 4 | [cpu_timing_and_parameters.csv](../results/cohort_evaluation_20261202/cpu_timing_and_parameters.csv) | Parameter counts and median CPU timings. |
| Table C.1 | [complete_paired_baseline_comparisons.csv](../results/cohort_evaluation_20261202/complete_paired_baseline_comparisons.csv) | Paired mean differences and 95% interval endpoints. |
| Figure 2 | [strongest_baseline.csv](../results/cohort_evaluation_20261202/strongest_baseline.csv) | Paired estimates, interval endpoints and error reductions for the strongest NMSE baselines. |
| Figure 3 | [head_adaptation.csv](../results/cohort_evaluation_20261202/figures/head_adaptation.csv) | Mean errors for the original, always-updated and selected heads. |
| Figure 4 and Table C.2 | [historical_dam.csv](../results/cohort_evaluation_20261202/historical_dam.csv) | DAM means, reductions and shares of records with higher error. |
| Figure 5 | [observed_proportions.csv](../results/cohort_evaluation_20261202/figures/observed_proportions.csv) | Mean errors by number of observed samples. |
| Figure 6 | [missing_noise.csv](../results/cohort_evaluation_20261202/figures/missing_noise.csv) | Mean errors by perturbation level. The plot divides each mean by the corresponding unperturbed mean. |
| Figure 7 | [head_budget_sensitivity.csv](../results/cohort_evaluation_20261202/figures/head_budget_sensitivity.csv) | Mean errors by update budget and learning rate. The plot uses the five-update, 0.001 setting as its denominator. |

Figure 1 is a framework schematic. The descriptive tables identify datasets (Table 1), protocol and model settings (Tables A.1–B.2), and the relationship to the earlier conference paper (Table C.3). Their content is given in the manuscript.

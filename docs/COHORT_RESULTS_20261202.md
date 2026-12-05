# Source data for manuscript tables and figures

These eight CSV files contain the source data for the manuscript tables and figures listed below.

| Manuscript item | CSV | Contents |
|---|---|---|
| Table 2 | [main_benchmark.csv](../results/cohort_evaluation_20261202/main_benchmark.csv) | Main benchmark results. Mean NMSE and NMAE for each method and dataset. |
| Table 3 | [component_ablations.csv](../results/cohort_evaluation_20261202/figures/component_ablations.csv) | Mean NMSE and NMAE for Full PSR and the component and encoder variants. |
| Table 4 | [cpu_timing_and_parameters.csv](../results/cohort_evaluation_20261202/cpu_timing_and_parameters.csv) | Parameter counts and median CPU timings. |
| Table C.1 | [complete_paired_baseline_comparisons.csv](../results/cohort_evaluation_20261202/complete_paired_baseline_comparisons.csv) | Paired mean differences and 95% interval endpoints. |
| Figure 2 | [head_adaptation.csv](../results/cohort_evaluation_20261202/figures/head_adaptation.csv) | Mean errors for the original head, the head after the last update, and the selected head. |
| Figure 3 | [historical_dam.csv](../results/cohort_evaluation_20261202/historical_dam.csv) | DAM means, reductions and shares of records with higher error. |
| Figure 4 | [observed_proportions.csv](../results/cohort_evaluation_20261202/figures/observed_proportions.csv) | Mean errors by number of observed samples. The 50% point uses the Full PSR values in Table 3. |
| Figure 5 | [missing_noise.csv](../results/cohort_evaluation_20261202/figures/missing_noise.csv) | Mean errors by perturbation level. The plot divides each mean by the corresponding unperturbed mean in the Full PSR row of Table 3. |

Figure 1 is a framework schematic. The manuscript gives dataset descriptions (Table 1) and the protocol and model settings (Tables A.1–B.2).

# PSR cohort evaluation summaries, 2026-12-02

These aggregate results accompany the December 2, 2026 manuscript revision of **Physiological State Reconstruction: Predicting Clinical Measurement Trajectories**. The tables reproduce the values reported in the manuscript. The figure CSVs contain the means used to draw the quantitative panels.

## Main comparison and historical DAM

| Dataset | Strongest NMSE baseline | PSR NMSE reduction | Historical DAM NMSE reduction |
|---|---|---:|---:|
| Coagulation | FreTS | 29.87% | 12.77% |
| BIDMC | TimeKAN | 26.77% | 4.63% |
| VitalDB | TimeKAN | 30.97% | 9.89% |

The main PSR and output head comparisons use 128 runs with 16 cohorts per dataset and run. All 48 baseline comparisons and 12 output head comparisons meet their respective criteria in all 128 runs. The separate historical DAM evaluation uses 48 cohorts per dataset and run. All six paired bootstrap lower bounds are positive in 128 of 128 runs, and all six bootstrap and paired t-interval lower bounds are positive together in 126 of 128 runs.

## Files

| Manuscript item | Aggregate CSV | Interpretation |
|---|---|---|
| Table 2 | [main_benchmark.csv](../results/cohort_evaluation_20261202/main_benchmark.csv) | Means for the eight reference baselines and the selected PSR head. |
| Table 3 and Section 5.2 | [strongest_baseline.csv](../results/cohort_evaluation_20261202/strongest_baseline.csv) | Strongest NMSE baseline for each dataset. The NMAE reduction uses that same baseline. |
| Table 4 | [historical_dam.csv](../results/cohort_evaluation_20261202/historical_dam.csv) | Mean errors with and without DAM. Higher-error percentages are aggregate proportions of scored records. |
| Table 5 | [cpu_timing_and_parameters.csv](../results/cohort_evaluation_20261202/cpu_timing_and_parameters.csv) | CPU seconds and parameter counts. Times are medians over the run-level timing summaries. |
| Table C.1 | [complete_paired_baseline_comparisons.csv](../results/cohort_evaluation_20261202/complete_paired_baseline_comparisons.csv) | All 48 combinations of dataset, baseline and metric. |
| Sections 5.2 and 5.4 | [run_criteria.csv](../results/cohort_evaluation_20261202/run_criteria.csv) | Counts of runs satisfying each criterion. |
| Figure 2 | [component_ablations.csv](../results/cohort_evaluation_20261202/figures/component_ablations.csv) | Divide each E2 mean by the full PSR mean in its dataset and metric and express the increase as a percentage. |
| Figure 3 | [head_adaptation.csv](../results/cohort_evaluation_20261202/figures/head_adaptation.csv) | Mean errors for the original, updated, and selected heads. |
| Figure 4 | [observed_proportions.csv](../results/cohort_evaluation_20261202/figures/observed_proportions.csv) | Mean errors at each observed length. |
| Figure 5 | [missing_noise.csv](../results/cohort_evaluation_20261202/figures/missing_noise.csv) | Divide each error by its unperturbed mean in the same dataset and metric. |
| Figure 6 | [head_budget_sensitivity.csv](../results/cohort_evaluation_20261202/figures/head_budget_sensitivity.csv) | Divide each error by its mean at five updates and a learning rate of 0.001. |

A positive paired difference favors PSR. Interval spans in Tables 3 and C.1 give the smallest lower bound and largest upper bound of the run-wise paired 95% intervals. Holm-adjusted p values in those tables are maxima across the runs. The manuscript computes the relative reductions from unrounded errors.

This update contains table- and figure-level summaries. The existing [reference benchmark and implementation materials](../README.md#data-and-experimental-materials) retain their original scope. Physiological recordings are available through the [original data providers](DATA_SOURCES.md).

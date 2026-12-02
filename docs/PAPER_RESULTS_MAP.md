# Manuscript figures and tables

For the December 2, 2026 revision, see the [cohort evaluation summaries](COHORT_RESULTS_20261202.md).

The table below maps the archived manuscript version prepared on 2026-11-27. Paths below are relative to this repository.

| Item | Supporting files |
|---|---|
| Figure 1, framework | `core/`; `docs/METHOD_ALIGNMENT.md` (schematic, no score data) |
| Table 1, datasets | `protocol/dataset_membership.json`; paired membership files |
| Table 2, main comparison | `results/main_record_scores.csv`; `main_fold_scores.csv` |
| Table 3, paired strongest-baseline comparison | `results/main_statistics_eight_comparators.json`; main record scores |
| Figure 2, component and encoder comparisons | `results/additional_saved_summaries.json`: `component_summary` |
| Figure 3, output-head updates and selection | Same file, `component_summary`: `full`, `no_adapt`, `no_guard` |
| Table 4, historical DAM | `results/paired_record_scores.csv`; `paired_dam_summary.json` |
| Figure 4, observed proportions | `results/additional_saved_summaries.json`: `observation_summary` |
| Figure 5, missingness and noise | `results/perturbation_record_errors.json`; additional summaries: `perturbation_summary` |
| Figure 6, head budget and rate sensitivity | `results/additional_saved_summaries.json`: `head_budget_summary`; `sensitivity_record_errors.json` |
| Table 5, computational cost | `results/additional_saved_summaries.json`: `cost_summary` |
| Table A.1, valid ranges | `protocol/channel_bounds.json` |
| Table A.2, historical record roles | `protocol/paired_monitoring_membership.json` |
| Table B.1, network settings | `configs/core_defaults.json`; `core/` |
| Table B.2, historical DAM settings | `core/support_api/`; `configs/core_defaults.json` |
| Table C.1, complete paired statistics | `results/main_statistics_eight_comparators.json` |
| Table C.2, conference relationship | `metadata/conference_relationship.json`; `docs/METHOD_ALIGNMENT.md` |

In `paired_record_scores.csv`, `PSR_NMSE` and `PSR_NMAE` name the **with-DAM** columns of that separate experiment. They do not refer to the main-benchmark cohort. Saved component fields `no_adapt` and `no_guard` correspond to the original head and updates without selection. Confidence intervals and tests are supplied as saved statistics; the aggregation script checks means but does not rerun their resampling.

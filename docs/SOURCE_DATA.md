# Source data for Physiological State Reconstruction

These eight CSVs match the source data bundled with the manuscript containing Appendix D.

The five-fold benchmark scores each record once, in its held-out test fold. The coagulation partitions are at the curve level. A paired difference is the baseline error minus the PSR error. In the comparison files, Positive, Negative and Zero count records with differences of the indicated sign. The interval columns give the 2.5th and 97.5th percentiles from 2,000 resamples of the paired record errors with models and folds held fixed.

| Item | File | Contents |
| --- | --- | --- |
| Table 2 | [`table2_five_fold_means.csv`](../results/five_fold/table2_five_fold_means.csv) | Record counts and mean test errors across the five folds |
| Table C.1 | [`table_C1_five_fold_pairs.csv`](../results/five_fold/table_C1_five_fold_pairs.csv) | Paired mean differences and intervals for the eight trained baselines |
| Section 5.2, constant forecast | [`prefix_mean_64_five_fold.csv`](../results/five_fold/prefix_mean_64_five_fold.csv) | Means and paired comparisons on the same test records for the forecast based on the last 64 observed positions |
| Figure 2 | [`figure2_head_comparison.csv`](../results/five_fold/figure2_head_comparison.csv) | Mean test errors using the original head, the last update with a finite loss, or the head selected on later observations |
| Figure 3 | [`figure3_coagulation_DAM.csv`](../results/five_fold/figure3_coagulation_DAM.csv) | Errors from the saved forecasts with and without historical correction for the same 12 coagulation curves. Record indices identify rows within this set |
| Table D.1 and Figures D.1–D.2 | [`appendix_d_semi_synthetic_scenarios.csv`](../results/five_fold/appendix_d_semi_synthetic_scenarios.csv) | Generated mean errors over 128 draws from fixed record-level error summaries. The obs128 condition gives Table D.1's reference row and the error at 50% observed in Figure D.1. Figure D.2 divides each perturbed mean error by its corresponding reference_mean |
| Section 5.4 | [`section5_4_validation_settings.csv`](../results/five_fold/section5_4_validation_settings.csv) | Errors on validation records by maximum head-update steps and learning rate |
| Table 3 | [`table3_five_fold_cpu.csv`](../results/five_fold/table3_five_fold_cpu.csv) | Measured CPU times in seconds and milliseconds, plus trainable parameter counts. Each reported time is the median of the five within-fold medians |

For the paired files, Mean delta is the mean of the record-level differences. In the Table C.1 CSV, the Wilcoxon p, Holm p and Rank biserial columns contain the signed-rank test p-value, its Holm-adjusted value and the rank-biserial effect size. The manuscript uses the mean differences and bootstrap intervals. In the timing file, Peak RSS is peak resident memory and Increment is the increase from the starting resident memory, both in bytes or MiB. The three timing operations are prediction with updates and selection on one record, prediction with the original head on one record, and one training update on a batch of 32.

Appendix D compares generated error scores. The component, observation-length and input-perturbation settings modify the scale or variability of the scores, using the same reference error summaries. The appendix describes the simulation and the reference used for each figure.

The LaTeX submission bundle includes the plotting script for Figures 2–3 and the plot PDFs for Figures D.1–D.2.

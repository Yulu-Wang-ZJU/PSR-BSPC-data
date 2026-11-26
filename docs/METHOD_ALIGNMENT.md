# Method and implementation correspondence

| Current manuscript operation | Implementation |
|---|---|
| Recent mean over 64 samples, latest 50 samples, spectral orders 0–3, four statistics windows | `psr_features.features` |
| Feature dimension 5+17C, 64-dimensional encoder, four attention heads | `psr_core.batch`, `hla.py`, `architecture.psr_model` |
| Eight coefficients per channel; full-interval interpolation | `architecture.psr_model`, `psr_features.basis`, `psr_core.neural` |
| Prefix boundary floor(0.8T), prescribed earlier cuts | `psr_core.adapt_predict` |
| Five output-head gradient-descent steps, rate 0.001, gradient norm cap 1 | `psr_core.PARAMS`, `adapt_predict` |
| Later-prefix selection, original head as candidate, head restoration | `adapt_predict` |
| Scaled smoothed absolute/squared loss and Adam main training | `psr_core.point_loss`, `benchmark_trainer.trainer` |
| Single-channel pooled correction, 80-step template fit, ridge scalar readout | `support_api/single_channel.py`, `single_fit.py`, `fit.py` |
| Reference-conditioned PCA, signed rates, 100-step proposals and projected constraints | `support_api/key_core.py`, `conditioning.py`, `rule.py`, `fit.py`, `common.project` |

The conference predictor forecast successive windows recursively. The current main predictor jointly produces trajectory coefficients and adapts its output head. Historical DAM retains separate predictors and record assignments, including the affine final layer in the single-channel historical route. The public examples preserve that distinction.

## Packaging changes

The retained source package contained unused historical experiment functions. This release selects the functions used by the current routes, retains their computational definitions, adds minimal callers, and omits the unused convolutional KAN layer exports. Single-channel template fitting is extracted from its original implementation. The old model-summary print is omitted, and the model source metadata points to its public relative path. `metadata/core_source_map.json` records the source hashes and function selections. No experimental result values were changed.

## Training configuration records

`configs/selected_training_configurations.json` contains 135 selected fits (nine methods × three datasets × five folds). These archived records contain candidate rates 0.0003 and 0.001. The manuscript reports the four-rate search {0.0001, 0.0003, 0.001, 0.003}, including the additional candidates confirmed by the authors. Those additional per-trial logs are not part of the archived selected-fit file; the file is retained unchanged. The selected rates remain 0.0003 or 0.001. Core algorithm defaults are separate from these per-run records.

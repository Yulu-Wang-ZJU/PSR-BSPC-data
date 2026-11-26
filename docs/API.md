# Core API

## Main PSR predictor

- `core.architecture.psr_model(channels, seed)` builds the residual convolutions, LSTM, attention, pooled KAN mapping and KAN coefficient head.
- `core.psr_core.batch(records, mean, scale, training)` accepts records with `values` and Boolean `mask` of shape `(256, C)`, and `cut`, `id`, `group` fields. Training creates the retained prefix tasks. The returned `y` is relative to the recent mean; the benchmark trainer expects absolute normalized targets, so add `anchor[:, None, :]` before training, as in `examples/common.py`.
- Standardize feature arrays with training feature statistics. `examples/common.py` demonstrates fitting these statistics and training loss scales using only training records.
- `core.benchmark_trainer.trainer(model, 'PSR', learning_rate, loss_scale)` returns one minibatch optimization step. Main training uses Adam; prefix head adaptation uses gradient descent.
- `core.psr_core.adapt_predict(prefix, mask, total, sc, tf, head, forward, encode)` accepts **only observed values**. For the main setting `prefix.shape=(128,C)` and `total=256`; outputs are `(prediction, original_prediction, info)`, with each prediction of shape `(128,C)` in normalized coordinates. Convert to original units with `prediction * sc['scale'] + sc['mean']`.
- `sc` contains channel `mean`, `scale`, training `feature_mean`, `feature_scale`, two `loss_scale` values and normalized channel clipping bounds `lo`, `hi`. Example bounds are deliberately broad for synthetic signals; real studies use the protocol bounds.

The output head produces eight coefficients per channel. Predictions are interpolated over the entire future interval, then the recent valid mean is restored and the result clipped. Adaptation fits on earlier-prefix tasks, selects on later observations within the same prefix, forecasts from the full prefix, and restores the original head. The encoder and its parameters are unchanged during adaptation. There is no loop that feeds predicted windows back as observations.

## Historical DAM

Historical DAM is evaluated separately from the main benchmark. Its completed records may contain their observed outcomes; the current query outcome is not used to fit its correction.

**Single channel:** `single_channel.condition` builds historical deviations and scales; `single_fit.fit` optimizes the two 64-dimensional correction vectors for 80 Adam steps; `single_channel.label` selects historical scalar targets; `fit.fit_single_readout` fits the 65-parameter ridge readout. Clip its predicted scalar to [-1,1] before `single_channel.predict_np`. This route adjusts the pooled representation **before KAN and an affine output layer**, as described in the manuscript. It is not the main benchmark's KAN output-head adaptation. The example uses separate synthetic historical records and a query and checks agreement between the NumPy tail and TensorFlow layers at zero correction.

**Multiple channels:** `key_core.relation_features` computes channel relations; `fit_w` fits the shared four-parameter trial correction on reference records. `key_features`, `fit_scales`, and `scale_keys` build and standardize 76 features per channel. `conditioning.geometry` fits PCA on reference records; `conditioning.features` appends the intercept. `common.design`, `rule.build_episode`, and `fit.fit_rule` build group-separated gradient directions and fit signed rates. `rule.predict` applies the final coefficient correction. Supply raw, unclipped base forecasts to these functions. Zero correction returns the clipped base forecast.

`examples/historical_dam.py` demonstrates both paths. It additionally tests the constrained zero fallback and a controlled unconstrained descent case. Synthetic demonstration sizes are independent of the paper's final cohorts. The paper uses 96 and 384 rate parameters for BIDMC and VitalDB; the demo uses 96.

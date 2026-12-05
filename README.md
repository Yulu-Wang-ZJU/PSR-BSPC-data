# Physiological State Reconstruction (PSR)

Core implementation for *Physiological State Reconstruction: Predicting Clinical Measurement Trajectories*. The [manuscript source-data index](docs/SOURCE_DATA.md) links the current submission's tables, figures, and comparisons to their CSVs.

## Install

Use Python 3.12 and install the core dependencies from the repository root.

```bash
python -m pip install -r requirements-core.txt
```

## Core entry points

- `core.architecture.psr_model(channels, seed)` assembles the encoder and the KAN coefficient head. `core.psr_core.batch` prepares features, masks and basis values. `core.benchmark_trainer.trainer(model, 'PSR', learning_rate, loss_scale)` returns the PSR minibatch update. In training arrays, add the returned recent mean (`anchor[:, None, :]`) to `y` and standardize `x` using training feature statistics.
- `core.psr_core.adapt_predict(prefix, mask, total, sc, tf, head, forward, encode)` takes only observed values and their Boolean mask, both shaped `(observed_samples, channels)`. Supply the requested total length and the model components returned by `psr_model`. The `sc` dictionary contains channel `mean` and `scale`, training `feature_mean` and `feature_scale`, two `loss_scale` values, and normalized clipping bounds `lo` and `hi`. It returns selected-head and original-head predictions in normalized coordinates plus selection diagnostics. Multiply by `sc['scale']` and add `sc['mean']` to recover the original units. The head is restored after each record.
- `core.support_api.single_channel`, `single_fit` and `fit` implement the single-channel historical correction. `core.support_api.key_core`, `conditioning`, `rule` and `fit` implement the multichannel correction.

Source recordings are available from the [coagulation study](https://github.com/SYBORGS-Lab/Viscoelastic-Clot-Model), [PhysioNet BIDMC dataset](https://physionet.org/content/bidmc/1.0.0/) and [VitalDB](https://vitaldb.net/dataset/). See [Third-party notices](THIRD_PARTY_NOTICES.md) for the bundled DenseKAN attribution and license.

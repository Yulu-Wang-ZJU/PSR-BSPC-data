# Physiological State Reconstruction

Core implementation and experimental materials for **Physiological State Reconstruction: Predicting Clinical Measurement Trajectories**.

We predict the complete future segment through eight coefficients per channel. We adapt the output head using forecasting tasks inside the observed segment, select the original or updated head, and restore its parameters before processing another record. Historical DAM provides a separate route for fitting corrections from completed records.

## Install

Use Python 3.12 and a virtual environment. From the repository root:

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-core.txt
```

The core uses NumPy, SciPy, TensorFlow and Keras. The retained DenseKAN dependency is included with its upstream license. The examples run on CPU. The tested platform and versions are recorded in `docs/VALIDATION.md`.

## Run the examples

```sh
python -m examples.forecast --channels 1
python -m examples.forecast --channels 4
python -m examples.historical_dam
```

These are **synthetic API examples**, not experiments from the paper. The forecasting examples perform three training updates, forecast 128 future samples, and exercise five head-adaptation steps. They check parameter restoration, selection, and the absence of future targets from adaptation. The DAM example exercises single-channel and multichannel fitting and prediction with separate reference, fitting and query arrays. See [the API guide](docs/API.md) for shapes, normalization and the two historical routes.

## Recompute result summaries

```sh
python -m scripts.summarize_results
```

This command requires only the Python standard library. It checks file integrity, record membership, fold aggregates, 48 paired-comparison means and 135 selected configurations. It writes `outputs/result_summary.json`, including the main benchmark, historical DAM results and saved supplementary summaries. It aggregates **saved record scores**; it does not regenerate forecasts or rerun bootstrap intervals.

## Repository contents

| Directory | Contents |
|---|---|
| `core/` | Features, encoder, full-trajectory output, head adaptation and historical DAM |
| `examples/` | Minimal synthetic training, prediction and DAM examples |
| `protocol/` | Cohort membership, folds, source indices and preprocessing rules |
| `configs/` | Selected training configurations, core defaults and recorded environment |
| `results/` | Per-record scores, statistics and supplementary summaries |
| `scripts/` | Result aggregation and integrity checks |
| `metadata/` | File origins and release manifest |
| `docs/` | Data sources, API, method correspondence and paper-result mapping |

## Data and experimental materials

The current experiment files describe 44 coagulation curves, 51 BIDMC recordings and 1,493 VitalDB cases in the main benchmark. The separate paired DAM evaluation contains 12, 12 and 64 records. Source CSV/JSON files are retained without numerical changes. `metadata/source_files.json` records their original hashes.

Obtain physiological recordings from the [original data providers](docs/DATA_SOURCES.md). This repository includes study-generated scores, memberships and configurations, not raw recordings, trained checkpoints, full forecast arrays or fitted states for the final paired experiment. Package-local adaptation-validation IDs have no supplied mapping to the original records. The examples demonstrate computation; exact replay of the final paper forecasts requires the corresponding trained states and inputs. These materials are distinct from the complete historical experiment environment.

For the mapping from manuscript figures and tables to files, see [PAPER_RESULTS_MAP.md](docs/PAPER_RESULTS_MAP.md). For the relationship to the conference implementation and the selected-fit learning-rate records, see [METHOD_ALIGNMENT.md](docs/METHOD_ALIGNMENT.md).

## Citation and third-party components

The journal manuscript is an extension of the authors' [AAAI 2026 article](https://doi.org/10.1609/aaai.v40i31.39882). Cite the journal article when publication details become available; no journal acceptance is implied by this repository.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the retained tfkan dependency and dataset terms.

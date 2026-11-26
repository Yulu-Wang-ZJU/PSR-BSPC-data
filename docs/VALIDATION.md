# Release checks

Checked on 2026-11-27 using Windows CPU, Python 3.12.3, NumPy 1.26.4, SciPy 1.17.1, TensorFlow 2.19.0 and Keras 3.9.2.

| Check | Result |
|---|---|
| Synthetic one-channel forecast, training step and head adaptation | Passed |
| Synthetic four-channel forecast, training step and head adaptation | Passed |
| Selected head updates, original-head fallback and parameter restoration | Passed |
| Encoder parameters unchanged during adaptation; future-target mutation has no effect | Passed |
| Single-channel historical correction, 80 template steps and ridge readout | Passed |
| Multichannel historical correction, reference fitting, PCA and signed rates | Passed |
| Constraint feasibility, zero correction, controlled accepted update and gradient check | Passed |
| Main record memberships, 135 fold rows, 48 comparison means and 135 selected fits | Passed |
| Historical DAM aggregates and component full-model scores | Passed |
| Retained source definitions | 62 identical ASTs; two non-numerical packaging edits |
| DenseKAN attribution | Constructor, build and call match upstream tfkan; MIT notice included |

The detailed outputs are in `metadata/validation.json`. These checks exercise the released core computations and aggregate the supplied result records. They do not retrain the paper's predictors or regenerate its final forecast arrays. The retained HLA constructor emits a Keras warning about its build method; its variables are created by the subsequent forward call. The forecast and gradient checks above passed with this retained implementation.

Verify release files with:

```sh
python -m scripts.verify_files
python -m scripts.summarize_results
```

`metadata/SHA256.json` covers the published files except itself. Git attributes preserve their bytes across platforms. The manifest does not cover ignored local example outputs.

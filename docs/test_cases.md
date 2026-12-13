# Test cases (Review 2)

| ID | Module | Input | Expected | Type |
|---|---|---|---|---|
| TC-01 | Preprocess normalise | Constant column | Finite z-scores (std guarded) | Unit |
| TC-02 | Modality mask | mask wildlife=0 | wildlife features zeroed | Unit |
| TC-03 | Metrics | Balanced synthetic labels/probs | Metrics in [0,1] or NaN if single class | Unit |
| TC-04 | ECE | Perfect calibration toy | ECE near 0 | Unit |
| TC-05 | Inference schema | `--demo` | JSON with `risk_scores` length = n_samples | Integration |
| TC-06 | Forecaster forward | Demo batch tensors | Logits shape `(B,)` | Unit |
| TC-07 | Config load | `default.yaml` | Required keys present | Unit |

Automated coverage: `tests/`. Run `pytest -q`.

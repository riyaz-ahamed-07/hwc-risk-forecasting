# Test cases

`python3 -m pytest -q` on 13 December 2026: **27 passed** in 3.66 seconds. TC-01–TC-20 are the original pipeline. TC-22–TC-28 are HALO-Net. There is no TC-21.

| ID | Description | Input | Expected | Actual | Status |
|---|---|---|---|---|---|
| TC-01 | Constant-column z-score stays finite | 10×3 matrix of ones | All values finite | All values finite | PASS |
| TC-02 | Missing-modality mask zeros wildlife | Mask column 0 = 0, other features = 1 | Wildlife block is 0; environment stays 1 | Wildlife all 0; environment all 1 | PASS |
| TC-03 | Binary metrics stay in range | 6 labels and probabilities | F1, precision, recall, ROC-AUC, PR-AUC in [0, 1] | All five in [0, 1] | PASS |
| TC-04 | ECE on a perfect toy | Probabilities equal labels | ECE near 0 | ECE < 1e-6 | PASS |
| TC-05 | Demo inference schema | `predict_demo()` on Gaussian noise | `risk_scores` length equals `n_samples`, each in [0, 1] | Schema matched | PASS |
| TC-06 | Forecaster output shape | Batch of 5, four modalities | Logits shape `(5,)` | Shape `(5,)` | PASS |
| TC-07 | Config keys used by the experiment | `default.yaml` | `labels.source`, `window.gap_weeks`, at least 5 seeds | All present; 5 seeds | PASS |
| TC-08 | Lag features exclude the target week | Counts 1..7, lookback 4 | At the first supervised week, lag1 is 4 and roll4 is 10; no `tw_` column in the model table | lag1 = 4, roll4 = 10, no `tw_` columns | PASS |
| TC-09 | Simulator uses the target week, features do not | Two series identical except target-week count 0 vs 10 | Feature rows equal; simulator probabilities differ | Features matched; probabilities differed | PASS |
| TC-10 | Temporal gap and disjoint geographic cells | 40 Mondays, 4 cells, gap 4 weeks, 25% cell hold-out | Validation and test start at least 28 days after the previous block; train cells and geographic-test cells are disjoint | Gaps held; cell sets disjoint | PASS |
| TC-11 | Scaler and imputer fit on train only | Train values 0,0,0,4; test value 10 | Stored mean is 1, not the pooled mean; imputed NaN becomes the train median 2 | Mean was 1; imputed value was 2; test z-score was not 0 | PASS |
| TC-12 | ECE matches a hand calculation | Labels `[0,1,1,1]`, probabilities `[0.1,0.1,0.9,0.9]`, 2 bins | `0.5*abs(0.5-0.1)+0.5*abs(1-0.9) = 0.25` | ECE = 0.25 | PASS |
| TC-13 | Temperature scaling on a sharp toy | Logits too sharp for the generating probability; fit on the first half, score the second | Hold-out NLL falls | Hold-out NLL fell | PASS |
| TC-14 | Alert ranking | Labels `[1,0,1,0]`, scores `[0.2,0.9,0.8,0.1]` | Precision@2 = 0.5, recall@2 = 0.5, precision@3 = 2/3, recall@3 = 1 | Those four values | PASS |
| TC-15 | Mask-aware fusion | Wildlife mask column 0 | Gated wildlife embedding is 0 and logits change | Embedding was 0; logits differed | PASS |
| TC-16 | Training learns a separable toy | Label is 1 when x0 + x1 > 0 | BCE on the training rows falls by more than 0.05 | Loss fell by more than 0.05 | PASS |
| TC-17 | Real incident CSV | One point inside cell `c00_00` on 2020-01-08, one point outside the grid | That cell-week is 1, the next week is 0, one point unmatched | Labels `[1, 0]`, unmatched = 1 | PASS |
| TC-18 | Label source switch | `source: real` with no path | Raises `ValueError` | Raised `ValueError` | PASS |
| TC-19 | Epoch budget is not capped | `default.yaml` `train.epochs` | Resolved epochs equal the config value and are at least 20; an override of 11 stays 11 | Config epochs kept; override 11 | PASS |
| TC-20 | README quotes the run | Committed `metrics_summary.csv` and `label_rule.txt` | README contains the synthetic-label paragraph, 13216 rows, 32 cells, and the formatted temporal ROC-AUC strings | Those strings were present | PASS |
| TC-22 | Synthetic reporting cannot create an event | Tiny 3-cell simulator, report rate 0.6 | No row has y=1 and z=0; the feature table is marked SIMULATED and has no `eta` column | Assertion held | PASS |
| TC-23 | Reporting covariates stay out of the risk head | Two report vectors, same other inputs | `psi` identical and `rho` different | Assertion held | PASS |
| TC-24 | A missing-modality mask is not a zero fill | Mask 0 versus an actual zero vector with mask 1 | Risk heads differ | Assertion held | PASS |
| TC-25 | Conformal threshold and dispatch budget | 8 scores, alpha 0.34, k=2 | Calibration miss rate ≤ 0.34 and exactly 2 dispatches | Assertion held | PASS |
| TC-26 | Finite-sample miss bound | 10 positives, alpha 0.20 | CRC threshold is at most the raw-rate threshold, and the bound at the CRC threshold is ≤ 0.20 while the raw threshold's bound is above 0.20 | Assertion held | PASS |
| TC-27 | CRC bound on the calibration scores | 8 scores, alpha 0.34 | `(1 + misses) / (positives + 1)` at the chosen threshold is ≤ 0.34 | Assertion held | PASS |
| TC-28 | Constant uncertainty does not erase no-alert | Scores `[0.9, 0.8, 0.1, 0.05]`, all-zero uncertainty, tau 0.2, k=1 | The two scores below 0.2 stay no-alert | Assertion held | PASS |
| TC-29 | Rich history ignores the current label | Flip `y` on the last toy row | History columns on that row stay the same | Assertion held | PASS |
| TC-30 | HALO-Net v2 residual starts at zero | Random features and a nonzero anchor logit | Residual is 0 and the output equals the anchor | Assertion held | PASS |
| TC-31 | Residual gate stays off when monitor ranking falls | Anchor ranks the toy labels; residual reverses that ranking | Chosen gate is 0 | Assertion held | PASS |

Pytest names, in order: `test_normalise_constant_column_finite`, `test_modality_mask_zeros_wildlife`, `test_binary_metrics_range`, `test_ece_perfectly_calibrated_toy`, `test_predict_demo_schema`, `test_forecaster_forward_shape`, `test_config_has_required_keys`, `test_lag_features_exclude_the_target_week`, `test_label_changes_when_only_the_target_week_changes`, `test_temporal_gap_and_geographic_disjointness`, `test_scaler_and_imputer_use_train_only`, `test_ece_matches_hand_computed_value`, `test_temperature_scaling_reduces_nll_on_miscalibrated_logits`, `test_alert_ranking_precision_at_k`, `test_mask_zeros_missing_modality_embedding`, `test_training_reduces_loss_on_a_learnable_problem`, `test_real_incident_labels_follow_the_grid`, `test_label_source_switch_requires_a_path_for_real_records`, `test_configured_epochs_are_not_capped`, `test_readme_quotes_synthetic_rule_and_measured_auc`.

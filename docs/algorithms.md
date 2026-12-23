# Algorithms

Labels in the Western Ghats benchmark are **synthetic**. The Mudumalai and Dudhwa runs use **real incident** labels. Feature construction is the same either way.

## A1 — Cell-week panel

**Unit.** One row is a 0.5° grid cell (or the case-study cell size) and a Monday–Sunday week `t`. The forecast, issued at the start of week `t`, asks whether a conflict indicator occurs during that 7-day week.

**Inputs available to the model (weeks before `t` only).**

1. Wildlife: for each species, the count in week `t-1` and the sum over weeks `t-4..t-1`. Counts come from GBIF occurrences with coordinates and a full calendar date.
2. Environment: NASA POWER daily `T2M`, `PRECTOTCORR`, `RH2M`, `WS2M` aggregated to weeks, then lagged the same way. Sine and cosine of the target week's ISO week are included because the calendar is known when the forecast is issued.
3. Spatial: cell-centre latitude and longitude, Copernicus DEM elevation via the Open-Meteo elevation API, and distance to the nearest Natural Earth 1:50m populated place.
4. Historical: the label in week `t-1`, the mean label over `t-4..t-1`, and weeks since the previous positive label (capped). These are past outcomes, not the label being forecast.

Target-week wildlife counts, target-week rainfall, and the monsoon indicator are **not** model features. They are used only by the synthetic label simulator, and they are stored in `target_window_audit.csv` so the rule can be checked.

**Real labels.** `labels.source: real` rasterises an incident CSV onto the same cells and weeks (`latitude`, `longitude`, `date`, or pre-aggregated `cell_id` + `week_start`). A cell-week is positive if any incident falls in it. Zeros mean no recorded incident in a cell that had at least one incident during the study, not a survey of unmonitored land.

## A2 — Splits, preprocessing, training

1. Sort the distinct Mondays. Hold out the last `test_fraction` as the test period, then skip `gap_weeks`, then hold out `val_fraction` as validation, then skip `gap_weeks`. Earlier weeks are training. The gap is 4 weeks on every run in this repository, which keeps a training label week out of a later split's 4-week feature window.
2. Hold out a fraction of whole `cell_id`s (`geo_holdout_fraction`). Those cells are never fit. They are scored only on the test weeks (`test_geographic`). Other cells on the test weeks are `test_temporal`.
3. Fit the median imputer and the z-score scaler on the training matrix only.
4. Fit, for each of 5 seeds: logistic regression; histogram gradient boosting; wildlife-only, environment-only, and spatial/history MLPs; and the mask-aware multimodal MLP. The multimodal net drops modalities per sample during training and concatenates the mask so a missing sensor is not the same as a zero reading.
5. The epoch budget is `train.epochs` (early stopping can finish sooner). It is not silently capped.

## A3 — Calibration, ablation, alerts

1. Fit a single temperature on **validation** logits (or validation log-odds for the linear models) by minimising negative log-likelihood. Apply it to test probabilities.
2. The deep ensemble is the mean of the five temperature-scaled multimodal probabilities. Uncertainty is the standard deviation across those five probabilities. MC dropout is an additional temporal-test predictor (dropout on, modality dropout off).
3. Missing-modality ablation zeros one modality mask at test time and retunes the F1 threshold on the ablated validation predictions. The temperature stays the one fit on complete validation inputs.
4. Alert ranking sorts the temporal test by ensemble probability. Precision@k and recall@k use budgets in the config. Rows at or above the configured uncertainty quantile are flagged; precision@k is recomputed after those rows are removed from the queue.
5. Metrics: ROC-AUC, PR-AUC, F1, precision, recall (F1 threshold chosen on validation), ECE, Brier, NLL. Report mean ± standard deviation across seeds.

## A4 — Synthetic label rule

For the simulated source only:

```
human = exp(-distance_km / human_distance_scale_km)
eta = intercept
    + coef_log_wildlife * log(1 + wildlife_count_t)
    + coef_rainfall_per_50mm * (rain_mm_t / 50)
    + coef_monsoon * 1{month(t) in June–October}
    + coef_human * human
    + coef_interaction * log(1 + wildlife_count_t) * human
    + Normal(0, noise_std)
y ~ Bernoulli(sigmoid(eta))
```

`wildlife_count_t` and `rain_mm_t` are week-`t` quantities. The exact coefficients are in `experiments/configurations/default.yaml` and are repeated by `data/processed/main/label_rule.txt` after a build. This is not a record of observed conflict.

## A5 - HALO-Net v2 residual score

HALO-Net v2 does not replace the original HALO-Net. The original network remains a baseline.

1. Fit logistic regression on the training rows of the shared tree matrix. Optionally fit LightGBM with the already chosen tree hyperparameters. Choose logistic, LightGBM, or the mean of those two logits by monitor ROC-AUC.
2. Train a residual MLP on minibatches of the training rows. The last layer starts at zero, so the initial score equals the anchor logit. Early stopping uses monitor BCE.
3. Average residual members from different seeds. Choose a gate in `{0, 0.25, 0.5, 0.75, 1}` on monitor ROC-AUC. Gate 0 keeps the anchor.
4. Fit temperature on monitor logits only. Test labels are not used for the anchor choice, the gate, or the temperature.
5. Extra history columns use labels from weeks before `t` only.

# Algorithms

## A1 — Multimodal alignment

**Input:** modality tables with timestamp + coordinates.  
**Output:** aligned sample windows `(x_w, x_e, x_s, x_h, y)`.

1. For each candidate location–time window of length `T` hours and radius `R` km:
2. Aggregate wildlife features (counts, species indicators).
3. Aggregate environmental stats (mean/max temp, rainfall).
4. Attach static spatial attributes.
5. Attach historical event density features.
6. Label `y = 1` if a conflict event occurs in the forecast horizon, else `0`.

## A2 — Training with modality dropout

1. Encode each available modality.
2. With probability `p`, zero a modality embedding (simulate sensor/camera failure).
3. Fuse embeddings → risk logit.
4. Minimise `BCEWithLogitsLoss`.
5. Optionally fit temperature scaling on a validation split for calibration.

## A3 — Evaluation under missing modalities

For each ablation mask in the experiment config:

1. Apply mask at inference.
2. Compute ROC–AUC, PR–AUC, F1, Precision, Recall, ECE.
3. Compare against full-input baseline.

# HWC Risk Forecasting

**Uncertainty-Calibrated Multimodal Forecasting of Human–Wildlife Conflict Risk Using IoT and Environmental Data**

| Field | Value |
|---|---|
| Course | 19AI701 Mini Project (ODD 26–27) |
| Review | Review 2 |
| Team | TEAMNO036 |
| Register No. | 212224240092 |
| Student | Mohamed Riyaz Ahamed |
| Members | Mohamed Riyaz Ahamed; Joel Masilamani A; Abdul Rasak N |
| Mentor | Dr. Arun Pradeep, Associate Professor |
| Institution | Saveetha Engineering College (AIML) |

The headline benchmark uses **synthetic conflict labels**. They are simulated from real wildlife and weather records. They are not observed human–wildlife conflict incidents. A separate, smaller section below evaluates the same code on real raid and attack coordinates.

---

## 1. Problem

Human–wildlife conflict happens when people and wild animals meet in ways that damage crops, property, safety, or conservation. Many monitoring systems detect an animal that is already present. This project asks a different question: at the start of a week, for a grid cell, what is the probability of a conflict indicator during that week, and how reliable is that probability?

The forecast unit is a **grid cell × Monday–Sunday week**. Features use only information available before that week. The label is the conflict indicator **during** the week.

There is no open, recent, region-wide Indian dataset of conflict incidents with both a point location and a calendar day. The Western Ghats numbers in this README are therefore a **synthetic-label** benchmark. Real GPS incidents are used only in the case studies.

## 2. Architecture

```mermaid
flowchart TD
  gbif[GBIF occurrences] --> panel[Cell-week panel]
  power[NASA POWER weather] --> panel
  dem[Copernicus DEM via Open-Meteo] --> panel
  places[Natural Earth populated places] --> panel
  panel --> lags[Lagged features from before week t]
  panel --> labels[Label source]
  labels -->|simulated rule| y[Indicator for week t]
  labels -->|real incident CSV| y
  lags --> prep[Imputer and scaler fit on train only]
  y --> prep
  prep --> temporal[Temporal split with a 4-week gap]
  prep --> geo[Hold-out of whole cells]
  temporal --> models[Logistic regression, histogram GB, single-modality MLPs, mask-aware fusion MLP]
  models --> cal[Temperature scaling fit on validation]
  cal --> ens[Deep ensemble and MC dropout]
  ens --> report[Metrics, reliability diagram, ablation, alert ranking]
```

Code map: `src/data` (download, features, pluggable labels, splits), `src/models/forecaster.py` (mask-aware fusion), `src/training/loop.py`, `src/experiments/run.py` (the only experiment entry point). Algorithm notes are in [`docs/algorithms.md`](docs/algorithms.md).

The fusion model encodes each modality, multiplies the embedding by that modality's mask, and concatenates the mask. A missing modality is therefore not the same as a real zero vector. During training, each sample can drop modalities independently.

### Proposed field hardware

This is a **proposed** design. None of it is built, wired, or tested in this repository. There is no MQTT client, firmware, or live sensor feed.

- camera traps
- PIR and acoustic sensor nodes
- a weather station
- a LoRaWAN gateway
- an edge device such as an NVIDIA Jetson or a Raspberry Pi
- a cloud server for storage and scoring

The experiments use GBIF occurrences and NASA POWER reanalysis, not those devices.

## 3. Data

### Western Ghats benchmark

| Item | Value |
|---|---|
| Region | Latitude 8.0–15.5, longitude 74.0–78.0 (Western Ghats of Kerala, Tamil Nadu, and Karnataka) |
| Grid | 0.5° cells with at least one retained GBIF occurrence on or before 2020-12-31 |
| Cells / rows | **32 cells, 13216 supervised cell-weeks** |
| Weeks in the model table | 2016-02-01 to 2023-12-25 (the first weeks are dropped because the 4-week lookback is not available) |
| Species retained | elephant 739, leopard 194, tiger 91, wild boar 393 (**1,417** GBIF occurrences after filters) |
| Synthetic positives | **2,240** cell-weeks, positive rate **0.169** |
| Splits | train 6,760; validation 1,612; temporal test 2,158; geographic test 498; unused gap or hold-out weeks 2,188 |

Wildlife records were read from the GBIF Occurrence API on 13 December 2026 (`https://api.gbif.org/v1/occurrence/search`). This is not a DOI-registered GBIF download. Publisher licences in the retained records: CC BY 4.0 (829), CC BY-NC 4.0 (553), CC0 (35). Terms: `https://www.gbif.org/terms`. The CC BY-NC records mean this processed table is not cleared for commercial redistribution. Dataset keys are listed in `data/processed/main/provenance.json`.

Weather is NASA POWER Daily API v2.10.5, parameters `T2M`, `PRECTOTCORR`, `RH2M`, `WS2M`, community AG, time standard UTC, fetched 2026-12-13 for the 32 cell centres. Licence CC BY 4.0. "The data was obtained from National Aeronautics and Space Administration (NASA) Langley Research Center's Prediction Of Worldwide Energy Resources (POWER) project funded through the NASA Earth Science Division. The data was obtained from the POWER Project's Daily API v2.10.5 on 2026/12/13."

Elevation is the Open-Meteo Elevation API serving Copernicus DEM GLO-90 (DOI `10.5270/ESA-c5d3d65`). Distance to people uses Natural Earth 1:50m populated places v5.1.2 (public domain); 17 places fell in the buffered box. That layer is major towns, not villages.

`Sus scrofa` was not split into wild and domestic animals.

### Synthetic label rule

The paragraph below is written by the code into `data/processed/main/label_rule.txt`.

SYNTHETIC LABELS — these are not observed human-wildlife conflict incidents. No open HWC incident table was used. For each grid cell and target week t the simulator draws y_t ~ Bernoulli(sigmoid(eta_t)), where eta_t = intercept + coef_log_wildlife * log(1 + wildlife_count_t) + coef_rainfall_per_50mm * (rain_mm_t / 50) + coef_monsoon * monsoon_t + coef_human * human_t + coef_interaction * log(1 + wildlife_count_t) * human_t + Normal(0, noise_std). wildlife_count_t is the sum of retained GBIF occurrence counts of the configured species in that cell during week t. rain_mm_t is NASA POWER rainfall summed over week t. monsoon_t is 1 when the Monday of week t falls in June–October. human_t = exp(-distance_to_nearest_populated_place_km / human_distance_scale_km), using Natural Earth populated places. The Normal noise and the Bernoulli draw are seeded per cell-week from simulator.seed so the labels do not depend on row order. Coefficients used: intercept=-2.4, coef_log_wildlife=1.1, coef_rainfall_per_50mm=0.35, coef_monsoon=0.4, coef_human=1.2, coef_interaction=0.8, noise_std=0.7, human_distance_scale_km=20, seed=2026. Model features never include wildlife_count_t, rain_mm_t, monsoon_t, eta_t, or the noise. They use only lags from weeks before t, the calendar of week t, and static spatial fields. To swap in real incidents later, set labels.source to real and labels.path to a CSV with either (cell_id, week_start, label), (cell_id, week_start) for positive incidents, or (latitude, longitude, date) for positive incidents. Rebuild the table; do not retrain on the synthetic column.

State-year counts of human deaths (for example parliamentary answers) are a different event from this cell-week indicator. They were **not** used to choose the coefficients. A 16.9% positive rate is much denser than recorded human deaths, so these scores must not be read as a death forecast.

To point the same pipeline at a real incident file later, set `labels.source` to `real` and `labels.path` to the CSV, then rebuild. Model code does not change.

## 4. How to run

Python 3.10+ is required. The pins in `requirements.txt` are the versions that produced the tables below (CPU PyTorch).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python3 scripts/download_data.py --config experiments/configurations/default.yaml
python3 -m src.experiments.run --config experiments/configurations/default.yaml
```

Case studies:

```bash
python3 scripts/download_data.py --config experiments/configurations/mudumalai.yaml
python3 -m src.experiments.run --config experiments/configurations/mudumalai.yaml
python3 scripts/download_data.py --config experiments/configurations/dudhwa.yaml
python3 -m src.experiments.run --config experiments/configurations/dudhwa.yaml
```

`python3 -m src.inference.predict --demo` only checks that a random network returns scores in `[0, 1]`. It is not the experiment. The full Western Ghats run took **15.2 seconds** on CPU after the data were cached. `train.epochs` is 20; early stopping can stop sooner. The old silent cap at 5 epochs has been removed.

The F1 threshold is chosen on the validation split. Scaler medians and means are fit on the training split. Temperature is fit on the validation split.

## 5. Western Ghats results (synthetic labels)

Temporal test, mean ± standard deviation over 5 seeds. The ensemble is one combined predictor, so it has no seed standard deviation. Logistic regression and histogram gradient boosting were deterministic on this matrix, so their standard deviations are 0. Prevalence on the temporal test is about 0.190.

| Model | ROC-AUC | PR-AUC | F1 | ECE | Brier | NLL |
|---|---|---|---|---|---|---|
| Logistic regression | 0.573 ± 0.000 | 0.243 ± 0.000 | 0.329 ± 0.000 | 0.030 ± 0.000 | 0.153 ± 0.000 | 0.485 ± 0.000 |
| Histogram gradient boosting | 0.569 ± 0.000 | 0.253 ± 0.000 | 0.330 ± 0.000 | 0.034 ± 0.000 | 0.153 ± 0.000 | 0.485 ± 0.000 |
| MLP, wildlife only | 0.517 ± 0.003 | 0.205 ± 0.005 | 0.320 ± 0.001 | 0.028 ± 0.001 | 0.155 ± 0.000 | 0.490 ± 0.001 |
| MLP, environment only | 0.562 ± 0.003 | 0.239 ± 0.004 | 0.312 ± 0.002 | 0.028 ± 0.003 | 0.154 ± 0.000 | 0.487 ± 0.001 |
| MLP, spatial and history | 0.538 ± 0.005 | 0.222 ± 0.003 | 0.310 ± 0.007 | 0.027 ± 0.001 | 0.155 ± 0.000 | 0.489 ± 0.001 |
| Multimodal MLP | 0.567 ± 0.002 | 0.243 ± 0.003 | 0.323 ± 0.006 | 0.025 ± 0.003 | 0.153 ± 0.000 | 0.485 ± 0.000 |
| Multimodal MC dropout | 0.567 ± 0.003 | 0.243 ± 0.005 | 0.320 ± 0.006 | 0.026 ± 0.002 | 0.153 ± 0.000 | 0.485 ± 0.001 |
| Multimodal ensemble | 0.569 | 0.243 | 0.321 | 0.023 | 0.153 | 0.484 |

Reading the table: every model is only modestly above chance (ROC-AUC 0.5). Logistic regression is the strongest temporal discriminator (0.573 ± 0.000). The multimodal ensemble (0.569) does **not** beat it. Wildlife lags alone are near chance (0.517 ± 0.003), which fits sparse GBIF presence records. Environment lags carry most of the weak signal. PR-AUC values sit a little above the 0.190 prevalence (best 0.253 ± 0.000 for gradient boosting).

### Calibration before and after temperature scaling

Temperature was fit on validation only. On the temporal test it did **not** improve the multimodal model or the linear baselines. ECE and NLL moved slightly the wrong way. That is reported rather than hidden.

| Model | ECE before | ECE after | NLL before | NLL after |
|---|---|---|---|---|
| Logistic regression | 0.013 ± 0.000 | 0.030 ± 0.000 | 0.483 ± 0.000 | 0.485 ± 0.000 |
| Histogram gradient boosting | 0.031 ± 0.000 | 0.034 ± 0.000 | 0.483 ± 0.000 | 0.485 ± 0.000 |
| Multimodal MLP | 0.023 ± 0.004 | 0.025 ± 0.003 | 0.484 ± 0.001 | 0.485 ± 0.000 |
| Multimodal ensemble | 0.023 | 0.023 | 0.484 | 0.484 |

### Temporal shift versus geographic shift (ROC-AUC)

| Model | Temporal | Geographic |
|---|---|---|
| Logistic regression | 0.573 ± 0.000 | 0.633 ± 0.000 |
| Histogram gradient boosting | 0.569 ± 0.000 | 0.582 ± 0.000 |
| MLP, environment only | 0.562 ± 0.003 | 0.624 ± 0.001 |
| Multimodal MLP | 0.567 ± 0.002 | 0.625 ± 0.005 |
| MLP, wildlife only | 0.517 ± 0.003 | 0.511 ± 0.002 |

The geographic hold-out is six cells scored on the same future weeks (498 cell-weeks). ROC-AUC did not collapse. It rose for the environment and logistic models. That is not evidence of a field-ready model; both numbers are still near 0.6 on synthetic labels.

### Missing-modality ablation (temporal ROC-AUC, multimodal MLP)

| Dropped at test time | ROC-AUC |
|---|---|
| None | 0.567 ± 0.002 |
| Wildlife | 0.562 ± 0.003 |
| Environment | 0.525 ± 0.008 |
| Spatial | 0.567 ± 0.003 |
| Historical | 0.569 ± 0.003 |

Removing weather features is the change that reduces discrimination. Removing history or spatial fields does not, within seed noise.

### Alert ranking (synthetic labels, ensemble)

High-uncertainty rows are the top quartile of ensemble standard deviation (540 of 2,158 temporal-test rows). Precision@k is the fraction of the k highest-risk cell-weeks whose synthetic label is positive.

| k | Precision@k | Recall@k | Precision@k after dropping high-uncertainty rows | Fraction of the top k flagged |
|---|---|---|---|---|
| 10 | 0.10 | 0.002 | 0.50 | 1.00 |
| 25 | 0.32 | 0.020 | 0.32 | 1.00 |
| 50 | 0.40 | 0.049 | 0.24 | 1.00 |
| 100 | 0.37 | 0.090 | 0.20 | 0.88 |

The very top of the risk list is uncertain and, at k=10, less precise than the 0.19 prevalence. Removing those flagged rows raises precision@10 from 0.10 to 0.50. At k=50 the same filter lowers precision from 0.40 to 0.24. Uncertainty flagging is a review aid, not an automatic dispatch rule.

### Figures

All of these are written by `src/experiments/run.py` into `experiments/results/`. Titles state that the labels are synthetic.

- `roc_temporal.png`
- `pr_temporal.png`
- `reliability_temporal.png`
- `ablation_pr_auc.png`
- `shift_roc_auc.png`
- `alerts_precision_at_k.png`
- `label_rate_by_month.png`

## 6. Real-label case study

The main benchmark uses simulated labels because no open, recent, region-wide India HWC incident dataset with point and day resolution was found. The searches behind that statement are local datasets only: a reserve-scale GPS table, a sparse tiger-attack table, and coarser year or month tables. Forest-department compensation registers and the Bramhapuri conflict coordinates used in published work are not openly released.

### Mudumalai elephant crop raids (primary)

Mohanarangan, Ashokkumar (2023). *HUMAN-ELEPHANT CONFLICT: TEMPORAL CHANGES AND ASSOCIATED FACTORS IN THE TROPICAL FOREST OF SOUTHERN INDIA*. Mendeley Data, V1. DOI `10.17632/nfzgdcw8d4.1`. Licence CC BY 4.0. The DataCite record names the creator Ashokkumar Mohanarangan and the issue date 17 April 2023.

The committed file `data/casestudies/mudumalai_incidents.csv` has 418 rows and only `latitude`, `longitude`, and `date` (15 November 2006 to 21 March 2008). Farmer names from the source workbook are not in this repository. Points fall in 12 cells of 0.05° inside latitude 11.50–11.65 and longitude 76.45–76.80, around Mudumalai Tiger Reserve, Nilgiris, Tamil Nadu. After the 4-week lookback the model table has **804 cell-weeks, 114 positive** (positive rate 0.142), from 2006-12-11 to 2008-03-17. Many raids share a cell-week, so 418 points become 114 positive labels. Zeros are weeks without a recorded raid inside a cell that had at least one raid. They are not a survey of the whole reserve.

The GBIF query for Asian elephant in that box and those dates returned **0** occurrences. Wildlife features are therefore constant zeros. NASA POWER weather for the same cell centres and dates is the environmental block. The temporal test has 130 cell-weeks and **17** positives. The geographic hold-out has 26 cell-weeks and **3** positives, which is too small for a stable shift estimate.

Temporal test, real raid labels, 5 seeds:

| Model | ROC-AUC | PR-AUC | F1 | ECE | Brier | NLL |
|---|---|---|---|---|---|---|
| Logistic regression | 0.727 ± 0.000 | 0.279 ± 0.000 | 0.095 ± 0.000 | 0.056 ± 0.000 | 0.109 ± 0.000 | 0.373 ± 0.000 |
| Histogram gradient boosting | 0.697 ± 0.000 | 0.340 ± 0.000 | 0.328 ± 0.000 | 0.025 ± 0.000 | 0.105 ± 0.000 | 0.355 ± 0.000 |
| MLP, wildlife only | 0.504 ± 0.005 | 0.132 ± 0.001 | 0.231 ± 0.000 | 0.064 ± 0.041 | 0.119 ± 0.005 | 0.405 ± 0.016 |
| MLP, environment only | 0.639 ± 0.039 | 0.196 ± 0.023 | 0.185 ± 0.106 | 0.064 ± 0.019 | 0.115 ± 0.004 | 0.399 ± 0.028 |
| MLP, spatial and history | 0.636 ± 0.053 | 0.206 ± 0.037 | 0.257 ± 0.032 | 0.045 ± 0.017 | 0.111 ± 0.003 | 0.375 ± 0.008 |
| Multimodal MLP | 0.547 ± 0.096 | 0.164 ± 0.015 | 0.223 ± 0.041 | 0.018 ± 0.006 | 0.114 ± 0.001 | 0.387 ± 0.004 |
| Multimodal ensemble | 0.603 | 0.164 | 0.231 | 0.018 | 0.113 | 0.387 |

Logistic regression ranks raids better than the neural fusion model (ROC-AUC 0.727 ± 0.000 versus ensemble 0.603) on 17 positive test weeks. The wildlife-only network is at chance, as expected with an empty GBIF extract. Gradient boosting has the best PR-AUC (0.340 ± 0.000) against a temporal prevalence of 0.131. Its temperature scaling, fit on validation, **did** reduce temporal NLL from 0.427 to 0.355 and ECE from 0.093 to 0.025. Logistic NLL fell from 0.395 to 0.373. The multimodal MLP did not gain (NLL 0.386 before, 0.387 after).

Geographic ROC-AUC for logistic regression is 0.377 ± 0.000. With 3 positives that figure should not be quoted as a property of the landscape. It only shows that a 2-cell hold-out on this short series is unstable.

Alert precision of the ensemble on the 130 temporal rows: precision@10 = 0.00, precision@25 = 0.16, precision@50 = 0.18. The top 10 scored weeks contained no recorded raid. Uncertainty flagging raised precision@25 from 0.16 to 0.20 and left precision@50 at 0.18.

Figures: `experiments/results/mudumalai/` (`roc_temporal.png`, `pr_temporal.png`, `reliability_temporal.png`, `ablation_pr_auc.png`, `shift_roc_auc.png`, `alerts_precision_at_k.png`, `label_rate_by_month.png`). Captions in the image titles say these are real incident labels.

### Dudhwa–Pilibhit tiger attacks (secondary)

Chatterjee, Mayukh and Kaul, Rahul (2022). *Tiger attacks on humans in and around Dudhwa-Pilibhit Tiger Reserves (2003-2018)*. Harvard Dataverse. DOI `10.7910/DVN/M0LZRI`. Licence CC0 1.0. Both creators are affiliated with the Wildlife Trust of India in the DataCite record.

`data/casestudies/dudhwa_incidents.csv` has 117 attack coordinates and dates from 17 February 2003 to 3 April 2018. Victim names are not stored. The model table is **8 cells, 6,288 cell-weeks, 96 positive** (positive rate 0.015), weeks 2003-03-17 to 2018-04-02. GBIF retained **1** tiger occurrence in the box, so wildlife features are almost empty. The temporal test has 942 rows and **31** positives. Validation has only **4** positives, so the F1 threshold is poorly identified. The geographic test has **2** positives; a ROC-AUC near 0.96 there is not a credible shift result.

Temporal test, real attack labels:

| Model | ROC-AUC | PR-AUC | F1 | ECE | Brier | NLL |
|---|---|---|---|---|---|---|
| Logistic regression | 0.785 ± 0.000 | 0.117 ± 0.000 | 0.174 ± 0.000 | 0.022 ± 0.000 | 0.032 ± 0.000 | 0.149 ± 0.000 |
| Histogram gradient boosting | 0.768 ± 0.000 | 0.100 ± 0.000 | 0.182 ± 0.000 | 0.029 ± 0.000 | 0.033 ± 0.000 | 0.155 ± 0.000 |
| MLP, wildlife only | 0.501 ± 0.003 | 0.033 ± 0.000 | 0.000 ± 0.000 | 0.012 ± 0.004 | 0.032 ± 0.000 | 0.148 ± 0.002 |
| MLP, environment only | 0.508 ± 0.036 | 0.032 ± 0.003 | 0.000 ± 0.000 | 0.026 ± 0.001 | 0.033 ± 0.000 | 0.189 ± 0.006 |
| MLP, spatial and history | 0.755 ± 0.035 | 0.108 ± 0.016 | 0.130 ± 0.047 | 0.024 ± 0.001 | 0.032 ± 0.000 | 0.156 ± 0.004 |
| Multimodal MLP | 0.769 ± 0.033 | 0.120 ± 0.031 | 0.022 ± 0.031 | 0.026 ± 0.001 | 0.032 ± 0.000 | 0.158 ± 0.009 |
| Multimodal ensemble | 0.800 | 0.134 | 0.000 | 0.026 | 0.032 | 0.156 |

Ranking is stronger than on the synthetic benchmark (ensemble ROC-AUC 0.800, logistic 0.785 ± 0.000) but the class is rare: temporal prevalence is 0.033, and PR-AUC stays near 0.12. The ensemble's validation-chosen threshold produced **F1 = 0** on the temporal test, so a high ROC-AUC did not yield a usable alert threshold. Temperature scaling did not help logistic NLL (0.134 before, 0.149 after). Spatial/history features, which include lagged attacks, carry the signal; weather and the single GBIF point do not (ROC-AUC about 0.50).

Ensemble precision@10 on the temporal test is 0.30 (3 of 10; prevalence 0.033). Those top 10 were all flagged as high uncertainty. After they were removed, precision@10 among the remaining queue was 0.00. With 31 positives, these k-metrics move a lot if a handful of weeks change.

Figures: `experiments/results/dudhwa/` with the same filenames as the main run. Titles identify real incident labels.

## 7. Tests

`pytest -q` covers leakage (lags exclude the target week; a change in target-week wildlife changes the simulator probability while features stay fixed), the temporal gap, disjoint geographic cells, train-only scaling and imputation, ECE against the hand value 0.25, temperature scaling reducing NLL on a miscalibrated toy, precision@k, mask gating, a learnable toy whose loss falls, and the real-incident CSV interface. The case table is [`docs/test_cases.md`](docs/test_cases.md).

## 8. Limitations

- Main labels are synthetic. Good ROC-AUC here would not be a measurement of real conflict.
- GBIF is presence-only, unevenly reported, and in the case studies almost empty for 2006–2008 Mudumalai and for Dudhwa tigers.
- NASA POWER is a 0.5° reanalysis, not a village weather station.
- Natural Earth distance is distance to a mapped town, not to the raided field.
- The multimodal network did not outperform logistic regression on the synthetic temporal test, and validation-fit temperature scaling did not improve that test's ECE or NLL.
- Real case studies are local and, for Dudhwa, very sparse. Geographic hold-outs there have 3 and 2 positives.
- IoT hardware in section 2 is a proposal, not a deployment.

## 9. HALO-Net and HWC-Shift v2

HALO-Net is a second model on this branch. It does **not** replace the section 5 benchmark. The Western Ghats section 5 labels stay the original synthetic rule. HWC-Shift v2 uses a **different, frozen simulator** plus real tracks. Every HALO-Net number below is from `experiments/results/hwc_shift_v2/`, produced by `python3 -m src.halo.benchmark --config experiments/configurations/halo_cpu.yaml`.

### What the CPU run actually was

- Simulator config `experiments/configurations/sim_v2_frozen.yaml` was frozen before fitting. Full-sample diagnostics in `data/processed/sim_v2/simulator_diagnostics.json`: latent positive rate 0.302, noise-marginalised oracle ROC-AUC **0.822**, persistence lift **1.84**.
- CPU config: 5 seeds on the simulator, 3 seeds on real tracks, ensemble of 3 members, 5 epochs, patience 2, 100 week-block bootstrap draws. Device: CPU.
- Feature table for the simulator: 12992 cell-weeks, 32 Western Ghats cells, temporal test **2592** rows. At report rate 0.32 the temporal test has **277** reported positives and **804** latent positives.
- HALO-Net here is the small PyTorch module in `src/halo/model.py`: Perceiver fusion, modality dropout, a graph mix on grid neighbours, a self-exciting intensity, a separate reporting head, two mixture-of-experts, an auxiliary head, and a domain classifier. Foundation-model tokens were **not** loaded. `src/halo/embeddings.py` only accepts a cached `.npy`. AlphaEarth, SatCLIP, Presto, Prithvi, and the others need the Colab notebook `notebooks/halo_net_colab.ipynb` plus credentials or a GPU. No embedding file was produced in this run.
- FT-Transformer and STGCN-style classes exist in `src/halo/baselines.py` but were **not** executed for the saved table. TabPFN was not installed.

### Simulator results (SIMULATED labels)

Oracle row is the noise-marginalised generative probability `p_z`, scored on the temporal test. Skill is `(ROC-AUC − 0.5) / (oracle − 0.5)`.

Report rate **0.32**, scored against latent events `z_true`:

| Model | ROC-AUC | PR-AUC | Skill vs oracle | Precision@10 |
|---|---|---|---|---|
| Oracle `p_z` | 0.822 | 0.684 | 1.000 | 0.900 |
| Logistic regression | 0.774 ± 0.000 | 0.589 | 0.851 | 0.800 |
| XGBoost | 0.766 ± 0.003 | 0.576 | 0.826 | 0.720 |
| LightGBM | 0.754 ± 0.003 | 0.558 | 0.791 | 0.700 |
| HALO-Net `psi` | 0.715 ± 0.003 | 0.502 | 0.667 | 0.440 |
| Hotspot | 0.712 ± 0.000 | 0.494 | 0.661 | 0.300 |
| Single-head ablation | 0.712 ± 0.005 | 0.500 | 0.659 | 0.433 |

**HALO-Net did not beat logistic regression, XGBoost, or LightGBM** on latent conflicts or on reported labels. At report rate 0.32, logistic regression's ROC-AUC on reported `y` is 0.750 and HALO-Net's `p_obs` is 0.637. The two-head model (`psi` 0.715) is within 0.01 of the single-head ablation (0.712) on `z_true`, so this run does not show that the reporting head recovers latent risk. Removing the self-exciting head drops reported-label ROC-AUC to 0.523, so that piece matters inside HALO-Net, and the resulting network is still behind the linear model.

Report rate **1.0** (every latent event is reported): oracle 0.822, logistic regression 0.809 (skill 0.961), HALO-Net `psi` 0.786 (skill 0.889).

Geographic hold-out, seed 0 only, neighbour cells dropped from training: at report rate 0.32, LightGBM ROC-AUC 0.660 and HALO-Net 0.612 (486 rows, 34 reported positives). At report rate 1.0, HALO-Net 0.769 and LightGBM 0.741 (486 rows, 96 positives). One geographic comparison favours HALO-Net. The under-reporting comparison does not.

Figure: `experiments/results/hwc_shift_v2/sim_report032_roc_auc.png`.

Conformal triage aimed at a no-alert miss rate of 0.10. On the report-rate 0.32 temporal test the realised miss rate was **0.136**, so the target was missed. Dispatch precision@10 was 0.300 and 71.7% of test rows were sent to verify.

### Real tracks in the same run

Weekly panels use lagged reports, calendar, and coordinates. Weather and GBIF are masked missing on these tracks. Thailand is season-resolution only and was not scored as a weekly forecast.

| Track | Events used | Temporal test rows (positives) | Best model | Its ROC-AUC | HALO-Net `p_obs` |
|---|---|---|---|---|---|
| Akita Kumadas | 24933 | 2256 (839) | XGBoost | 0.893 | 0.861 ± 0.001 |
| Parks Canada | 36516 | 2496 (620) | XGBoost | 0.930 | 0.923 ± 0.001 |
| Dudhwa | 117 | 1256 (34) | Hotspot | 0.799 | 0.771 ± 0.011 |
| Mudumu | 1127 | 810 (138) | Hotspot / persistence | 0.663 | 0.626 ± 0.041 |
| Mudumalai | 418 | 156 (20) | Persistence | 0.660 | 0.587 ± 0.001 |
| Karnataka leopard media | 244 | 880 (33) | Persistence | 0.498 | 0.487 ± 0.006 |

On every real track in this table, a baseline is ahead of HALO-Net. Akita and Parks Canada are strongly predictable from recent history (persistence already above 0.86 and 0.92). Karnataka is at chance for every model. The Mudumalai number here is not the 0.727 logistic result in section 6: this run uses a different feature set and split (156 test rows, 20 positives).

### Data that was downloaded, and data that was only scripted

Downloaded and used: Mudumalai (DOI 10.17632/nfzgdcw8d4.1, CC BY 4.0), Dudhwa (DOI 10.7910/DVN/M0LZRI, CC0, no victim names), Karnataka leopard media via Zenodo 10.5061/dryad.4p7g1 (CC0, 244 rows with coordinates), Akita Kumadas CSV (CKAN CC BY 4.0, 24933 rows), Parks Canada incidents (Open Government Licence - Canada, 36516 rows, dates 2017-01-01 to 2021-12-31 in the file that the resource URL returned), Mudumu workbook (DOI 10.17632/5yjrm3vkj9.1, CC BY 4.0, 1127 attacks, conservancy and day, no coordinates), Thailand HEC workbook (DOI 10.17632/fgcxk9f5fw.1, CC BY 4.0, 341 events, year and season only). Checksums are in `data/processed/hwc_shift/fetch_log.json`.

Not downloaded: Pretis et al. British Columbia zip (about 193 MB, CC BY 4.0, DOI 10.5281/zenodo.23913545), Namibia HEC archives (multi-gigabyte, Zenodo 15466231), MoveBench (landing page reachable; no redistributable licence confirmed, so no files saved), Florida FWC bear calls (hub search responded; no feature-layer extract and no CC licence re-read). Aggregate state-year Parliament tables were not parsed into a training file. The Poisson aggregate loss is implemented and was switched on during simulator training; it is not a fit to a government death table.

### Extra limitations of this phase

- HALO-Net, as trained on CPU with 5 epochs and hand-built features, lost to linear and tree baselines on the frozen simulator and on the real tracks above.
- The 12 ablations move ROC-AUC by about 0.01 except removing the self-exciting head, which collapses reported-label discrimination. That is not evidence that each component helps.
- Conformal risk control did not keep the miss rate at 0.10 on the simulator track.
- IoT hardware remains a proposal.

## 10. Fair comparison and model-agnostic triage

The paper claim for this phase is the HWC-Shift v2 benchmark plus one triage layer that can sit on any model's scores. HALO-Net is one candidate in that comparison. A tree model beating HALO-Net does not remove the benchmark or the triage result.

### Triage

`src/halo/triage.py` `run_triage` is the single entry point. It takes a score vector from persistence, the recency hotspot, logistic regression, LightGBM, XGBoost, the FT-Transformer, the STGCN-style network, or HALO-Net.

1. Temperature scaling and isotonic regression are fit on the earlier 70% of calibration weeks. The map with the lower Brier score on the last 30% of calibration weeks is kept.
2. On the simulator, a reporting-propensity model is fit only on calibration rows where the latent event `z` is 1, using distance to people. Latent score is `clip(p / rho)`. HALO-Net uses its own reporting head for `rho` instead. Real tracks have no latent labels, so this correction is not applied and triage is scored on reported incidents.
3. The no-alert threshold is the largest score whose finite-sample miss bound `(1 + weighted misses) / (weighted positives + 1)` is at most alpha. The previous rule used the raw miss rate and then froze that threshold for the whole test block.
4. Test weeks are scored in order. After 8 scored weeks and 20 reported positives, the original calibration block is dropped and the threshold is refit on a rolling 26-week window. Alpha is nudged each week by `gamma * (target - that week's miss rate)` and clipped to `[0.01, 0.50]`. Threshold updates use reported labels only. Latent `z` is used afterwards, to measure the miss rate.
5. Geographic splits add domain-classifier weights `p(target) / p(source)`, clipped to `[0.25, 4]`, inside that same bound.
6. The top `k` scores are alerts. Rows below the threshold are no-alert. Everything else, including the most uncertain no-alert rows, is verify.

The v2 CPU run's realised miss rate of 0.136 used the frozen raw-rate threshold. The comparison of that rule with the bound and with the weekly update is in `experiments/results/hwc_shift_v3/triage_by_model.csv` and in `triage_fix` inside the JSON below.

### Equal-budget protocol

`python3 -m src.halo.fair_run --config experiments/configurations/halo_fair_cpu.yaml` gives every trainable model the same Optuna trial count and the same temporal validation block. HALO-Net early-stops on a monitor slice of the training weeks, so that validation block is not also the early-stopping set. The geographic hold-out refits the hyperparameters chosen on the temporal validation block. It does not get a second search. Metrics include a week-block bootstrap interval. The paired test compares HALO-Net with logistic regression on the simulator's latent labels.

Real tracks receive NASA POWER lags for up to `max_power_cells` cell centres, Open-Meteo elevation, and lagged GBIF counts when the bounding box is small enough and the occurrence count is at most 2000. A skipped pull leaves the wildlife mask at 0. It is not filled with a fake count. Thailand stays out of the weekly table because the dates are seasons.

### What this CPU config is

`experiments/configurations/halo_fair_cpu.yaml`: 5 seeds, 6 Optuna trials, HALO-Net refit of 10 epochs with patience 3, trial fits of 3 epochs, ablation seed 0 for 8 epochs at learning rate 0.003. That is a longer fit than the 5-epoch smoke in section 9. It is not the T4 run.

### Colab T4 and a 4 GB GTX 1650

Open `notebooks/halo_full_colab.ipynb`.

1. The first cell clones `cursor/hwc-forecast-pipeline-3c34` when it is running on Colab and the checkout is not already present.
2. Install `requirements-colab.txt`. Do not install `requirements.txt` on a GPU machine: that file pins `torch==2.15.0+cpu`.
3. Run `scripts/download_hwc_shift.py`.
4. The foundation-model cell only reports whether `data/embeddings/<name>.npy` exists. It does not need credentials. Missing files stay missing.
5. The Earth Engine cell is optional. It does not authenticate and it does not request AlphaEarth imagery.
6. Set `CONFIG` to `experiments/configurations/halo_colab_t4.yaml` (40 epochs, 12 trials, widths 32 or 64) or to `experiments/configurations/halo_1650.yaml` (16 epochs, 6 trials, widths 16 or 32). HALO-Net trains one week at a time, which is the small-batch path for a 4 GB card.
7. The last cell prints `results/halo_values.json`.

### Results JSON

The CPU command writes the same object to both of these paths:

- `experiments/results/hwc_shift_v3/halo_values.json`
- `results/halo_values.json`

`main` rows, in order: Oracle `p_z`, Persistence, Recency hotspot, Logistic regression, LightGBM, XGBoost, TabPFN v2, FT-Transformer, STGCN, HALO-Net single head, HALO-Net. Columns: `t0_roc`, `t0_p10`, `t1_roc`, `t1_ap`, `t3_roc`, `t3_ece`, `miss`, `verify`.

- T0 is the frozen simulator at report rate 0.32, temporal test, latent `z`. **SIMULATED**.
- T1 is the Mudumalai temporal test, reported incidents.
- T3 is the Akita temporal test, reported incidents.
- `miss` and `verify` are the adaptive triage result on T0 against latent `z`.

`ablation` has the 13 paper rows. `d_roc_t0` and `d_p10_t0` are T0. `d_ap_t1` is Mudumalai average precision. `d_ece` is Akita ECE. Each delta is the fixed-learning-rate model without that component, minus the fixed-learning-rate full model. A null cell was not run. TabPFN v2 stays null because it is not installed. Foundation-model tokens, both pretraining stages, corridor edges, and the media covariate were not run.

`triage_fix` records, for logistic regression and HALO-Net, the legacy frozen-threshold miss, the single finite-sample threshold, and the adaptive latent miss.

Figure 8 is `experiments/results/hwc_shift_v3/fig8_miss_and_precision.png` (miss rate against alpha, and precision at k). Per-seed tables are `metrics_by_seed.csv` and `triage_by_model.csv`.

### Measured CPU results

These numbers are from `experiments/configurations/halo_fair_cpu.yaml` after the triage bugfix below. They are not the Colab T4 run. T0 is **SIMULATED**.

An intermediate execution marked every row uncertain, because all-zero uncertainty was treated as the top quantile, and the miss rate collapsed to 0. That execution was discarded. Constant uncertainty no longer moves a row from no-alert to verify. The tables below are the rerun.

T0 temporal test, latent `z` (2592 rows, 804 latent positives). ROC-AUC is the mean over 5 seeds.

| Model | ROC-AUC | Precision@10 | Adaptive latent miss | Verify fraction |
|---|---|---|---|---|
| Oracle `p_z` | 0.822 | 0.900 | — | — |
| Logistic regression | 0.772 | 0.860 | 0.090 | 0.398 |
| XGBoost | 0.761 | 0.660 | 0.099 | 0.387 |
| LightGBM | 0.754 | 0.700 | 0.077 | 0.467 |
| Hotspot | 0.712 | 0.300 | 0.095 | 0.463 |
| HALO-Net, single head | 0.712 | 0.420 | 0.092 | 0.481 |
| HALO-Net | 0.704 | 0.440 | 0.123 | 0.434 |
| Persistence | 0.680 | 0.300 | 0.056 | 0.589 |
| FT-Transformer | 0.675 | 0.720 | 0.068 | 0.592 |
| STGCN | 0.673 | 0.580 | 0.086 | 0.518 |

**Logistic regression beat HALO-Net** on T0 latent ROC-AUC (0.772 versus 0.704). The week-block paired difference, HALO-Net minus logistic regression, is −0.085 with a 95% interval [−0.104, −0.064]. On reported labels the same split is logistic regression 0.749 and HALO-Net `p_obs` 0.672. Geographic hold-out, 486 rows and 96 latent positives: logistic regression 0.760, HALO-Net 0.658.

The section 9 smoke reported a no-alert miss rate of 0.136 for a 5-epoch HALO-Net with one frozen threshold. This fair run is a different fit, so that 0.136 is not recomputed on these scores. On these scores the old rule (one raw-rate threshold, frozen for the whole test block) has latent miss 0.166 for HALO-Net and 0.120 for logistic regression. The finite-sample bound, still as one threshold, moves those to 0.162 and 0.115. Refitting the bound every week, then dropping the original calibration block after 8 weeks and 20 reported positives, moves them to **0.123** and **0.090**. Logistic regression, XGBoost (0.099), LightGBM (0.077), and the single-head network (0.092) land at or under the 0.10 target. **HALO-Net does not** (0.123), at a verify fraction of 0.434.

Mudumalai temporal test (T1, 156 rows, 20 positives): persistence 0.660, logistic regression 0.622, HALO-Net 0.598. Akita temporal test (T3, 2256 rows, 839 positives): logistic regression 0.892, XGBoost 0.887, LightGBM 0.884, HALO-Net 0.860. Parks Canada temporal: XGBoost 0.933, HALO-Net 0.920. Dudhwa temporal: hotspot 0.799, HALO-Net 0.767. Mudumu temporal: hotspot 0.663, HALO-Net 0.639. Karnataka temporal: LightGBM 0.574, HALO-Net 0.468, and every model is near chance.

HALO-Net is ahead on two geographic splits with very few positives: Dudhwa, 314 rows and 4 positives, ROC-AUC 0.899; Mudumu, 135 rows and 8 positives, ROC-AUC 0.615. Those two counts are too small to treat as a result about the model.

Fixed-learning-rate ablations, one seed, 8 epochs. Delta is the model without the component minus the full model. Removing the self-exciting head changes T0 latent ROC-AUC by −0.370. Removing the graph, the reporting head, ModDrop, or DANN changes it by about 0. The aggregate loss, removed, changes T0 ROC-AUC by +0.014, so that term did not help this fit. Foundation-model tokens, both pretraining stages, corridor edges, and a media covariate were not run; those JSON cells are null. TabPFN v2 was not installed.

Weather and GBIF actually joined: Mudumalai 12 cells of NASA POWER and 1 GBIF record; Dudhwa 8 cells and 3 GBIF records; Akita 24 cells and 6 GBIF records; Karnataka 24 cells of POWER, GBIF skipped because the box spans 16.9 square degrees; Parks Canada 24 cells of POWER, no GBIF taxon list for that box; Mudumu has no coordinates, so weather and GBIF stay missing. Wildlife counts are lagged. Same-week occurrences are not features.

## 11. HALO-Net v2

HALO-Net v2 keeps the original HALO-Net as a baseline row. The v2 risk logit is a monitor-chosen baseline logit plus a neural residual. The residual starts at zero. A gate chosen on the monitor slice turns the residual off when it does not help that slice. The residual network is a wider MLP trained with minibatches, seed ensembling, and temperature scaling on monitor rows. The risk head sees the same feature matrix as logistic regression, LightGBM, and XGBoost, including `sp_dist_populated_km` and leakage-safe multi-week history (`hist_y_lag2`, `hist_y_lag3`, `hist_y_roll8`, `hist_y_roll26`, `hist_weeks_since`). Graph mixing, domain adaptation, and mixture of experts are not used in v2. The self-exciting history term is kept and can be gated off with the residual.

The original failure modes that this run checked: `fit_halo` still takes one full-batch optimizer step per epoch; original HALO width stays `d_model=32`; original HALO still keeps `sp_dist_populated_km` out of the risk head; T0 still scores original HALO on `psi`. Those points describe the old model. They are not the v2 training path.

### How to run the CPU comparison

```bash
python3 -m src.halo.fair_run --config experiments/configurations/halo_v2_cpu_smoke.yaml
python3 -m src.halo.fair_run --config experiments/configurations/halo_v2_fair_cpu.yaml
```

The smoke config is 1 seed, 2 trials, T0 and Mudumalai, no geographic refit. The fair config is 5 seeds, 6 Optuna trials, the same temporal and geographic splits as section 10, and every baseline including the original HALO-Net.

### Colab T4

Open `notebooks/halo_v2_colab.ipynb`. It clones `cursor/halo-net-v2-5be7`, installs `requirements-colab.txt`, downloads the open tracks, and runs `experiments/configurations/halo_v2_colab_t4.yaml`. That config uses 5 seeds, 8 trials, 30 HALO-Net v2 epochs, 20 original HALO-Net epochs, and widths 64 or 128. The notebook writes `results/halo_values.json`. This CPU machine did not measure a T4 runtime.

### Measured CPU fair results

These numbers are from `experiments/configurations/halo_v2_fair_cpu.yaml`. The run wrote `experiments/results/hwc_shift_v4/` and `results/halo_values.json`. Wall time on this CPU was 4154 seconds. T0 is **SIMULATED**. ROC-AUC is the mean over 5 seeds on the temporal test.

T0 temporal test, latent `z` (2592 rows, 804 latent positives):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| HALO-Net v2 | 0.772 | 0.589 |
| Logistic regression | 0.772 | 0.588 |
| XGBoost | 0.761 | 0.576 |
| LightGBM | 0.750 | 0.550 |
| Hotspot | 0.712 | 0.494 |
| HALO-Net, single head | 0.712 | 0.501 |
| HALO-Net | 0.706 | 0.496 |
| Persistence | 0.680 | 0.462 |
| FT-Transformer | 0.679 | 0.493 |
| STGCN | 0.638 | 0.426 |

On T0 latent ranking, HALO-Net v2 matches logistic regression at 0.772 and is ahead of XGBoost (0.761), LightGBM (0.750), and the original HALO-Net (0.706). The week-block paired difference, HALO-Net v2 minus logistic regression, is 0.0008 with a 95% interval [0.0001, 0.0014]. That is a match, not a large win. Adaptive latent miss is 0.091 for HALO-Net v2 and 0.095 for logistic regression. Original HALO-Net remains at 0.121.

Real-track temporal ROC-AUC:

| Track | Best baseline | Its ROC-AUC | HALO-Net v2 | Original HALO-Net |
|---|---|---|---|---|
| Mudumalai | Persistence | 0.660 | 0.656 | 0.598 |
| Akita | Logistic regression | 0.897 | 0.896 | 0.860 |
| Parks Canada | HALO-Net v2 | 0.934 | 0.934 | 0.920 |
| Dudhwa | Hotspot | 0.799 | 0.714 | 0.767 |
| Karnataka leopard | LightGBM | 0.574 | 0.568 | 0.468 |
| Mudumu | Logistic regression | 0.670 | 0.636 | 0.639 |

HALO-Net v2 is ahead of logistic regression, LightGBM, and XGBoost on Parks Canada. It is within 0.004 of the best baseline on Mudumalai and Akita. It loses on Dudhwa (0.714 versus hotspot 0.799) and Mudumu (0.636 versus logistic regression 0.670). On Karnataka it is second to LightGBM (0.568 versus 0.574). Full per-model tables are in `experiments/results/hwc_shift_v4/metrics_summary.csv`.

## Licence

Code: [MIT](LICENSE), copyright 2026 Mohamed Riyaz Ahamed. Data licences are separate and are listed above.


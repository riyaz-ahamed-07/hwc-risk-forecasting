# HWC Risk Forecasting

**Uncertainty-Calibrated Multimodal Forecasting of Human–Wildlife Conflict Risk Using IoT and Environmental Data**

| Field | Value |
|---|---|
| Course | 19AI701 Mini Project (ODD 26–27) |
| Review | Review 2 – Workshop 1 |
| Team | TEAMNO036 |
| Register No. | 212224240092 |
| Student | Mohamed Riyaz Ahamed |
| Members | Mohamed Riyaz Ahamed; Joel Masilamani A; Abdul Rasak N |
| Mentor | Dr. Arun Pradeep, Associate Professor |
| Institution | Saveetha Engineering College (AIML) |
| Template base | [gowriganeshns/Miniproject](https://github.com/gowriganeshns/Miniproject.git) |

---

## 1. Problem

Human–wildlife conflict (HWC) occurs when people and wild animals interact in ways that harm safety, crops, property or conservation goals. Many AI/IoT wildlife systems detect animals or map historical hotspots, but stop short of **short-term conflict-risk forecasting** with **calibrated uncertainty** when modalities are incomplete or conditions shift.

This repository implements the software architecture for a multimodal HWC risk forecasting pipeline that:

1. Ingests wildlife observations, environmental/IoT signals, spatial–temporal context and historical conflict records.
2. Encodes each modality, fuses features, and forecasts short-term conflict risk.
3. Estimates predictive uncertainty and supports calibration (e.g. Expected Calibration Error).
4. Exposes a clear module layout for design review, testing and reproducible experiments.

---

## 2. System overview

```text
 Wildlife / Camera     Environmental IoT     Spatial–Temporal     Historical HWC
        |                     |                     |                    |
        v                     v                     v                    v
   Preprocessing -------- Modality Encoders -------- Feature Fusion
                                                          |
                                                   Risk Forecast Head
                                                          |
                                              Uncertainty / Calibration
                                                          |
                                              Alert / Decision Support
```

**Design artefacts (Review 2):** SRS, DFD, architecture, UML use-case / class / sequence diagrams, algorithms, test cases and evaluation plan — see course report & presentation.

---

## 3. Repository structure

```text
hwc-risk-forecasting/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── docs/
│   ├── architecture.md
│   ├── algorithms.md
│   └── test_cases.md
├── data/
│   └── README.md                 # dataset placement (no large binaries committed)
├── notebooks/
│   └── 01_pipeline_walkthrough.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loaders.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── pipeline.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── encoders.py
│   │   ├── fusion.py
│   │   └── forecaster.py
│   ├── training/
│   │   ├── __init__.py
│   │   └── train.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   └── calibration.py
│   └── inference/
│       ├── __init__.py
│       └── predict.py
├── experiments/
│   ├── configurations/
│   │   └── default.yaml
│   └── results/
│       └── .gitkeep
└── tests/
    ├── test_preprocessing.py
    ├── test_metrics.py
    └── test_inference_schema.py
```

---

## 4. Hardware & software environment

| Layer | Choice |
|---|---|
| Language | Python 3.10+ |
| Core ML | PyTorch, scikit-learn, NumPy, Pandas |
| Geospatial / time | (optional) GeoPandas, Xarray — as datasets allow |
| IoT / ingestion | CSV / JSON APIs; MQTT/HTTP adapters documented for field sensors |
| Dev tools | Git, Jupyter, pytest |
| Hardware (dev) | CPU laptop; GPU recommended for deep encoders |
| Hardware (field concept) | Camera traps / trail cameras, weather/IoT nodes, GPS-tagged incident logs |

---

## 5. Algorithms (summary)

1. **Ingest & align** — Join multimodal records on location ± time window.
2. **Preprocess** — Clean, impute/mask missing modalities, normalise continuous features.
3. **Encode** — Modality-specific encoders (tabular MLP / optional vision backbone).
4. **Fuse** — Concatenation or attention-style fusion with optional modality dropout.
5. **Forecast** — Short-horizon risk score \(\hat{p}(y=1 \mid x)\).
6. **Calibrate** — Temperature scaling / reliability checks; report ECE with discrimination metrics.
7. **Evaluate** — ROC–AUC, PR–AUC, F1, Precision, Recall, ECE under full and missing-modality settings.

Detailed pseudocode: [`docs/algorithms.md`](docs/algorithms.md).

---

## 6. Setup

```bash
git clone https://github.com/riyaz-ahamed-07/hwc-risk-forecasting.git
cd hwc-risk-forecasting
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Place licensed datasets under `data/` following [`data/README.md`](data/README.md). Do **not** commit raw camera-trap binaries or private incident sheets.

### Smoke checks

```bash
pytest -q
python -m src.inference.predict --demo
```

### Train (after data is available)

```bash
python -m src.training.train --config experiments/configurations/default.yaml
```

---

## 7. Evaluation metrics (planned)

| Metric | Role |
|---|---|
| ROC–AUC | Discrimination across thresholds |
| PR–AUC | Imbalanced positive (conflict) class |
| F1 / Precision / Recall | Operating-point quality |
| ECE | Probability calibration |
| Ablations | Full vs missing modalities; temporal/geographic hold-outs where data allow |

**Honesty note:** Numerical results are reported only after completed experimental runs on validated data. Review 2 emphasises design, code organisation, test cases and the evaluation protocol.

---

## 8. Test cases

Module-level cases covering schema validation, preprocessing masks, metric ranges and inference I/O are documented in [`docs/test_cases.md`](docs/test_cases.md) and automated under `tests/`.

---

## 9. Git workflow (college template practice)

```bash
git checkout -b feature/<short-name>
# edit → add → commit
git push -u origin feature/<short-name>
```

Use meaningful commits. Keep secrets and large datasets out of Git.

---

## 10. Team & submission links

- **GitHub:** https://github.com/riyaz-ahamed-07/hwc-risk-forecasting  
- **Review 2 report / presentation:** submit via Moodle workshop + Google Drive folder from college App  
- **Video (1 min):** presenter face visible; cover title, methodology, algorithms, H/W–S/W, results plan, implications  

---

## License

See [LICENSE](LICENSE). Dataset licences are separate — respect source terms before redistribution.

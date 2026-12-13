# System architecture

The implemented software is a batch forecasting pipeline. It is not a deployed IoT system.

```mermaid
flowchart TD
  gbif[GBIF occurrences] --> panel[Cell-week panel]
  power[NASA POWER weather] --> panel
  dem[Copernicus DEM via Open-Meteo] --> panel
  places[Natural Earth populated places] --> panel
  panel --> lags[Lagged features from before week t]
  panel --> labels[Label source]
  labels -->|simulated rule| y[Conflict indicator for week t]
  labels -->|real incident CSV| y
  lags --> prep[Train-only impute and scale]
  y --> prep
  prep --> temporal[Temporal split with a gap]
  prep --> geo[Geographic cell hold-out]
  temporal --> models[Logistic regression, histogram GB, single-modality MLPs, mask-aware fusion MLP]
  models --> cal[Temperature scaling on validation]
  cal --> ens[Deep ensemble and MC dropout]
  ens --> report[Metrics, reliability, ablation, alert ranking]
```

## Modules

| Path | Role |
|---|---|
| `src/data/acquire.py` | Download and cache GBIF, POWER, elevation, populated places. Records URL, query, time, and licence. |
| `src/data/build_dataset.py` | Build the modeling table. |
| `src/data/labels.py` | `simulated` or `real` label source. |
| `src/data/features.py` | Lagged features. Refuses `tw_` columns in the model matrix. |
| `src/data/splits.py` | Temporal gap and whole-cell hold-out. |
| `src/models/forecaster.py` | Mask-aware multimodal MLP. |
| `src/training/loop.py` | CPU training and MC dropout. |
| `src/experiments/run.py` | Writes CSV tables and PNG figures. |

## Proposed field hardware

Not built and not tested. A field deployment could use:

- camera traps
- PIR and acoustic sensor nodes
- a weather station
- a LoRaWAN gateway
- an edge device such as an NVIDIA Jetson or a Raspberry Pi
- a cloud server for storage and model scoring

No MQTT broker, device firmware, or live sensor feed is in this repository. Environmental features in the experiments are NASA POWER reanalysis, not a weather-station feed. Wildlife features are GBIF occurrences, not camera-trap images.

## UML

Use-case, class, and sequence diagrams for the course report can be drawn from the modules above. They are not stored as image files in this repository.

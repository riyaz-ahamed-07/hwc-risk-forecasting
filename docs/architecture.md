# System architecture

## Layers

1. **Data ingestion** — wildlife observations, environmental/IoT streams, spatial context, historical HWC events.
2. **Preprocessing** — alignment on location ± time, normalisation, missing-modality masks.
3. **Modality encoders** — tabular MLPs (vision backbone optional when image tensors available).
4. **Fusion** — concatenation projection with optional modality dropout at train time.
5. **Forecast head** — binary conflict-risk logit → probability.
6. **Calibration / decision support** — ECE monitoring; triage uncertain alerts for human review.

## Hardware / software

See root README §4. Development targets Python 3.10+, PyTorch, scikit-learn. Field concept includes camera traps, weather nodes and GPS-tagged incident logs.

## UML artefacts

Course Review 2 report contains use-case, class and sequence diagrams aligned to these modules (`src/data`, `src/preprocessing`, `src/models`, `src/training`, `src/evaluation`, `src/inference`).

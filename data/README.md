# Data directory

Place licensed, research-permitted datasets here. **Do not commit large binaries or private incident sheets.**

## Expected logical tables (aligned on location ± time)

| Table | Key fields (illustrative) |
|---|---|
| `wildlife_obs.csv` | timestamp, lat, lon, species, source (camera/sighting) |
| `environment.csv` | timestamp, lat, lon, temp_c, rainfall_mm, humidity |
| `spatial_context.csv` | location_id, land_use, dist_forest_km, dist_settlement_km |
| `historical_hwc.csv` | event_id, timestamp, lat, lon, severity, label (0/1) |

## Alignment rule

Join records into windows of size `T` hours and radius `R` km (see `experiments/configurations/default.yaml`).

## Licence checklist

1. Confirm source ownership and research-use permission.
2. Record citation and download date in experiment notes.
3. Keep PII / village-identifying detail out of public forks.

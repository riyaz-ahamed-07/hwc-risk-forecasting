# Data

Large raw API responses live under `data/raw/` and are not committed. Processed tables, the name-free incident extracts, and `provenance.json` are committed so a results table can be rebuilt without calling the APIs again.

## Western Ghats benchmark (synthetic labels)

| Item | Choice |
|---|---|
| Region | Latitude 8.0–15.5, longitude 74.0–78.0 (Western Ghats of Kerala, Tamil Nadu, and Karnataka) |
| Grid | 0.5° cells that have at least one retained GBIF occurrence on or before 2020-12-31 |
| Time | Complete Monday–Sunday weeks inside 2016-01-01 to 2023-12-31 |
| Species | Asian elephant, leopard, tiger, wild boar |
| Label | **Synthetic.** See `label_rule.txt` after a build. Not an observed conflict record. |

Rebuild:

```bash
python3 scripts/download_data.py --config experiments/configurations/default.yaml
```

A second build from the raw cache, without downloading again:

```bash
python3 scripts/download_data.py --config experiments/configurations/default.yaml --skip-download
```

### Sources and licences

Counts, queries, fetch times, and the GBIF per-record licence histogram are in `data/processed/main/provenance.json` after a build. Do not invent a single licence for GBIF: each record keeps the publisher's licence.

- **GBIF Occurrence API** — `https://api.gbif.org/v1/occurrence/search`. Terms: `https://www.gbif.org/terms`. This retrieval is not a DOI-registered GBIF download. Cite GBIF and the `dataset_key` values listed in the provenance file.
- **NASA POWER Daily Point API** — parameters `T2M`, `PRECTOTCORR`, `RH2M`, `WS2M`, community `AG`, time standard UTC. Docs: `https://power.larc.nasa.gov/docs/services/api/temporal/daily/`. Referencing guide: `https://power.larc.nasa.gov/docs/referencing/`. Licence: CC BY 4.0. Required wording: "The data was obtained from National Aeronautics and Space Administration (NASA) Langley Research Center's Prediction Of Worldwide Energy Resources (POWER) project funded through the NASA Earth Science Division."
- **Open-Meteo Elevation API** — `https://api.open-meteo.com/v1/elevation`, Copernicus DEM GLO-90, DOI `10.5270/ESA-c5d3d65`. Attribute Copernicus DEM and Open-Meteo.
- **Natural Earth 1:50m populated places**, v5.1.2. Public domain. Terms: `https://www.naturalearthdata.com/about/terms-of-use/`.

`Sus scrofa` records are not filtered into wild versus domestic animals, because GBIF does not mark that distinction consistently.

## Real-label extracts

These files contain only `latitude`, `longitude`, and `date`. Farmer names, victim names, and village name columns from the source workbooks are not stored here.

### Mudumalai elephant crop raids (primary case study)

Mohanarangan, Ashokkumar (2023). *HUMAN-ELEPHANT CONFLICT: TEMPORAL CHANGES AND ASSOCIATED FACTORS IN THE TROPICAL FOREST OF SOUTHERN INDIA*. Mendeley Data, V1. DOI: `10.17632/nfzgdcw8d4.1`. Licence: CC BY 4.0 (`https://creativecommons.org/licenses/by/4.0/`).

The Mendeley public API and DataCite record list the contributor as Ashokkumar Mohanarangan, published 17 April 2023. The extract is 418 GPS crop-raid points from 15 November 2006 to 21 March 2008 around Mudumalai Tiger Reserve, Nilgiris, Tamil Nadu. A cell-week is positive when at least one of those points falls in it. Weeks without a point, inside a cell that had at least one raid, are recorded zeros. That is the monitoring footprint of this dataset, not a complete survey of the reserve.

Config: `experiments/configurations/mudumalai.yaml`.

### Dudhwa–Pilibhit tiger attacks (secondary case study)

Chatterjee, Mayukh and Kaul, Rahul (2022). *Tiger attacks on humans in and around Dudhwa-Pilibhit Tiger Reserves (2003-2018)*. Harvard Dataverse. DOI `10.7910/DVN/M0LZRI`. Licence: CC0 1.0. Both authors are affiliated with the Wildlife Trust of India in the DataCite record.

The extract committed here has 117 attack latitudes, longitudes, and dates from 17 February 2003 to 3 April 2018. Victim names are not in this repository. Config: `experiments/configurations/dudhwa.yaml`.

## Swapping in another real incident file

Set in the YAML:

```yaml
labels:
  source: real
  path: path/to/incidents.csv
study:
  cell_source: incidents
```

The CSV must have either `latitude`, `longitude`, `date`, or `cell_id` and `week_start` (with an optional `label` column). Then rerun the download script and `python3 -m src.experiments.run --config <file>`. No model code has to change.

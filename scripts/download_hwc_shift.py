#!/usr/bin/env python3
"""Download open conflict tracks and record URL, licence, bytes, and sha256.

Large or credentialed sources are attempted and, on failure, logged. Nothing is invented.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEST = ROOT / "data" / "hwc_shift_raw"
UA = "hwc-risk-forecasting/0.4 (college research; Saveetha Engineering College)"

SOURCES = [
    {
        "name": "akita_kumadas",
        "file": "akita.csv",
        "url": "https://ckan.pref.akita.lg.jp/dataset/f801a10f-f076-47e4-b5a6-0bb5569639e0/resource/0678f9b3-4bf7-4212-9c0e-c0cb9b09b3cf/download/050008_kumadas.csv",
        "licence": "CC BY 4.0",
        "doi": "",
        "note": "Akita Prefecture Kumadas. Licence from the CKAN package metadata.",
    },
    {
        "name": "thailand_hec",
        "file": "thailand_hec.xlsx",
        "url": "https://data.mendeley.com/public-files/datasets/fgcxk9f5fw/files/582f0392-dd7b-440c-916e-122826174af3/file_downloaded",
        "licence": "CC BY 4.0",
        "doi": "10.17632/fgcxk9f5fw.1",
        "note": "Season and year, not a calendar day. Not used as a weekly forecast label.",
    },
    {
        "name": "mudumu",
        "file": "carnivore_attack_incidents.xlsx",
        "url": "https://data.mendeley.com/public-files/datasets/5yjrm3vkj9/files/1c33a9a1-e115-4c65-8d54-1016a981e80f/file_downloaded",
        "licence": "CC BY 4.0",
        "doi": "10.17632/5yjrm3vkj9.1",
        "note": "Conservancy and day. No coordinates in the workbook.",
    },
    {
        "name": "karnataka_leopard",
        "file": "karnataka_leopard.zip",
        "url": "https://zenodo.org/api/records/4933987/files/LeopardMediaReports_Spreadsheets.zip/content",
        "licence": "CC0",
        "doi": "10.5061/dryad.4p7g1",
        "note": "Zenodo mirror of the Dryad leopard media-report archive.",
    },
    {
        "name": "parks_canada",
        "file": "parks_canada_incidents.csv",
        "url": "https://open.canada.ca/data/dataset/743a0b4a-9e33-4b12-981a-9f9fd3dd1680/resource/eaadb900-e1e5-4844-9617-4b8d76f0ea80/download/pca-human-wildlife-coexistence-incidents-detailed-records.csv",
        "licence": "Open Government Licence - Canada",
        "doi": "",
        "note": "English incident extract returned by the open.canada.ca resource URL.",
    },
]


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    log = []
    for source in SOURCES:
        path = DEST / source["file"]
        entry = dict(source)
        cached_ok = path.exists() and path.stat().st_size > 0
        if cached_ok and path.suffix.lower() in {".xlsx", ".xls"} and path.read_bytes()[:2] != b"PK":
            cached_ok = False
        if cached_ok:
            data = path.read_bytes()
            entry.update({"ok": True, "cached": True, "nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        else:
            try:
                data = _get(source["url"], timeout=180)
                path.write_bytes(data)
                entry.update({"ok": True, "cached": False, "nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            except Exception as exc:
                entry.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        log.append(entry)
    # Sources that were not fetched.
    log.append(
        {
            "name": "pretis_bc",
            "url": "https://zenodo.org/records/23913545",
            "licence": "CC BY 4.0",
            "doi": "10.5281/zenodo.23913545",
            "ok": False,
            "error": "Replication zip is about 193 MB. The loader is not pointed at a local extract because the zip was not downloaded.",
        }
    )
    log.append(
        {
            "name": "namibia_hec_patrick",
            "url": "https://zenodo.org/records/15466231",
            "licence": "CC BY 4.0",
            "doi": "10.5281/zenodo.15466231",
            "ok": False,
            "error": "Record metadata lists multi-gigabyte archives. Not downloaded.",
        }
    )
    try:
        page = _get("https://data.csail.mit.edu/movebench/", timeout=30).decode("utf-8", "replace").lower()
        licence = "page reachable; no CC licence string found in the first response" 
        if "cc-by" in page or "creative commons" in page:
            licence = "creative commons string present on the landing page"
        log.append({"name": "movebench", "url": "https://data.csail.mit.edu/movebench/", "ok": False, "licence_check": licence, "error": "Dataset not downloaded. Licence was not confirmed as a redistributable open licence from the landing page."})
    except Exception as exc:
        log.append({"name": "movebench", "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    try:
        _get("https://geodata.myfwc.com/api/search/v1?q=black%20bear%20related%20calls", timeout=30)
        log.append(
            {
                "name": "florida_fwc_bear_calls",
                "url": "https://geodata.myfwc.com/datasets/black-bear-related-calls-in-florida/about",
                "ok": False,
                "licence_check": "Hub search responded. No feature-layer extract was downloaded, and the hub terms were not re-read as a CC licence.",
                "error": "Loader expects a future ArcGIS FeatureServer extract. No rows were saved.",
            }
        )
    except Exception as exc:
        log.append({"name": "florida_fwc_bear_calls", "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    out = ROOT / "data" / "processed" / "hwc_shift" 
    out.mkdir(parents=True, exist_ok=True)
    (out / "fetch_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps([{k: e.get(k) for k in ("name", "ok", "nbytes", "sha256", "error")} for e in log], indent=2))


if __name__ == "__main__":
    main()

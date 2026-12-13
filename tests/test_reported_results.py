"""The README must quote the committed result files, not hand-typed metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import format_mean_std

ROOT = Path(__file__).resolve().parents[1]


def test_readme_quotes_synthetic_rule_and_measured_auc():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    rule = (ROOT / "data" / "processed" / "main" / "label_rule.txt").read_text(encoding="utf-8").strip()
    assert rule in readme
    schema = json.loads((ROOT / "data" / "processed" / "main" / "schema.json").read_text(encoding="utf-8"))
    assert str(schema["n_rows"]) in readme
    assert str(schema["n_cells"]) in readme
    summary = pd.read_csv(ROOT / "experiments" / "results" / "metrics_summary.csv")
    row = summary[
        (summary["model"] == "multimodal_mlp")
        & (summary["split"] == "temporal")
        & (summary["metric"] == "roc_auc")
    ].iloc[0]
    assert format_mean_std(float(row["mean"]), float(row["std"])) in readme
    mud = pd.read_csv(ROOT / "experiments" / "results" / "mudumalai" / "metrics_summary.csv")
    mud_row = mud[
        (mud["model"] == "logistic_regression")
        & (mud["split"] == "temporal")
        & (mud["metric"] == "roc_auc")
    ].iloc[0]
    assert format_mean_std(float(mud_row["mean"]), float(mud_row["std"])) in readme
    assert "Real-label case study" in readme
    assert "10.17632/nfzgdcw8d4.1" in readme
    assert "synthetic" in readme.lower()
    assert "proposed" in readme.lower()
    assert "not observed human-wildlife conflict" in readme.lower() or "not observed human–wildlife conflict" in readme.lower()

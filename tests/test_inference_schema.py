import torch

from src.config import load_config
from src.data.loaders import build_demo_batch
from src.inference.predict import predict_demo
from src.models.forecaster import HWCRiskForecaster


def test_config_has_required_keys():
    cfg = load_config()
    assert "model" in cfg and "train" in cfg and "evaluation" in cfg


def test_forecaster_forward_shape():
    cfg = load_config()
    m = cfg["model"]
    batch = build_demo_batch(
        batch_size=5,
        wildlife_dim=m["wildlife_dim"],
        environment_dim=m["environment_dim"],
        spatial_dim=m["spatial_dim"],
        historical_dim=m["historical_dim"],
    )
    model = HWCRiskForecaster(
        wildlife_dim=m["wildlife_dim"],
        environment_dim=m["environment_dim"],
        spatial_dim=m["spatial_dim"],
        historical_dim=m["historical_dim"],
        fusion_hidden=m["fusion_hidden"],
    )
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(batch["wildlife"]),
            torch.from_numpy(batch["environment"]),
            torch.from_numpy(batch["spatial"]),
            torch.from_numpy(batch["historical"]),
        )
    assert tuple(logits.shape) == (5,)


def test_predict_demo_schema():
    out = predict_demo()
    assert "risk_scores" in out
    assert len(out["risk_scores"]) == out["n_samples"]
    assert all(0.0 <= s <= 1.0 for s in out["risk_scores"])

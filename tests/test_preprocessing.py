import numpy as np

from src.preprocessing.pipeline import apply_modality_mask, normalise_features


def test_normalise_constant_column_finite():
    x = np.ones((10, 3), dtype=np.float32)
    z = normalise_features(x)
    assert np.isfinite(z).all()


def test_modality_mask_zeros_wildlife():
    features = {
        "wildlife": np.ones((4, 8), dtype=np.float32),
        "environment": np.ones((4, 4), dtype=np.float32),
        "spatial": np.ones((4, 4), dtype=np.float32),
        "historical": np.ones((4, 4), dtype=np.float32),
    }
    mask = np.ones((4, 4), dtype=np.float32)
    mask[:, 0] = 0.0
    out = apply_modality_mask(features, mask)
    assert np.allclose(out["wildlife"], 0.0)
    assert np.allclose(out["environment"], 1.0)

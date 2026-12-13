import numpy as np

from src.evaluation.calibration import expected_calibration_error
from src.evaluation.metrics import binary_metrics


def test_binary_metrics_range():
    y = np.array([0, 1, 0, 1, 1, 0])
    p = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3])
    m = binary_metrics(y, p)
    for k in ("f1", "precision", "recall", "roc_auc", "pr_auc"):
        assert 0.0 <= m[k] <= 1.0


def test_ece_perfectly_calibrated_toy():
    y = np.array([0.0, 0.0, 1.0, 1.0])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    ece = expected_calibration_error(y, p, n_bins=4)
    assert ece < 1e-6

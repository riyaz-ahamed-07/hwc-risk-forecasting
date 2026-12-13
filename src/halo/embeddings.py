"""Pluggable cell embeddings.

Hand-built features are the default. A cached `.npy` file can replace or
append foundation-model tokens. AlphaEarth, SatCLIP, Presto, and Prithvi are
not downloaded here: they need Earth Engine or a GPU. See
`notebooks/halo_net_colab.ipynb`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class EmbeddingSource:
    name = "base"

    def available(self) -> bool:
        return True

    def load(self, n_rows: int) -> np.ndarray | None:
        return None


class CachedNpyEmbeddings(EmbeddingSource):
    def __init__(self, path: str | Path, name: str) -> None:
        self.path = Path(path)
        self.name = name

    def available(self) -> bool:
        return self.path.exists()

    def load(self, n_rows: int) -> np.ndarray | None:
        if not self.available():
            return None
        values = np.load(self.path)
        if values.shape[0] != n_rows:
            raise ValueError(f"{self.name} has {values.shape[0]} rows, expected {n_rows}")
        return values.astype(np.float32)


FOUNDATION_MODELS = (
    "alphaearth",
    "satclip",
    "presto",
    "prithvi",
    "climax",
    "geoclip",
)


def foundation_status(cache_dir: str | Path) -> dict[str, str]:
    cache = Path(cache_dir)
    status = {}
    for name in FOUNDATION_MODELS:
        path = cache / f"{name}.npy"
        if path.exists():
            status[name] = f"cached:{path}"
        else:
            status[name] = "not available in this run; export on Colab or Earth Engine and point CachedNpyEmbeddings at the npy file"
    return status

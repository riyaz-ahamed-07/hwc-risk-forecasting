#!/usr/bin/env python3
"""Download cached sources and build the modeling table for one config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data.acquire import download_all
from src.data.build_dataset import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GBIF, NASA POWER, elevation and places")
    parser.add_argument("--config", default=None)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if not args.skip_download:
        download_all(cfg)
    build_dataset(cfg)


if __name__ == "__main__":
    main()

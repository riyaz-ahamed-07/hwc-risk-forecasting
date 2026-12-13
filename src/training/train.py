"""Experiment entry alias. Epochs come from the config with no hidden cap."""

from __future__ import annotations

import argparse
from typing import Any


def configured_epochs(cfg: dict[str, Any], override: int | None = None) -> int:
    if override is not None:
        return int(override)
    return int(cfg["train"]["epochs"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HWC forecasting experiment")
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    from src.experiments.run import run_experiments

    run_experiments(args.config, epochs_override=args.epochs)


if __name__ == "__main__":
    main()

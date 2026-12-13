#!/usr/bin/env python3
"""Run one configured experiment and write experiments/results artifacts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.run import main

if __name__ == "__main__":
    main()

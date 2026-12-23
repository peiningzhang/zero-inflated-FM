#!/usr/bin/env python3
"""Deprecated wrapper — use scripts/diagnostic/meps_tabcascade_knn_proxy.py."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "diagnostic" / "meps_tabcascade_knn_proxy.py"
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")

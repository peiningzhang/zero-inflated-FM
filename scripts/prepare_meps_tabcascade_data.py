#!/usr/bin/env python3
"""Export MEPS HC-243 to TabCascade raw CSV format."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DTA = ROOT / "data" / "meps" / "h243.dta"
OUT_DIR = ROOT / "external" / "tabcascade" / "data" / "raw" / "meps"

FEATURES = ["AGE22X", "SEX", "RACEV1X", "POVCAT22", "INSCOV22", "REGION22"]
TARGET = "TOTEXP22"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dta", type=Path, default=DEFAULT_DTA)
    p.add_argument("--out", type=Path, default=OUT_DIR / "meps.csv")
    args = p.parse_args()

    df = pd.read_stata(args.dta, columns=FEATURES + [TARGET])
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").fillna(0).clip(lower=0)
    df = df.dropna(subset=FEATURES)

    for c in ["SEX", "RACEV1X", "POVCAT22", "INSCOV22", "REGION22"]:
        df[c] = df[c].astype(str)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")
    print(f"zero_rate(TOTEXP22)={float((df[TARGET] <= 0).mean()):.4f}")


if __name__ == "__main__":
    main()

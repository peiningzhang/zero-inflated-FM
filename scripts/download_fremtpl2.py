#!/usr/bin/env python3
"""Download freMTPL2 and build one row per policy with aggregate claim amount."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "fremtpl2" / "fremtpl2_policy_claims.parquet"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    freq = fetch_openml(data_id=41214, as_frame=True, parser="auto").frame.copy()
    sev = fetch_openml(data_id=41215, as_frame=True, parser="auto").frame.copy()
    freq["IDpol"] = pd.to_numeric(freq["IDpol"]).astype("int64")
    sev["IDpol"] = pd.to_numeric(sev["IDpol"]).astype("int64")
    sev["ClaimAmount"] = pd.to_numeric(sev["ClaimAmount"], errors="coerce").fillna(0)

    aggregate = (
        sev.groupby("IDpol", as_index=False)["ClaimAmount"]
        .sum()
        .rename(columns={"ClaimAmount": "TotalClaimAmount"})
    )
    merged = freq.merge(aggregate, on="IDpol", how="left", validate="one_to_one")
    merged["TotalClaimAmount"] = merged["TotalClaimAmount"].fillna(0).clip(lower=0)

    # ClaimNb is an outcome-derived field and must not enter the model features.
    columns = [
        "IDpol",
        "Exposure",
        "Area",
        "VehPower",
        "VehAge",
        "DrivAge",
        "BonusMalus",
        "VehBrand",
        "VehGas",
        "Density",
        "Region",
        "TotalClaimAmount",
    ]
    merged = merged[columns]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(args.out, index=False)

    y = merged["TotalClaimAmount"].to_numpy(dtype=np.float64)
    pos = y[y > 0]
    meta = {
        "source": {
            "frequency_openml_id": 41214,
            "severity_openml_id": 41215,
        },
        "aggregation": "sum ClaimAmount by IDpol; left join to frequency policy table",
        "n_policies": int(len(merged)),
        "n_positive": int((y > 0).sum()),
        "zero_rate": float((y == 0).mean()),
        "positive_quantiles": {
            str(q): float(np.quantile(pos, q)) for q in (0.5, 0.9, 0.95, 0.99)
        },
        "positive_max": float(pos.max()),
        "excluded_leakage_columns": ["ClaimNb", "IDpol"],
        "output": str(args.out.relative_to(ROOT)),
    }
    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()

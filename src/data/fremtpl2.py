"""freMTPL2 policy-level aggregate claim amount loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARQUET = ROOT / "data" / "fremtpl2" / "fremtpl2_policy_claims.parquet"

TARGET = "TotalClaimAmount"
CAT_FEATURES = ["Area", "VehBrand", "VehGas", "Region"]
CONT_FEATURES = [
    "Exposure",
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "Density",
]
FEATURES = CAT_FEATURES + CONT_FEATURES


def load_fremtpl2_frame(parquet_path: Path | str | None = None) -> pd.DataFrame:
    path = Path(parquet_path or DEFAULT_PARQUET)
    if not path.exists():
        raise FileNotFoundError(
            f"freMTPL2 policy aggregate not found at {path}; "
            "run scripts/download_fremtpl2.py first"
        )
    df = pd.read_parquet(path)
    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"freMTPL2 cache is missing columns: {missing}")
    df = df[FEATURES + [TARGET]].copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").fillna(0).clip(lower=0)
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CAT_FEATURES,
            ),
            (
                "cont",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                    ]
                ),
                CONT_FEATURES,
            ),
        ]
    )


def prepare_fremtpl2_arrays(
    parquet_path: Path | str | None = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
    max_samples: int | None = None,
) -> dict[str, np.ndarray]:
    df = load_fremtpl2_frame(parquet_path)
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed)

    y = df[TARGET].to_numpy(dtype=np.float32)
    x_df = df[FEATURES]

    x_train, x_tmp, y_train, y_tmp = train_test_split(
        x_df,
        y,
        test_size=test_size + val_size,
        random_state=seed,
    )
    rel_val = val_size / (test_size + val_size)
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp,
        y_tmp,
        test_size=1 - rel_val,
        random_state=seed,
    )

    pre = build_preprocessor()
    x_train = pre.fit_transform(x_train).astype(np.float32)
    x_val = pre.transform(x_val).astype(np.float32)
    x_test = pre.transform(x_test).astype(np.float32)

    return {
        "train": (x_train, y_train),
        "val": (x_val, y_val),
        "test": (x_test, y_test),
        "x_dim": x_train.shape[1],
        "preprocessor": pre,
    }

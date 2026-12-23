"""NMES 1988 physician visits loader (TabCascade raw CSV)."""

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
DEFAULT_CSV = ROOT / "external" / "tabcascade" / "data" / "raw" / "nmes" / "NMES1988.csv"

TARGET = "visits"
CAT_FEATURES = [
    "employed",
    "insurance",
    "medicaid",
    "adl",
    "region",
    "afam",
    "gender",
    "married",
    "health",
]
CONT_FEATURES = ["age", "income"]
INT_FEATURES = ["ovisits", "nvisits", "novisits", "emergency"]
DEQUANT_FEATURES = ["hospital", "chronic", "school"]
FEATURES = CAT_FEATURES + CONT_FEATURES + INT_FEATURES + DEQUANT_FEATURES


def load_nmes_frame(csv_path: Path | None = None) -> pd.DataFrame:
    path = Path(csv_path or DEFAULT_CSV)
    if not path.exists():
        raise FileNotFoundError(f"NMES file not found at {path}")
    df = pd.read_csv(path)
    use = [c for c in FEATURES + [TARGET] if c in df.columns]
    df = df[use].copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").fillna(0).clip(lower=0)
    df = df.dropna(subset=FEATURES)
    return df


def build_preprocessor() -> ColumnTransformer:
    cat = [c for c in CAT_FEATURES if c in FEATURES]
    cont = [c for c in CONT_FEATURES if c in FEATURES]
    ints = [c for c in INT_FEATURES if c in FEATURES]
    dequant = [c for c in DEQUANT_FEATURES if c in FEATURES]
    return ColumnTransformer(
        [
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat,
            ),
            (
                "cont",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                cont,
            ),
            ("int", Pipeline([("imp", SimpleImputer(strategy="median"))]), ints),
            ("dequant", Pipeline([("imp", SimpleImputer(strategy="median"))]), dequant),
        ]
    )


def prepare_nmes_arrays(
    csv_path: Path | None = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
    max_samples: int | None = None,
) -> dict[str, np.ndarray]:
    df = load_nmes_frame(csv_path)
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed)

    y = df[TARGET].to_numpy(dtype=np.float32)
    x_df = df[FEATURES]

    x_train, x_tmp, y_train, y_tmp = train_test_split(
        x_df, y, test_size=test_size + val_size, random_state=seed
    )
    rel_val = val_size / (test_size + val_size)
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp, y_tmp, test_size=1 - rel_val, random_state=seed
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

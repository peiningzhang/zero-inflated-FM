#!/usr/bin/env python3
"""Download MEPS HC-243 and precipitation series."""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MEPS_DIR = ROOT / "data" / "meps"
PRECIP_DIR = ROOT / "data" / "precip"

MEPS_ZIP_URL = "https://meps.ahrq.gov/mepsweb/data_files/pufs/h243/h243dta.zip"
PRECIP_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv"


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"exists: {dest}")
        return
    print(f"downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    MEPS_DIR.mkdir(parents=True, exist_ok=True)
    PRECIP_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = MEPS_DIR / "h243dta.zip"
    download(MEPS_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(MEPS_DIR)
    print(f"MEPS extracted to {MEPS_DIR / 'h243.dta'}")

    download(PRECIP_URL, PRECIP_DIR / "daily-min-temperatures.csv")
    print("done")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Build a training-data Zarr store for a time range.

Examples:
  # 3-hour local test on the Mac
  python scripts/build_month.py 2023-01-15T12:00 2023-01-15T15:00 data/zarr/test.zarr
  # Full month on EC2, straight to S3
  python scripts/build_month.py 2023-01-01 2023-02-01 s3://cavu-wx-rgz2b4/zarr/2023-01.zarr --workers 16

Station histories are read from --iem-dir (default data/raw/iem, files *_YYYY-MM_*.csv
matching the start month, plus the long 2022-10_2026-10 files for target stations).
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windsock import build  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("start")
    ap.add_argument("end")
    ap.add_argument("out")
    ap.add_argument("--iem-dir", default=str(ROOT / "data/raw/iem"))
    ap.add_argument("--hrrr-static", default=str(ROOT / "data/raw/hrrr/hrrr_20230115T00_static.grib2"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Use the month-specific crop files where present; fall back to long target-station files.
    month = a.start[:7]
    files = {}
    for p in sorted(Path(a.iem_dir).glob("*.csv")):
        sid, rest = p.stem.split("_", 1)
        if rest.startswith(month) or (rest == "2022-10_2026-10" and sid not in files):
            files[sid] = p
    with tempfile.TemporaryDirectory() as d:
        for sid, p in files.items():
            (Path(d) / f"{sid}.csv").symlink_to(p.resolve())
        t = time.time()
        build.build(a.start, a.end, a.out, d, a.hrrr_static, str(ROOT / "config/stations.csv"), a.workers)
        logging.info("elapsed %.1f min", (time.time() - t) / 60)


if __name__ == "__main__":
    main()

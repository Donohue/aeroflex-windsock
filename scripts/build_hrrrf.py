#!/usr/bin/env python3
"""
Build the HRRR forecast companion store for a month store (windsock.build.build_hrrr_forecasts):
forecast hours 1-8 of every hourly run, for the samples' "HRRR forecast at the valid
time" input. Same start/end as the month store; written as zarr/hrrrf/YYYY-MM.zarr.

Examples:
  python scripts/build_hrrrf.py 2023-01-15T12:00 2023-01-15T15:00 data/zarr/hrrrf/test.zarr --workers 4
  python scripts/build_hrrrf.py 2023-01-01 2023-02-01 /tmp/hrrrf/2023-01.zarr --workers 16
"""

from __future__ import annotations

import argparse
import logging
import sys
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
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t = time.time()
    failed = build.build_hrrr_forecasts(a.start, a.end, a.out, a.workers)
    logging.info("elapsed %.1f min", (time.time() - t) / 60)
    sys.exit(0)


if __name__ == "__main__":
    main()

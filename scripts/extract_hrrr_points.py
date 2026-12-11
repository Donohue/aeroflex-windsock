#!/usr/bin/env python3
"""
Extract HRRR forecasts at station points from the hrrrzarr archive (s3://hrrrzarr,
University of Utah). Each forecast array is chunked (48 leads, 150, 150), so reading
a station's column fetches one tile per variable; our 53 output-box stations sit
in 3 tiles.

Output: one CSV per month, rows (init, lead_h, station, t, td, u, v, gust) in SI
units (K, m/s), for leads 1..MAX_LEAD. The hrrrzarr grid matches the GRIB2 grid
exactly (checked at 12N), so stations use our HRRR (i, j) indices directly.

Usage:
  uv run --with zarr --with numcodecs --with s3fs --with numpy --with pandas --with pyproj \
    scripts/extract_hrrr_points.py 2024-10-01 2025-10-01 data/baselines/hrrr_points
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windsock import grid as G  # noqa: E402

MAX_LEAD = 8
VARS = {  # our name -> hrrrzarr level/variable
    "t": ("2m_above_ground", "TMP"),
    "td": ("2m_above_ground", "DPT"),
    "u": ("10m_above_ground", "UGRD"),
    "v": ("10m_above_ground", "VGRD"),
    "gust": ("surface", "GUST"),
}
# --extra: fields that say whether strong wind aloft will mix down to the surface
# (gust work). Written as hrrr_extra_YYYY-MM.csv.gz, same rows as hrrr_points.
EXTRA = {
    "wmax10": ("10m_above_ground", "WIND_1hr_max_fcst"),  # max 10 m wind in the past hour
    "u80": ("80m_above_ground", "UGRD"),
    "v80": ("80m_above_ground", "VGRD"),
    "u925": ("925mb", "UGRD"),
    "v925": ("925mb", "VGRD"),
    "t925": ("925mb", "TMP"),
    "u850": ("850mb", "UGRD"),
    "v850": ("850mb", "VGRD"),
    "t850": ("850mb", "TMP"),
    "hpbl": ("surface", "HPBL"),     # boundary-layer depth (m)
    "fricv": ("surface", "FRICV"),   # friction velocity (m/s)
    "cape": ("surface", "CAPE"),
    "refc": ("entire_atmosphere", "REFC"),  # composite reflectivity (dBZ)
}
log = logging.getLogger("hrrr_points")


def station_points():
    rows = [r for r in csv.DictReader(open(ROOT / "config/stations.csv")) if r["in_output"] == "True"]
    lat = np.array([float(r["lat"]) for r in rows])
    lon = np.array([float(r["lon"]) for r in rows])
    fi, fj = G.hrrr_index(lat, lon)
    return [r["sid"] for r in rows], np.round(fj).astype(int), np.round(fi).astype(int)


def make_reader(VARS):
    import s3fs
    import zarr

    fs = s3fs.S3FileSystem(anon=True)
    j0 = i0 = None

    def read(init: dt.datetime, sids, jj, ii) -> pd.DataFrame | None:
        nonlocal j0, i0
        base = f"hrrrzarr/sfc/{init:%Y%m%d}/{init:%Y%m%d_%H}z_fcst.zarr"
        # Read the bounding box of all stations once per variable (spans the 3 tiles).
        jlo, jhi, ilo, ihi = jj.min(), jj.max() + 1, ii.min(), ii.max() + 1
        cols = {}
        first = next(iter(VARS))
        for name, (level, var) in VARS.items():
            path = f"{base}/{level}/{var}/{level}/{var}"
            try:
                arr = zarr.open_array(zarr.storage.FsspecStore(fs, path=path, read_only=True), mode="r", zarr_format=2)
                n = min(MAX_LEAD, arr.shape[0])
                box = arr[:n, jlo:jhi, ilo:ihi]
            except Exception as e:  # missing run or variable
                log.debug("%s %s: %s", init, name, e)
                return None if name == first else _fill(cols, name, None)
            cols[name] = box[:, jj - jlo, ii - ilo]  # (lead, station)
        n = cols[first].shape[0]
        out = []
        for k in range(n):
            for s, sid in enumerate(sids):
                out.append([init, k + 1, sid] + [float(cols[c][k, s]) if cols.get(c) is not None else np.nan for c in VARS])
        return pd.DataFrame(out, columns=["init", "lead_h", "station", *VARS])

    return read


def _fill(cols, name, _):
    cols[name] = None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start")
    ap.add_argument("end")
    ap.add_argument("outdir")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--extra", action="store_true", help="extract the EXTRA gust fields instead")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sids, jj, ii = station_points()
    fields = EXTRA if a.extra else VARS
    prefix = "hrrr_extra" if a.extra else "hrrr_points"
    read = make_reader(fields)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    # Issue times start at `start`; with 1 h latency the first run needed is start - 1 h.
    inits = pd.date_range(pd.Timestamp(a.start) - pd.Timedelta(hours=1), pd.Timestamp(a.end), freq="h", inclusive="left")
    for month, group in pd.Series(inits, index=inits).groupby(inits.to_period("M")):
        path = out / f"{prefix}_{month}.csv.gz"
        if path.exists():
            log.info("%s exists", path.name)
            continue
        t = time.time()
        with ThreadPoolExecutor(a.threads) as ex:
            frames = list(ex.map(lambda x: read(x.to_pydatetime(), sids, jj, ii), group))
        ok = [f for f in frames if f is not None]
        if ok:
            pd.concat(ok).to_csv(path, index=False, float_format="%.3f")
        log.info("%s: %d/%d runs in %.0fs", month, len(ok), len(group), time.time() - t)


if __name__ == "__main__":
    main()

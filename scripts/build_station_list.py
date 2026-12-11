#!/usr/bin/env python3
"""
Build the station table for the model grid from IEM network metadata.

Input:  data/raw/iem/networks/*_ASOS.geojson (IEM /geojson/network/<NET>.geojson)
Output: config/stations.csv, one row per station inside DOMAIN, with its grid
        cells and whether it falls in the 12N crop (inputs) and output box (targets).

Stations whose IEM archive ended before the training period starts, or began
after it ends, are dropped. The role column (target / holdout / exclude) is
filled in later, once each station's record has been checked.

Usage:
  uv run --with pyproj --with numpy --with pandas scripts/build_station_list.py
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windsock import grid as G  # noqa: E402

PERIOD_START, PERIOD_END = "2022-10-01", "2026-10-01"


def main() -> None:
    rows = []
    for path in sorted(glob.glob(str(ROOT / "data/raw/iem/networks/*_ASOS.geojson"))):
        for f in json.load(open(path))["features"]:
            p = f["properties"]
            lon, lat = f["geometry"]["coordinates"][:2]
            rows.append({
                "sid": p["sid"], "name": p.get("sname"), "network": p.get("network"),
                "state": p.get("state"), "country": p.get("country"),
                "lat": lat, "lon": lon, "elevation_m": p.get("elevation"),
                "archive_begin": p.get("archive_begin"), "archive_end": p.get("archive_end"),
            })
    df = pd.DataFrame(rows).drop_duplicates("sid")
    n_all = len(df)

    begin = pd.to_datetime(df["archive_begin"], errors="coerce")
    end = pd.to_datetime(df["archive_end"], errors="coerce")
    active = begin.notna() & (begin < PERIOD_END) & (end.isna() | (end > PERIOD_START))
    df = df[active].copy()

    for g, col in ((G.DOMAIN, "domain"), (G.CROP_12N, "crop"), (G.OUTPUT_12N, "output")):
        ix, iy = g.cell_of(df["lat"].to_numpy(), df["lon"].to_numpy())
        df[f"{col}_ix"], df[f"{col}_iy"] = ix, iy
        df[f"in_{col}"] = ix >= 0
    df = df[df["in_domain"]].drop(columns="in_domain")

    # Distance from 12N, for sorting and quick reading
    x, y = G.lonlat_to_xy(df["lon"].to_numpy(), df["lat"].to_numpy())
    x0, y0 = G.lonlat_to_xy(G.CENTER_12N[1], G.CENTER_12N[0])
    df["km_from_12n"] = np.hypot(np.asarray(x) - x0, np.asarray(y) - y0).round(1) / 1000
    df["km_from_12n"] = df["km_from_12n"].round(1)
    df["role"] = ""

    df = df.sort_values("km_from_12n").reset_index(drop=True)
    out = ROOT / "config/stations.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)

    shared = df.groupby(["domain_ix", "domain_iy"]).size()
    print(f"{n_all} IEM stations read; {active.sum()} active in {PERIOD_START}..{PERIOD_END}")
    print(f"in domain: {len(df)} | in 12N crop: {int(df['in_crop'].sum())} | in output box: {int(df['in_output'].sum())}")
    print(f"domain cells holding 2+ stations: {int((shared > 1).sum())}")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

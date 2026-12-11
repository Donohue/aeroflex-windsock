#!/usr/bin/env python3
"""
Assign a role to each target-region station in config/stations.csv.

Roles (output box only for now; other stations are inputs and keep role ""):
  exclude  record too patchy: train coverage < 50% or test coverage < 70%
  holdout  never used in training, as input or target. Scored on the test year
           to measure how well the model generalizes to places it hasn't seen.
           About 15% of usable stations, spread around 12N by bearing.
  target   everything else

The named scoring sites (12N, FWN, MMU) are always targets.
Holdout selection is deterministic: sort usable stations by bearing from 12N,
then take every 7th, starting at the 4th. Once training starts, don't change it.

Input: data/station_quality_output.csv (hourly coverage per split, from
check_station_record.summarize). Usage:
  uv run --with pyproj --with numpy --with pandas scripts/assign_roles.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windsock import grid as G  # noqa: E402

NAMED = {"12N", "FWN", "MMU"}


def main() -> None:
    st = pd.read_csv(ROOT / "config/stations.csv", keep_default_na=False)
    q = pd.read_csv(ROOT / "data/station_quality_output.csv")
    q = q.set_index("sid")

    out = st[st["in_output"].astype(str) == "True"].copy()
    cov = q.loc[out["sid"], ["cov_train", "cov_validate", "cov_test"]].to_numpy()
    out[["cov_train", "cov_validate", "cov_test"]] = cov.round(3)

    usable = (out["cov_train"] >= 0.5) & (out["cov_test"] >= 0.7)
    out["role"] = np.where(usable, "target", "exclude")

    x, y = G.lonlat_to_xy(out["lon"].to_numpy(), out["lat"].to_numpy())
    x0, y0 = G.lonlat_to_xy(G.CENTER_12N[1], G.CENTER_12N[0])
    out["bearing"] = (np.degrees(np.arctan2(np.asarray(x) - x0, np.asarray(y) - y0)) + 360) % 360
    pool = out[usable & ~out["sid"].isin(NAMED)].sort_values("bearing")
    holdout = pool["sid"].iloc[3::7]
    out.loc[out["sid"].isin(holdout), "role"] = "holdout"

    st = st.drop(columns=[c for c in ("cov_train", "cov_validate", "cov_test") if c in st])
    st = st.merge(out[["sid", "cov_train", "cov_validate", "cov_test"]], on="sid", how="left")
    st = st.set_index("sid")
    st.loc[out["sid"], "role"] = out.set_index("sid")["role"]
    st.reset_index().to_csv(ROOT / "config/stations.csv", index=False)

    counts = out["role"].value_counts().to_dict()
    print("roles in output box:", counts)
    for role in ("holdout", "exclude"):
        r = out[out["role"] == role].sort_values("km_from_12n")
        print(f"{role}: " + ", ".join(f"{s} ({b:.0f}°, {d:.0f} km)" for s, b, d in zip(r.sid, r.bearing, r.km_from_12n)))


if __name__ == "__main__":
    main()

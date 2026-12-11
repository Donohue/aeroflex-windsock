#!/usr/bin/env python3
"""
Summarize how usable a station's METAR record is for training and scoring.

Input: IEM ASOS CSV downloads (asos.py, format=onlycomma, missing=M), one
file per station, e.g. data/raw/iem/12N_2022-10_2026-10.csv.

For each station and each split (train / validate / test) it reports:
  - hourly coverage: share of clock hours with at least one report
  - per-field availability within those reports (temp, dewpoint, wind, gust, pressure)
  - gust reporting: how often a gust is reported when sustained wind >= 10 kt
  - calm share and the longest gap between reports
  - visibility/sky groups present in the raw METAR (needed for ceiling/vis targets later)

Usage:
  uv run --with pandas scripts/check_station_record.py data/raw/iem/*.csv
"""

from __future__ import annotations

import re
import sys

import pandas as pd

SPLITS = {
    "train": ("2022-10-01", "2024-10-01"),
    "validate": ("2024-10-01", "2025-10-01"),
    "test": ("2025-10-01", "2026-10-01"),
}

VIS_RE = re.compile(r"\s\d{1,2}SM\s|\s\d/\dSM\s|\sM1/4SM\s")
SKY_RE = re.compile(r"\s(?:CLR|SKC|FEW\d{3}|SCT\d{3}|BKN\d{3}|OVC\d{3}|VV\d{3})")


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["M"], keep_default_na=False, low_memory=False)
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    for c in ("tmpf", "dwpf", "sknt", "drct", "gust", "alti", "mslp"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("valid").reset_index(drop=True)


def summarize(df: pd.DataFrame, start: str, end: str) -> dict:
    t0, t1 = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    d = df[(df["valid"] >= t0) & (df["valid"] < t1)]
    n_hours = int((t1 - t0) / pd.Timedelta(hours=1))
    if d.empty:
        return {"reports": 0, "hour_coverage": 0.0}
    hours = d["valid"].dt.floor("h").nunique()
    gaps = d["valid"].diff().dropna()
    windy = d[d["sknt"] >= 10]
    metar = d["metar"].fillna("")
    biggest = gaps.idxmax() if len(gaps) else None
    return {
        "reports": len(d),
        "hour_coverage": hours / n_hours,
        "temp_ok": d["tmpf"].notna().mean(),
        "dewp_ok": d["dwpf"].notna().mean(),
        "wind_ok": d["sknt"].notna().mean(),
        "pres_ok": d["alti"].notna().mean(),
        "calm_share": (d["sknt"] == 0).mean(),
        "windy_reports": len(windy),
        "gust_when_windy": windy["gust"].notna().mean() if len(windy) else float("nan"),
        "gust_reports": int(d["gust"].notna().sum()),
        "max_gust_kt": d["gust"].max(),
        "longest_gap_h": gaps.max() / pd.Timedelta(hours=1) if len(gaps) else float("nan"),
        "longest_gap_start": str(d.loc[biggest - 1, "valid"]) if biggest is not None else "",
        "gaps_over_6h": int((gaps > pd.Timedelta(hours=6)).sum()),
        "has_vis": metar.str.contains(VIS_RE).mean(),
        "has_sky": metar.str.contains(SKY_RE).mean(),
        "maint_flag": metar.str.contains(r"\$\s*$").mean(),
    }


def main(paths: list[str]) -> None:
    rows = []
    for p in paths:
        df = load(p)
        sid = df["station"].iloc[0]
        for split, (a, b) in SPLITS.items():
            rows.append({"station": sid, "split": split, **summarize(df, a, b)})
    out = pd.DataFrame(rows).set_index(["station", "split"])
    pct = ["hour_coverage", "temp_ok", "dewp_ok", "wind_ok", "pres_ok", "calm_share",
           "gust_when_windy", "has_vis", "has_sky", "maint_flag"]
    show = out.copy()
    for c in pct:
        show[c] = (show[c] * 100).round(1)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(show.drop(columns=["longest_gap_start"]).to_string())
    print("\nLongest gap per station/split starts at:")
    print(out["longest_gap_start"].to_string())


if __name__ == "__main__":
    main(sys.argv[1:])

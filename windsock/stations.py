"""
Station observations: QC, unit conversion, gridding (model inputs) and point
targets.

Inputs: at time T, each station contributes its latest report in (T - INPUT_WINDOW, T],
placed in its grid cell (averaged if a cell has several stations), plus a
presence mask. Holdout and excluded stations are never inputs.

Targets: at time T, each target/holdout station's report nearest to T within
TARGET_TOLERANCE.

Channels (SI units):
  t     air temperature (K)
  td    dewpoint (K)
  u, v  wind components (m/s), meteorological convention (u>0 from the west)
  gust  gust if reported, else sustained speed (m/s). Gust reporting rules differ
        by station type, so "no gust" means "no significant gust" here.
  p     altimeter setting (hPa)
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from windsock import grid as G

CHANNELS = ["t", "td", "u", "v", "gust", "p"]
INPUT_WINDOW = pd.Timedelta(minutes=60)
TARGET_TOLERANCE = pd.Timedelta(minutes=15)
KT = 0.514444  # m/s per knot


def load_reports(paths) -> pd.DataFrame:
    frames = []
    for p in paths:
        d = pd.read_csv(p, na_values=["M"], keep_default_na=False, low_memory=False)
        if not d.empty:
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    for c in ("tmpf", "dwpf", "sknt", "drct", "gust", "alti"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values(["valid", "station"]).reset_index(drop=True)


def qc(df: pd.DataFrame) -> pd.DataFrame:
    """Blank out physically implausible fields. Returns a copy with a qc_flags count column."""
    d = df.copy()
    flags = pd.Series(0, index=d.index)

    def blank(mask, cols):
        nonlocal flags
        mask = mask.fillna(False)
        flags += mask.astype(int)
        d.loc[mask, cols] = np.nan

    blank(~d["tmpf"].between(-60, 125) & d["tmpf"].notna(), ["tmpf", "dwpf"])
    blank(~d["dwpf"].between(-70, 90) & d["dwpf"].notna(), ["dwpf"])
    blank(d["dwpf"] > d["tmpf"] + 0.5, ["dwpf"])
    blank(~d["sknt"].between(0, 120) & d["sknt"].notna(), ["sknt", "drct", "gust"])
    blank(~d["drct"].between(0, 360) & d["drct"].notna(), ["drct"])
    bad_gust = d["gust"].notna() & (
        (d["gust"] < d["sknt"]) | (d["gust"] > 120) | (d["gust"] - d["sknt"] > 50)
    )
    blank(bad_gust, ["gust"])
    blank(~d["alti"].between(27.5, 31.5) & d["alti"].notna(), ["alti"])
    d["qc_flags"] = flags
    return d


def to_si(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"station": df["station"], "valid": df["valid"]})
    out["t"] = (df["tmpf"] - 32) * 5 / 9 + 273.15
    out["td"] = (df["dwpf"] - 32) * 5 / 9 + 273.15
    speed = df["sknt"] * KT
    rad = np.radians(df["drct"])
    calm = df["sknt"] == 0
    out["u"] = np.where(calm, 0.0, -speed * np.sin(rad))  # NaN when direction is variable/missing
    out["v"] = np.where(calm, 0.0, -speed * np.cos(rad))
    out["speed"] = speed
    out["gust"] = np.where(df["gust"].notna(), df["gust"] * KT, speed)
    out["p"] = df["alti"] * 33.8639
    return out


def _asof(obs: pd.DataFrame, times: pd.DatetimeIndex, stations, direction: str, tolerance) -> pd.DataFrame:
    """For every (time, station), the report chosen by merge_asof."""
    grid = pd.MultiIndex.from_product([times, stations], names=["valid", "station"]).to_frame(index=False)
    grid = grid.sort_values("valid")
    o = obs[obs["station"].isin(stations)].sort_values("valid")
    o = o.rename(columns={"valid": "obs_time"})
    o["valid"] = o["obs_time"]
    m = pd.merge_asof(grid, o, on="valid", by="station", direction=direction, tolerance=tolerance)
    if direction == "backward":
        # merge_asof's window is inclusive at both ends; inputs use (T - window, T]
        old = (m["valid"] - m["obs_time"]) >= tolerance
        m.loc[old, CHANNELS + ["obs_time"]] = np.nan
    return m


def grid_inputs(
    obs: pd.DataFrame, times: pd.DatetimeIndex, station_table: pd.DataFrame, target: G.Grid = G.DOMAIN
) -> np.ndarray:
    """
    Gridded station inputs: (len(times), len(CHANNELS) + 1, ny, nx) float32.
    The last channel is the presence mask (1 where any input station reported).
    Each channel is NaN where its value is missing, so masks per channel can be derived.
    """
    st = station_table[~station_table["role"].isin(["holdout", "exclude"])]
    ix, iy = target.cell_of(st["lat"].to_numpy(), st["lon"].to_numpy())
    st = st.assign(ix=ix, iy=iy)
    st = st[st["ix"] >= 0]
    cell = dict(zip(st["sid"], st["iy"] * target.nx + st["ix"]))

    m = _asof(obs, times, list(cell), "backward", INPUT_WINDOW)
    m["cell"] = m["station"].map(cell)
    m["tidx"] = times.get_indexer(m["valid"])
    n_cells = target.nx * target.ny
    out = np.full((len(times), len(CHANNELS) + 1, n_cells), np.nan, dtype=np.float32)
    for k, ch in enumerate(CHANNELS):
        ok = m[ch].notna()
        key = m.loc[ok, "tidx"].to_numpy() * n_cells + m.loc[ok, "cell"].to_numpy()
        total = np.bincount(key, weights=m.loc[ok, ch].to_numpy(), minlength=len(times) * n_cells)
        count = np.bincount(key, minlength=len(times) * n_cells)
        vals = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        out[:, k, :] = vals.reshape(len(times), n_cells)
    present = m["obs_time"].notna()
    key = m.loc[present, "tidx"].to_numpy() * n_cells + m.loc[present, "cell"].to_numpy()
    mask = np.bincount(key, minlength=len(times) * n_cells) > 0
    out[:, -1, :] = mask.reshape(len(times), n_cells)
    return out.reshape(len(times), len(CHANNELS) + 1, target.ny, target.nx)


def point_targets(obs: pd.DataFrame, times: pd.DatetimeIndex, sids: list[str]) -> np.ndarray:
    """Station targets: (len(times), len(sids), len(CHANNELS)) float32, NaN where no report near T."""
    m = _asof(obs, times, sids, "nearest", TARGET_TOLERANCE)
    m = m.set_index(["valid", "station"])[CHANNELS]
    idx = pd.MultiIndex.from_product([times, sids])
    return m.reindex(idx).to_numpy(dtype=np.float32).reshape(len(times), len(sids), len(CHANNELS))

"""
Run with:
  uv run --with pandas --with pyproj --with numpy --with pytest pytest -q tests/test_stations.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windsock import grid as G  # noqa: E402
from windsock import stations as S  # noqa: E402


def reports(rows):
    df = pd.DataFrame(rows, columns=["station", "valid", "tmpf", "dwpf", "sknt", "drct", "gust", "alti"])
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    df["metar"] = ""
    return df


TABLE = pd.DataFrame({
    "sid": ["AAA", "BBB", "HHH"],
    "lat": [41.0086, 40.80, 41.20],
    "lon": [-74.7380, -74.41, -74.62],
    "role": ["target", "target", "holdout"],
})


def test_qc_drops_bad_gust_and_dewpoint():
    d = S.qc(reports([
        ["AAA", "2026-03-21 15:46", 52, 39, 10, 340, 148, 29.93],  # MMU-style 148 kt gust
        ["AAA", "2026-03-21 16:46", 50, 55, 10, 340, 18, 29.93],   # dewpoint above temperature
        ["AAA", "2026-03-21 17:46", 50, 40, 12, 340, 22, 29.93],   # fine
    ]))
    assert np.isnan(d.loc[0, "gust"]) and d.loc[0, "sknt"] == 10
    assert np.isnan(d.loc[1, "dwpf"]) and d.loc[1, "tmpf"] == 50
    assert d.loc[2, "gust"] == 22 and d.loc[2, "qc_flags"] == 0


def test_si_conversion_and_wind_components():
    si = S.to_si(S.qc(reports([
        ["AAA", "2023-01-01 00:00", 32, 23, 10, 270, np.nan, 29.92],  # wind from the west
        ["AAA", "2023-01-01 01:00", 32, 23, 0, 0, np.nan, 29.92],     # calm
    ])))
    assert si.loc[0, "t"] == pytest.approx(273.15)
    assert si.loc[0, "u"] == pytest.approx(10 * S.KT) and si.loc[0, "v"] == pytest.approx(0, abs=1e-9)
    assert si.loc[0, "gust"] == pytest.approx(10 * S.KT)  # no gust reported -> sustained speed
    assert si.loc[1, "u"] == 0 and si.loc[1, "v"] == 0
    assert si.loc[0, "p"] == pytest.approx(1013.2, abs=0.1)


def test_inputs_use_latest_report_within_the_hour_and_skip_holdouts():
    obs = S.to_si(S.qc(reports([
        ["AAA", "2023-01-01 10:53", 30, 20, 5, 180, np.nan, 30.0],
        ["AAA", "2023-01-01 11:53", 31, 20, 5, 180, np.nan, 30.0],
        ["HHH", "2023-01-01 11:53", 40, 20, 5, 180, np.nan, 30.0],
    ])))
    times = pd.DatetimeIndex(["2023-01-01 12:00", "2023-01-01 12:53", "2023-01-01 13:00"], tz="UTC")
    x = S.grid_inputs(obs, times, TABLE)
    ix, iy = G.DOMAIN.cell_of(41.0086, -74.7380)
    t = S.CHANNELS.index("t")
    assert x[0, t, iy, ix] == pytest.approx((31 - 32) * 5 / 9 + 273.15)  # 11:53 report at 12:00
    assert np.isnan(x[1, t, iy, ix])  # 11:53 is exactly 60 min before 12:53 -> outside (T-60, T]
    assert x[0, -1, iy, ix] == 1 and x[2, -1, iy, ix] == 0
    hx, hy = G.DOMAIN.cell_of(41.20, -74.62)
    assert x[0, -1, hy, hx] == 0  # holdout never appears in inputs


def test_targets_take_nearest_report_within_15_minutes():
    obs = S.to_si(S.qc(reports([
        ["AAA", "2023-01-01 11:53", 31, 20, 5, 180, np.nan, 30.0],
        ["AAA", "2023-01-01 13:20", 35, 20, 5, 180, np.nan, 30.0],
    ])))
    times = pd.DatetimeIndex(["2023-01-01 12:00", "2023-01-01 13:00"], tz="UTC")
    y = S.point_targets(obs, times, ["AAA", "HHH"])
    assert y.shape == (2, 2, len(S.CHANNELS))
    assert y[0, 0, 0] == pytest.approx((31 - 32) * 5 / 9 + 273.15)
    assert np.isnan(y[1, 0, 0])  # nearest is 20 min away
    assert np.isnan(y[0, 1]).all()  # station with no reports

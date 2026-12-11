"""
HRRR wind rotation tests (grid-relative -> earth-relative); no downloads needed.

Run with:
  uv run --with pyproj --with numpy --with pytest pytest -q tests/test_hrrr_winds.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windsock import grid as G, hrrr  # noqa: E402

LAT_12N, LON_12N = G.CENTER_12N


def direction_to(u, v):
    """Compass bearing the wind blows toward, degrees."""
    return np.degrees(np.arctan2(u, v)) % 360


def test_no_rotation_on_central_meridian():
    u, v = hrrr.rotate_winds(3.0, -4.0, hrrr.LOV)
    assert np.isclose(u, 3.0) and np.isclose(v, -4.0)


def test_grid_southerly_east_of_lov_turns_clockwise():
    # At 12N (east of 97.5W) grid +y points east of true north, so a wind blowing
    # toward grid +y blows toward a bearing of CONE * (lon + 97.5) ~ 14 degrees.
    u, v = hrrr.rotate_winds(0.0, 10.0, LON_12N)
    expected = hrrr.CONE * (LON_12N - hrrr.LOV)
    assert 13 < expected < 15
    assert np.isclose(direction_to(u, v), expected)
    assert u > 0


def test_rotation_matches_projection_geometry():
    # Independent check: the bearing of grid +y, measured with the projection itself.
    x, y = G.lonlat_to_xy(LON_12N, LAT_12N)
    lon2, lat2 = G.xy_to_lonlat(x, y + 1000.0)  # 1 km along grid +y
    dlon = np.radians(lon2 - LON_12N) * np.cos(np.radians(LAT_12N))
    bearing = np.degrees(np.arctan2(dlon, np.radians(lat2 - LAT_12N))) % 360
    u, v = hrrr.rotate_winds(0.0, 1.0, LON_12N)
    assert abs(direction_to(u, v) - bearing) < 0.1


def test_rotation_preserves_speed_and_is_vectorized():
    rng = np.random.default_rng(0)
    u, v = rng.normal(0, 10, (2, 5, 7))
    lon = rng.uniform(-80, -66, (5, 7))
    ue, ve = hrrr.rotate_winds(u, v, lon)
    assert ue.shape == u.shape
    assert np.allclose(np.hypot(ue, ve), np.hypot(u, v))


def test_rotate_channels_rotates_every_pair_and_nothing_else():
    ny, nx = 3, 4
    fields = np.arange(len(hrrr.CHANNELS) * ny * nx, dtype=np.float32).reshape(len(hrrr.CHANNELS), ny, nx)
    before = fields.copy()
    lon = np.full((ny, nx), LON_12N)
    out = hrrr.rotate_channels(fields, lon)
    winds = {c for pair in hrrr.WIND_PAIRS for c in pair}
    assert winds <= set(hrrr.CHANNELS) and len(hrrr.WIND_PAIRS) == 7
    for k, c in enumerate(hrrr.CHANNELS):
        if c not in winds:
            assert np.array_equal(out[k], before[k]), c
    for un, vn in hrrr.WIND_PAIRS:
        iu, iv = hrrr.CHANNELS.index(un), hrrr.CHANNELS.index(vn)
        eu, ev = hrrr.rotate_winds(before[iu], before[iv], lon)
        assert np.allclose(out[iu], eu) and np.allclose(out[iv], ev)


def test_nan_fields_stay_nan():
    u, v = hrrr.rotate_winds(np.nan, 1.0, LON_12N)
    assert np.isnan(u) and np.isnan(v)

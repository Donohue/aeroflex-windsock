"""
Grid tests that need no downloaded data.

Run with:
  uv run --with pyproj --with numpy --with pytest pytest -q tests/test_grid.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windsock import grid as G  # noqa: E402


def test_hrrr_first_point_is_origin():
    fi, fj = G.hrrr_index(G.HRRR_LAT1, G.HRRR_LON1)
    assert abs(fi) < 1e-6 and abs(fj) < 1e-6


def test_known_hrrr_corner():
    # HRRR's NE corner (i=1798, j=1058) is about 47.84N, 60.92W.
    lon, lat = G.xy_to_lonlat(G.HRRR_X0 + 1798 * G.HRRR_DX, G.HRRR_Y0 + 1058 * G.HRRR_DX)
    assert lat == pytest.approx(47.84, abs=0.02)
    assert lon == pytest.approx(-60.92, abs=0.02)


def test_grids_are_9km_and_inside_hrrr():
    for g in (G.DOMAIN, G.CROP_12N, G.OUTPUT_12N):
        assert g.dx == 9000.0
        assert g.i0 >= 0 and g.j0 >= 0
        assert g.i0 + g.nx * 3 <= G.HRRR_NX and g.j0 + g.ny * 3 <= G.HRRR_NY


def test_shapes():
    assert (G.CROP_12N.nx, G.CROP_12N.ny) == (192, 192)
    assert (G.OUTPUT_12N.nx, G.OUTPUT_12N.ny) == (33, 33)


def test_12n_is_center_of_output_and_inside_crop():
    assert [int(v) for v in G.OUTPUT_12N.cell_of(*G.CENTER_12N)] == [16, 16]
    cx, cy = (int(v) for v in G.CROP_12N.cell_of(*G.CENTER_12N))
    assert cy == 96
    assert 96 <= cx <= 110  # shifted west of center, toward upstream


def test_nesting_offsets_are_consistent():
    ox, oy = G.OUTPUT_12N.offset_in(G.DOMAIN)
    cx, cy = G.CROP_12N.offset_in(G.DOMAIN)
    assert np.allclose(G.DOMAIN.x[ox : ox + 33], G.OUTPUT_12N.x)
    assert np.allclose(G.DOMAIN.y[cy : cy + 192], G.CROP_12N.y)


def test_cell_of_round_trip():
    lon, lat = G.CROP_12N.lonlat
    ix, iy = G.CROP_12N.cell_of(lat, lon)
    yy, xx = np.mgrid[0:192, 0:192]
    assert (ix == xx).all() and (iy == yy).all()


def test_outside_points_are_flagged():
    ix, iy = G.OUTPUT_12N.cell_of(np.array([35.0, 41.0]), np.array([-74.7, -74.7]))
    assert ix[0] == -1 and iy[0] == -1
    assert ix[1] >= 0


def test_coarsen_hrrr_block_mean():
    field = np.arange(G.HRRR_NY * G.HRRR_NX, dtype=float).reshape(G.HRRR_NY, G.HRRR_NX)
    out = G.OUTPUT_12N.coarsen_hrrr(field)
    j, i = G.OUTPUT_12N.j0, G.OUTPUT_12N.i0
    assert out.shape == (33, 33)
    assert out[0, 0] == field[j : j + 3, i : i + 3].mean()

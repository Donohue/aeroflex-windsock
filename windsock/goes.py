"""
Regrid GOES-East ABI imagery (ABI-L2-MCMIPC, all 16 bands at 2 km in one file per
CONUS scan) onto a model grid by averaging the GOES pixels that fall in each cell.

The pixel -> cell mapping depends only on the satellite's projection and the
file's fixed grid, so it's computed once per (satellite position, grid) and
reused for every file. GOES-16 (75.0W, through Apr 2025) and GOES-19 (75.2W,
after) get separate mappings automatically, keyed on the file's projection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyproj import CRS, Transformer

from windsock import grid as G

# StormScope's default set (Earth2Studio StormScopeGOES): blue, red, veggie,
# shortwave IR, three water vapor bands, clean longwave IR.
BANDS = (1, 2, 3, 7, 8, 9, 10, 13)
REFLECTANCE_BANDS = {1, 2, 3, 4, 5, 6}  # unitless reflectance factor; the rest are brightness temperature (K)

PLATFORM_CODE = {"G16": 16, "G18": 18, "G19": 19}


@dataclass(frozen=True)
class FixedGrid:
    """What the pixel->cell mapping depends on."""

    lon_0: float
    height: float
    a: float
    b: float
    sweep: str
    x0: float  # raw int16 x scale/offset, and sizes
    dx: float
    nx: int
    y0: float
    dy: float
    ny: int


def fixed_grid(ds) -> FixedGrid:
    p = ds["goes_imager_projection"]
    x, y = ds["x"], ds["y"]
    return FixedGrid(
        lon_0=float(p.longitude_of_projection_origin),
        height=float(p.perspective_point_height),
        a=float(p.semi_major_axis),
        b=float(p.semi_minor_axis),
        sweep=str(p.sweep_angle_axis),
        x0=float(x.add_offset), dx=float(x.scale_factor), nx=len(ds.dimensions["x"]),
        y0=float(y.add_offset), dy=float(y.scale_factor), ny=len(ds.dimensions["y"]),
    )


class Regridder:
    """
    Averages GOES pixels into cells of a model grid.

    For each GOES pixel, `cell` holds the flat index (iy * nx + ix) of the grid
    cell it falls in, or -1. Averaging is a bincount over that index, skipping
    pixels that are fill values or flagged bad.
    """

    def __init__(self, fg: FixedGrid, target: G.Grid = G.DOMAIN):
        self.fg, self.target = fg, target
        geos = CRS.from_proj4(
            f"+proj=geos +h={fg.height} +lon_0={fg.lon_0} +sweep={fg.sweep} "
            f"+a={fg.a} +b={fg.b} +units=m +no_defs"
        )
        # Scan angle (rad) * satellite height = projection coordinate (m)
        xs = (fg.x0 + fg.dx * np.arange(fg.nx)) * fg.height
        ys = (fg.y0 + fg.dy * np.arange(fg.ny)) * fg.height
        xx, yy = np.meshgrid(xs, ys)
        to_lcc = Transformer.from_crs(geos, G.CRS_LCC, always_xy=True)
        lx, ly = to_lcc.transform(xx, yy)  # inf for pixels off the Earth's disk
        ok = np.isfinite(lx) & np.isfinite(ly)
        fi = np.where(ok, (lx - G.HRRR_X0) / G.HRRR_DX, -1e9)
        fj = np.where(ok, (ly - G.HRRR_Y0) / G.HRRR_DX, -1e9)
        ix = np.floor((fi + 0.5 - target.i0) / target.factor).astype(np.int64)
        iy = np.floor((fj + 0.5 - target.j0) / target.factor).astype(np.int64)
        inside = ok & (ix >= 0) & (ix < target.nx) & (iy >= 0) & (iy < target.ny)
        self.cell = np.where(inside, iy * target.nx + ix, -1).ravel()
        self.n_cells = target.nx * target.ny
        self.pixels_per_cell = np.bincount(self.cell[self.cell >= 0], minlength=self.n_cells).reshape(
            target.ny, target.nx
        )

    @property
    def coverage(self) -> float:
        """Share of target cells that receive any GOES pixels."""
        return float((self.pixels_per_cell > 0).mean())

    def average(self, values: np.ndarray, valid: np.ndarray, min_pixels: int = 4) -> np.ndarray:
        """
        Mean of valid pixels per cell; NaN where fewer than min_pixels are valid.
        values, valid: arrays shaped like the GOES fixed grid (ny, nx).
        """
        use = valid.ravel() & (self.cell >= 0)
        idx = self.cell[use]
        total = np.bincount(idx, weights=values.ravel()[use].astype(np.float64), minlength=self.n_cells)
        count = np.bincount(idx, minlength=self.n_cells)
        out = np.full(self.n_cells, np.nan, dtype=np.float32)
        enough = count >= min_pixels
        out[enough] = (total[enough] / count[enough]).astype(np.float32)
        return out.reshape(self.target.ny, self.target.nx)


_cache: dict[tuple[FixedGrid, str], Regridder] = {}


def regridder_for(ds, target: G.Grid = G.DOMAIN) -> Regridder:
    key = (fixed_grid(ds), target.name)
    if key not in _cache:
        _cache[key] = Regridder(key[0], target)
    return _cache[key]


def read_bands(ds, bands=BANDS, target: G.Grid = G.DOMAIN) -> tuple[np.ndarray, dict]:
    """
    Regrid the requested bands of one open MCMIPC netCDF4.Dataset.

    Returns (array of shape (len(bands), ny, nx) float32, metadata). Reflectance
    bands are unitless; IR bands are brightness temperature in K. A pixel counts
    if it isn't a fill value and its DQF is 0 (good).
    """
    rg = regridder_for(ds, target)
    out = np.empty((len(bands), target.ny, target.nx), dtype=np.float32)
    for k, b in enumerate(bands):
        var = ds[f"CMI_C{b:02d}"]
        var.set_auto_maskandscale(False)
        raw = var[:]
        dqf = ds[f"DQF_C{b:02d}"]
        dqf.set_auto_maskandscale(False)
        valid = (raw != var._FillValue) & (dqf[:] == 0)
        vals = raw.astype(np.float32) * np.float32(var.scale_factor) + np.float32(var.add_offset)
        out[k] = rg.average(vals, valid)
    meta = {
        "platform": str(ds.platform_ID),
        "satellite": PLATFORM_CODE.get(str(ds.platform_ID), 0),
        "scan_start": str(ds.time_coverage_start),
        "lon_0": rg.fg.lon_0,
    }
    return out, meta

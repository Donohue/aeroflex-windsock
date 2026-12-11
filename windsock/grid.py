"""
Model grids, defined on HRRR's Lambert conformal projection.

Every cell of a 9 km grid is exactly a 3x3 block of HRRR's 3 km cells, so HRRR
fields regrid by block averaging. The parameters below are read from an HRRR
GRIB2 file (wrfsfcf00) and checked by scripts/verify_grid.py.

Grids:
  DOMAIN    Northeast (38-47N, 80-66W) plus an upstream margin, clipped to the
            HRRR domain. Everything is preprocessed on this grid.
  CROP_12N  192x192 cells (1,728 km) around 12N, shifted 8 cells west of center
            because HRRR's domain ends ~804 km east of 12N. The seed model's input window.
  OUTPUT_12N  33x33 cells (~300 km) centered on 12N. The seed model's target region.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from pyproj import CRS, Transformer

# --- HRRR CONUS grid (from GRIB2: gridType=lambert, shapeOfTheEarth=6) -------
HRRR_PROJ4 = (
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
    "+R=6371229 +units=m +no_defs"
)
HRRR_NX, HRRR_NY = 1799, 1059
HRRR_DX = 3000.0
HRRR_LAT1, HRRR_LON1 = 21.138123, -122.719528  # first grid point (SW corner, i=j=0)

CRS_LCC = CRS.from_proj4(HRRR_PROJ4)
_to_xy = Transformer.from_crs("EPSG:4326", CRS_LCC, always_xy=True)
_to_ll = Transformer.from_crs(CRS_LCC, "EPSG:4326", always_xy=True)

HRRR_X0, HRRR_Y0 = _to_xy.transform(HRRR_LON1, HRRR_LAT1)

CENTER_12N = (41.0086, -74.7380)  # lat, lon


def lonlat_to_xy(lon, lat):
    return _to_xy.transform(lon, lat)


def xy_to_lonlat(x, y):
    return _to_ll.transform(x, y)


def hrrr_index(lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """Fractional HRRR (i, j) indices; i runs west to east, j south to north."""
    x, y = lonlat_to_xy(lon, lat)
    return (np.asarray(x) - HRRR_X0) / HRRR_DX, (np.asarray(y) - HRRR_Y0) / HRRR_DX


@dataclass(frozen=True)
class Grid:
    """
    A grid of square cells on the HRRR projection, aligned to HRRR's cells.

    i0, j0: HRRR index of the south-west HRRR cell covered by this grid's (0, 0) cell.
    factor: HRRR cells per grid cell along each axis (3 for a 9 km grid).
    Arrays are indexed [y, x] with y increasing northward, like HRRR.
    """

    name: str
    i0: int
    j0: int
    nx: int
    ny: int
    factor: int = 3

    @property
    def dx(self) -> float:
        return HRRR_DX * self.factor

    @cached_property
    def x(self) -> np.ndarray:
        """Projected x of cell centers (m)."""
        first = HRRR_X0 + (self.i0 + (self.factor - 1) / 2) * HRRR_DX
        return first + np.arange(self.nx) * self.dx

    @cached_property
    def y(self) -> np.ndarray:
        first = HRRR_Y0 + (self.j0 + (self.factor - 1) / 2) * HRRR_DX
        return first + np.arange(self.ny) * self.dx

    @cached_property
    def lonlat(self) -> tuple[np.ndarray, np.ndarray]:
        """2D (lon, lat) of cell centers, shape (ny, nx)."""
        xx, yy = np.meshgrid(self.x, self.y)
        return xy_to_lonlat(xx, yy)

    @property
    def extent_km(self) -> tuple[float, float]:
        return self.nx * self.dx / 1000, self.ny * self.dx / 1000

    def cell_of(self, lat, lon) -> tuple[np.ndarray, np.ndarray]:
        """Integer (ix, iy) of the cell containing each point; -1 if outside the grid."""
        fi, fj = hrrr_index(lat, lon)
        ix = np.floor((np.round(fi, 9) + 0.5 - self.i0) / self.factor).astype(int)
        iy = np.floor((np.round(fj, 9) + 0.5 - self.j0) / self.factor).astype(int)
        outside = (ix < 0) | (ix >= self.nx) | (iy < 0) | (iy >= self.ny)
        return np.where(outside, -1, ix), np.where(outside, -1, iy)

    def contains(self, lat, lon) -> np.ndarray:
        ix, _ = self.cell_of(lat, lon)
        return ix >= 0

    def subgrid(self, name: str, cx: int, cy: int, nx: int, ny: int, clamp: bool = False) -> "Grid":
        """
        An nx x ny window of this grid centered on cell (cx, cy).
        With clamp=True, a window that would cross an edge is shifted inward instead.
        """
        x_start, y_start = cx - nx // 2, cy - ny // 2
        if clamp:
            x_start = min(max(x_start, 0), self.nx - nx)
            y_start = min(max(y_start, 0), self.ny - ny)
        if x_start < 0 or y_start < 0 or x_start + nx > self.nx or y_start + ny > self.ny:
            raise ValueError(f"{name} doesn't fit inside {self.name}")
        return Grid(name, self.i0 + x_start * self.factor, self.j0 + y_start * self.factor, nx, ny, self.factor)

    def offset_in(self, parent: "Grid") -> tuple[int, int]:
        """(x, y) cell offset of this grid's (0, 0) cell within parent."""
        if self.factor != parent.factor or (self.i0 - parent.i0) % self.factor or (self.j0 - parent.j0) % self.factor:
            raise ValueError("grids aren't aligned")
        return (self.i0 - parent.i0) // self.factor, (self.j0 - parent.j0) // self.factor

    def coarsen_hrrr(self, field: np.ndarray) -> np.ndarray:
        """Block-average a full HRRR (1059, 1799) field onto this grid."""
        f = self.factor
        sub = field[self.j0 : self.j0 + self.ny * f, self.i0 : self.i0 + self.nx * f]
        if sub.shape != (self.ny * f, self.nx * f):
            raise ValueError(f"{self.name} extends past the HRRR domain")
        return sub.reshape(self.ny, f, self.nx, f).mean(axis=(1, 3))


def _domain(
    lat_range=(38.0, 47.0),
    lon_range=(-80.0, -66.0),
    margin_km=600.0,
    factor=3,
) -> Grid:
    """Bounding box of the region plus margin, snapped to 9 km blocks, clipped to HRRR."""
    lats = np.r_[np.full(50, lat_range[0]), np.full(50, lat_range[1]),
                 np.linspace(*lat_range, 50), np.linspace(*lat_range, 50)]
    lons = np.r_[np.linspace(*lon_range, 50), np.linspace(*lon_range, 50),
                 np.full(50, lon_range[0]), np.full(50, lon_range[1])]
    fi, fj = hrrr_index(lats, lons)
    m = margin_km * 1000 / HRRR_DX
    i_lo, i_hi = max(0, np.floor(fi.min() - m)), min(HRRR_NX, np.ceil(fi.max() + m) + 1)
    j_lo, j_hi = max(0, np.floor(fj.min() - m)), min(HRRR_NY, np.ceil(fj.max() + m) + 1)
    nx, ny = int(i_hi - i_lo) // factor, int(j_hi - j_lo) // factor
    return Grid("northeast", int(i_lo), int(j_lo), nx, ny, factor)


DOMAIN = _domain()
_cx, _cy = DOMAIN.cell_of(*CENTER_12N)
# HRRR's domain ends ~804 km east of 12N, less than the 864 km half-width of a
# centered 192-cell crop, so the crop is shifted west (upstream) to fit.
CROP_12N = DOMAIN.subgrid("crop_12n", int(_cx), int(_cy), 192, 192, clamp=True)
OUTPUT_12N = DOMAIN.subgrid("output_12n", int(_cx), int(_cy), 33, 33)

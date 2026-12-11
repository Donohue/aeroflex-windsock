"""
Regrid MRMS radar products (CONUS, 0.01 deg lat/lon, 7000x3500) onto a model grid
by averaging the ~80 MRMS cells inside each 9 km cell.

Products and their special codes (from the GRIB2 files):
  MergedReflectivityQCComposite_00.50   dBZ; -999 = no radar coverage, -99 = no echo
  PrecipRate_00.00                      mm/h; -3 = no coverage
  RadarQualityIndex_00.00               0..1; -3 = no coverage

Reflectivity is averaged in linear units (Z = 10^(dBZ/10)), with "no echo"
counting as Z = 0, then converted back to dBZ and floored at DBZ_FLOOR. A cell
is NaN when less than half of its MRMS cells have coverage.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from windsock import grid as G

PRODUCTS = {
    "refc": "MergedReflectivityQCComposite_00.50",
    "rate": "PrecipRate_00.00",
    "rqi": "RadarQualityIndex_00.00",
}
DBZ_FLOOR = 0.0
MIN_COVERED = 0.5

# MRMS CONUS grid: row 0 is the north edge, scanning south.
NI, NJ = 7000, 3500
LAT_N, LON_W, STEP = 54.995, -129.995, 0.01


class Regridder:
    def __init__(self, target: G.Grid = G.DOMAIN, pad_deg: float = 0.2):
        self.target = target
        lon, lat = target.lonlat
        r0 = max(0, int((LAT_N - (lat.max() + pad_deg)) / STEP))
        r1 = min(NJ, int((LAT_N - (lat.min() - pad_deg)) / STEP) + 1)
        c0 = max(0, int(((lon.min() - pad_deg) - LON_W) / STEP))
        c1 = min(NI, int(((lon.max() + pad_deg) - LON_W) / STEP) + 1)
        self.rows, self.cols = slice(r0, r1), slice(c0, c1)
        lats = LAT_N - STEP * np.arange(r0, r1)
        lons = LON_W + STEP * np.arange(c0, c1)
        lo2, la2 = np.meshgrid(lons, lats)
        ix, iy = target.cell_of(la2, lo2)
        self.cell = np.where(ix >= 0, iy * target.nx + ix, -1).ravel()
        self.n_cells = target.nx * target.ny
        inside = self.cell >= 0
        self.per_cell = np.bincount(self.cell[inside], minlength=self.n_cells)

    @property
    def coverage(self) -> float:
        """Share of target cells inside the MRMS domain at all."""
        return float((self.per_cell > 0).mean())

    def average(self, values: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """values, valid: (NJ, NI) full MRMS arrays."""
        v = values[self.rows, self.cols].ravel()
        ok = valid[self.rows, self.cols].ravel() & (self.cell >= 0)
        idx = self.cell[ok]
        total = np.bincount(idx, weights=v[ok].astype(np.float64), minlength=self.n_cells)
        count = np.bincount(idx, minlength=self.n_cells)
        out = np.full(self.n_cells, np.nan, dtype=np.float32)
        enough = (self.per_cell > 0) & (count >= MIN_COVERED * np.maximum(self.per_cell, 1))
        out[enough] = (total[enough] / count[enough]).astype(np.float32)
        return out.reshape(self.target.ny, self.target.nx)


_cache: dict[str, Regridder] = {}


def regridder(target: G.Grid = G.DOMAIN) -> Regridder:
    if target.name not in _cache:
        _cache[target.name] = Regridder(target)
    return _cache[target.name]


def decode(data: bytes) -> np.ndarray:
    """GRIB2 (optionally gzipped) bytes -> (NJ, NI) float32 array."""
    import eccodes

    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    g = eccodes.codes_new_from_message(data)
    try:
        ni, nj = eccodes.codes_get(g, "Ni"), eccodes.codes_get(g, "Nj")
        if (ni, nj) != (NI, NJ):
            raise ValueError(f"unexpected MRMS grid {ni}x{nj}")
        return eccodes.codes_get_values(g).astype(np.float32).reshape(NJ, NI)
    finally:
        eccodes.codes_release(g)


def regrid(product: str, data: bytes | Path | str, target: G.Grid = G.DOMAIN) -> np.ndarray:
    """Decode one MRMS file (bytes or path) and regrid it. product: refc, rate or rqi."""
    if not isinstance(data, bytes):
        data = Path(data).read_bytes()
    v = decode(data)
    rg = regridder(target)
    if product == "refc":
        valid = v > -900  # -999 = no coverage; -99 = covered, no echo
        z = np.where(v > -90, 10.0 ** (np.clip(v, -30, 80) / 10.0), 0.0)
        zbar = rg.average(z, valid)
        with np.errstate(divide="ignore"):
            dbz = 10.0 * np.log10(zbar)
        return np.where(np.isnan(zbar), np.nan, np.maximum(dbz, DBZ_FLOOR)).astype(np.float32)
    if product in ("rate", "rqi"):
        return rg.average(v, v > -2.5)  # -3 = no coverage
    raise ValueError(f"unknown MRMS product {product}")

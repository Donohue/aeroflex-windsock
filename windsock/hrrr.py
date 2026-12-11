"""
Fetch a subset of HRRR analysis fields (wrfsfcf00) by byte range and block-average
them onto a model grid (each 9 km cell = 3x3 HRRR cells).

Latency: an HRRR analysis valid at hour H is published ~50-60 min later. Store
fields at their valid time; the sample builder must only use analyses valid at
least LATENCY before the sample's issue time.

Winds: HRRR's u/v are grid-relative (along the Lambert x/y axes). fetch() rotates
every u/v pair to earth-relative (u east, v north) using each cell's longitude.
"""

from __future__ import annotations

import datetime as dt
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from windsock import grid as G

BUCKET_URL = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
LATENCY = dt.timedelta(hours=1)

# (channel name, idx match "VAR:level") — instantaneous analysis fields only.
FIELDS = [
    # surface and near-surface
    ("t2m", "TMP:2 m above ground"),
    ("d2m", "DPT:2 m above ground"),
    ("u10", "UGRD:10 m above ground"),
    ("v10", "VGRD:10 m above ground"),
    ("gust", "GUST:surface"),
    ("u80", "UGRD:80 m above ground"),
    ("v80", "VGRD:80 m above ground"),
    ("mslp", "MSLMA:mean sea level"),
    ("hpbl", "HPBL:surface"),
    ("fricv", "FRICV:surface"),
    ("shtfl", "SHTFL:surface"),
    ("tskin", "TMP:surface"),
    # cloud, moisture, stability
    ("tcc", "TCDC:entire atmosphere"),
    ("lcc", "LCDC:low cloud layer"),
    ("pwat", "PWAT:entire atmosphere (considered as a single layer)"),
    ("cape", "CAPE:surface"),
    ("cin", "CIN:surface"),
    ("vis", "VIS:surface"),
    # upper air
    ("t925", "TMP:925 mb"), ("u925", "UGRD:925 mb"), ("v925", "VGRD:925 mb"),
    ("t850", "TMP:850 mb"), ("d850", "DPT:850 mb"), ("u850", "UGRD:850 mb"), ("v850", "VGRD:850 mb"),
    ("z850", "HGT:850 mb"),
    ("t700", "TMP:700 mb"), ("u700", "UGRD:700 mb"), ("v700", "VGRD:700 mb"),
    ("z500", "HGT:500 mb"), ("u500", "UGRD:500 mb"), ("v500", "VGRD:500 mb"),
    ("u250", "UGRD:250 mb"), ("v250", "VGRD:250 mb"),
]
CHANNELS = [name for name, _ in FIELDS]

# Forecast fields (wrfsfcf01..FCST_HOURS) for the valid time of each lead: the
# surface and boundary-layer subset that matters for station targets, plus hourly
# max 10 m wind, reflectivity and precipitation rate. (name, "VAR:level", kind)
FCST_FIELDS = [
    ("t2m", "TMP:2 m above ground", "inst"), ("d2m", "DPT:2 m above ground", "inst"),
    ("u10", "UGRD:10 m above ground", "inst"), ("v10", "VGRD:10 m above ground", "inst"),
    ("gust", "GUST:surface", "inst"), ("wmax10", "WIND:10 m above ground", "max"),
    ("u80", "UGRD:80 m above ground", "inst"), ("v80", "VGRD:80 m above ground", "inst"),
    ("mslp", "MSLMA:mean sea level", "inst"), ("hpbl", "HPBL:surface", "inst"),
    ("fricv", "FRICV:surface", "inst"), ("tcc", "TCDC:entire atmosphere", "inst"),
    ("lcc", "LCDC:low cloud layer", "inst"), ("cape", "CAPE:surface", "inst"),
    ("vis", "VIS:surface", "inst"), ("refc", "REFC:entire atmosphere", "inst"),
    ("prate", "PRATE:surface", "inst"),
    ("t925", "TMP:925 mb", "inst"), ("u925", "UGRD:925 mb", "inst"), ("v925", "VGRD:925 mb", "inst"),
    ("t850", "TMP:850 mb", "inst"), ("d850", "DPT:850 mb", "inst"),
    ("u850", "UGRD:850 mb", "inst"), ("v850", "VGRD:850 mb", "inst"),
]
FCST_CHANNELS = [name for name, _, _ in FCST_FIELDS]
# Stored as float16 after (x - offset) / scale, to stay in range (MSL pressure is
# ~1e5 Pa) and keep precision (temperatures as deg C: ~0.01-0.03 K steps, not 0.125 K).
FCST_ENCODE = {n: (273.15, 1.0) for n in ("t2m", "d2m", "t925", "t850", "d850")} | {
    "mslp": (101325.0, 100.0),      # hPa anomaly
    "vis": (0.0, 1000.0),           # km
    "prate": (0.0, 1.0 / 3600.0),   # mm/h
}
FCST_HOURS = 8   # issue T uses the run from floor(T - 1 h); valid times reach T + 6 h < init + 8 h

# u/v channel pairs, all rotated to earth-relative in fetch().
WIND_PAIRS = [(f"u{lvl}", f"v{lvl}") for lvl in ("10", "80", "925", "850", "700", "500", "250")]

# HRRR Lambert conformal: cone constant for lat_1 = lat_2 = 38.5, central meridian -97.5.
CONE = np.sin(np.radians(38.5))
LOV = -97.5


def rotate_winds(u, v, lon):
    """Grid-relative HRRR winds -> earth-relative (u east, v north)."""
    a = np.radians(CONE * (np.asarray(lon) - LOV))
    return np.cos(a) * u + np.sin(a) * v, -np.sin(a) * u + np.cos(a) * v


def rotate_channels(fields: np.ndarray, lon: np.ndarray, channels=CHANNELS) -> np.ndarray:
    """Rotate every WIND_PAIRS u/v pair present in a (len(channels), ny, nx) stack, in place."""
    for un, vn in WIND_PAIRS:
        if un not in channels:
            continue
        iu, iv = channels.index(un), channels.index(vn)
        fields[iu], fields[iv] = rotate_winds(fields[iu], fields[iv], lon)
    return fields


def url_for(valid: dt.datetime, fh: int = 0) -> str:
    """URL of the wrfsfc file for a run initialized at `valid` (fh = 0: the analysis)."""
    return f"{BUCKET_URL}/hrrr.{valid:%Y%m%d}/conus/hrrr.t{valid:%H}z.wrfsfcf{fh:02d}.grib2"


def _get(url: str, byte_range: tuple[int, int] | None = None, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url)
    if byte_range:
        req.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            if attempt == 2:
                raise
    raise RuntimeError("unreachable")


def byte_ranges(idx_text: str) -> dict[str, tuple[int, int]]:
    """Map 'VAR:level' for analysis messages to (start, end) byte ranges."""
    lines = [ln.split(":") for ln in idx_text.strip().splitlines()]
    out = {}
    for k, parts in enumerate(lines):
        start = int(parts[1])
        end = int(lines[k + 1][1]) - 1 if k + 1 < len(lines) else None
        key = f"{parts[3]}:{parts[4]}"
        if parts[5] == "anl" and key not in out and end is not None:
            out[key] = (start, end)
    return out


def forecast_ranges(idx_text: str, fh: int) -> dict[str, tuple[int, int]]:
    """Map FCST_FIELDS keys to byte ranges in a forecast-hour fh file: instantaneous
    fields are 'VAR:level:{fh} hour fcst', max fields '...:{fh-1}-{fh} hour max fcst'."""
    lines = [ln.split(":") for ln in idx_text.strip().splitlines()]
    want = {f"{fh} hour fcst": "inst", f"{fh - 1}-{fh} hour max fcst": "max"}
    out = {}
    for k, parts in enumerate(lines):
        end = int(lines[k + 1][1]) - 1 if k + 1 < len(lines) else None
        kind = want.get(parts[5])
        key = (f"{parts[3]}:{parts[4]}", kind)
        if kind and key not in out and end is not None:
            out[key] = (int(parts[1]), end)
    return out


def decode(msg: bytes) -> np.ndarray:
    import eccodes

    g = eccodes.codes_new_from_message(msg)
    try:
        return eccodes.codes_get_values(g).astype(np.float32).reshape(G.HRRR_NY, G.HRRR_NX)
    finally:
        eccodes.codes_release(g)


def fetch(valid: dt.datetime, target: G.Grid = G.DOMAIN, workers: int = 8) -> np.ndarray:
    """
    Download the FIELDS for one analysis hour and coarsen them onto target.
    Returns (len(FIELDS), ny, nx) float32. A field missing from the file is NaN.
    Winds are earth-relative.
    """
    url = url_for(valid)
    ranges = byte_ranges(_get(url + ".idx").decode())

    def one(field):
        _, key = field
        if key not in ranges:
            return np.full((target.ny, target.nx), np.nan, dtype=np.float32)
        return target.coarsen_hrrr(decode(_get(url, ranges[key]))).astype(np.float32)

    with ThreadPoolExecutor(workers) as ex:
        fields = np.stack(list(ex.map(one, FIELDS)))
    lon, _ = target.lonlat
    return rotate_channels(fields, lon).astype(np.float32)


def fetch_forecast(init: dt.datetime, fh: int, target: G.Grid = G.DOMAIN, workers: int = 8) -> np.ndarray:
    """
    FCST_FIELDS from the run initialized at `init`, forecast hour fh, coarsened onto
    target: (len(FCST_FIELDS), ny, nx) float32, winds earth-relative, missing fields NaN.
    """
    url = url_for(init, fh)
    ranges = forecast_ranges(_get(url + ".idx").decode(), fh)

    def one(field):
        _, key, kind = field
        if (key, kind) not in ranges:
            return np.full((target.ny, target.nx), np.nan, dtype=np.float32)
        return target.coarsen_hrrr(decode(_get(url, ranges[(key, kind)]))).astype(np.float32)

    with ThreadPoolExecutor(workers) as ex:
        fields = np.stack(list(ex.map(one, FCST_FIELDS)))
    lon, _ = target.lonlat
    return rotate_channels(fields, lon, FCST_CHANNELS).astype(np.float32)

STATIC_INIT = dt.datetime(2023, 1, 15, 0)   # any analysis works; this is the one the training stores used


def fetch_static(path) -> str:
    """Save the HRRR terrain (HGT:surface) and land mask (LAND:surface) messages of one
    analysis as a small GRIB2 file (~2 MB): the static fields windsock.build.write_static reads."""
    from pathlib import Path

    url = url_for(STATIC_INIT)
    ranges = byte_ranges(_get(url + ".idx").decode())
    data = b"".join(_get(url, ranges[k]) for k in ("HGT:surface", "LAND:surface"))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)
    return str(path)

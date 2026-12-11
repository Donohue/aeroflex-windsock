#!/usr/bin/env python3
"""
Archive HRDPS forecasts around 12N (Aeroflex-Andover, NJ) to S3.

Why only HRDPS?
  - HRRR: NOAA already keeps the full archive on AWS (s3://noaa-hrrr-bdp-pds,
    2014-present), so there's nothing to save.
  - METARs: Iowa Environmental Mesonet keeps full ASOS/AWOS history.
  - HRDPS: MSC Datamart only keeps about the last 24 hours. If you don't save
    it now, it's gone. That makes it the only feed that needs this job.

What it does (run hourly from cron):
  1. Looks back over recent HRDPS cycles (00/06/12/18Z).
  2. Skips any cycle already in S3, and any cycle whose last forecast hour
     isn't published yet (it retries next hour).
  3. For each forecast hour 0..48, downloads the selected fields, crops them
     to a box around 12N, and stacks them along a "step" dimension. Missing
     fields and forecast hours are filled with NaN so every file has the same
     variables and steps.
  4. If a field is missing at only some hours (a temporary gap), the cycle isn't
     written yet, so it can be retried next hour. Once the cycle is
     WX_PARTIAL_AFTER_HOURS old, it's written with whatever exists, because it
     will soon expire from Datamart. A field missing at every hour is treated
     as a configuration problem (e.g. a wrong name in FIELDS) and doesn't block
     the write.
  5. Writes one compressed NetCDF per cycle to
     s3://$WX_ARCHIVE_BUCKET/$WX_ARCHIVE_PREFIX/YYYY/MM/DD/hrdps_YYYYMMDDTHHZ_12N.nc
     The file's attributes record whether it's complete and what's missing.

A failure in one cycle is logged and the run moves on to the next cycle. The
exit code is 1 if any cycle failed, so cron mail and the log show it.

Environment variables:
  WX_ARCHIVE_BUCKET       (required) S3 bucket name
  WX_ARCHIVE_PREFIX       (default "hrdps")
  WX_BOX_HALF_DEG         (default 2.0)  half-width of the crop box, degrees latitude
  WX_LOOKBACK_HOURS       (default 30)   how far back to look for unarchived cycles
  WX_MAX_FXX              (default 48)   last forecast hour to archive
  WX_PARTIAL_AFTER_HOURS  (default 18)   cycle age after which gaps no longer block the write
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

log = logging.getLogger("archive_hrdps")

# 12N Aeroflex-Andover
CENTER_LAT = 41.0086
CENTER_LON = -74.7380

# (variable, level) pairs, using HRDPS Datamart names.
# 80 m winds are included as a cheap look at low-level wind above the surface.
FIELDS = [
    ("UGRD", "AGL-10m"),
    ("VGRD", "AGL-10m"),
    ("GUST", "AGL-10m"),
    ("UGRD", "AGL-80m"),
    ("VGRD", "AGL-80m"),
    ("TMP", "AGL-2m"),
    ("DPT", "AGL-2m"),
    ("PRMSL", "MSL"),
]

CYCLE_HOURS = (0, 6, 12, 18)


def field_name(var: str, level: str) -> str:
    return f"{var}_{level}".replace("-", "_")


FIELD_NAMES = [field_name(v, lvl) for v, lvl in FIELDS]
FIELD_ATTRS = {field_name(v, lvl): {"hrdps_variable": v, "hrdps_level": lvl} for v, lvl in FIELDS}


def env(name: str, default: str | None = None) -> str:
    val = os.environ.get(name, default)
    if val is None:
        sys.exit(f"Missing required environment variable {name}")
    return val


# ---------------------------------------------------------------- S3 helpers


def s3_client():
    import boto3

    return boto3.client("s3")


def s3_exists(s3, bucket: str, key: str) -> bool:
    from botocore.exceptions import ClientError

    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def cycle_key(prefix: str, init: dt.datetime) -> str:
    return f"{prefix}/{init:%Y/%m/%d}/hrdps_{init:%Y%m%dT%HZ}_12N.nc"


# ------------------------------------------------------------ data helpers


def recent_cycles(now: dt.datetime, lookback_hours: int) -> list[dt.datetime]:
    """HRDPS init times within the lookback window, newest first."""
    start = now - dt.timedelta(hours=lookback_hours)
    t = now.replace(minute=0, second=0, microsecond=0)
    out = []
    while t >= start:
        if t.hour in CYCLE_HOURS:
            out.append(t)
        t -= dt.timedelta(hours=1)
    return out


def herbie_for(init: dt.datetime, fxx: int, var: str, level: str, save_dir: Path):
    from herbie import Herbie

    # Herbie wants a naive UTC datetime.
    return Herbie(
        init.replace(tzinfo=None),
        model="hrdps",
        product="continental",
        fxx=fxx,
        variable=var,
        level=level,
        save_dir=save_dir,
        priority=["msc"],
        verbose=False,
    )


def cycle_complete(init: dt.datetime, max_fxx: int, tmp: Path) -> bool:
    """True if the last forecast hour of the first field is published."""
    var, level = FIELDS[0]
    H = herbie_for(init, max_fxx, var, level, tmp)
    return H.grib is not None


def crop_box(ds: xr.Dataset, half_deg: float) -> xr.Dataset:
    """
    Crop a rotated lat-lon (2D latitude/longitude) dataset to a box around 12N.
    Keeps a rectangular block of native grid cells covering the box, so no
    regridding happens here (that's done later in the training pipeline).
    """
    lat = ds["latitude"].values
    lon = ds["longitude"].values
    lon = np.where(lon > 180, lon - 360, lon)
    half_lon = half_deg / math.cos(math.radians(CENTER_LAT))
    mask = (np.abs(lat - CENTER_LAT) <= half_deg) & (np.abs(lon - CENTER_LON) <= half_lon)
    if not mask.any():
        raise ValueError("Crop box doesn't intersect the HRDPS grid")
    rows, cols = np.where(mask)
    ydim, xdim = ds["latitude"].dims
    out = ds.isel({ydim: slice(rows.min(), rows.max() + 1), xdim: slice(cols.min(), cols.max() + 1)})
    return out.assign_coords(longitude=((out["longitude"] + 180) % 360) - 180)


def tidy_field(ds: xr.Dataset, var: str, level: str) -> xr.DataArray:
    """Pull the single data variable out of a cfgrib dataset and give it a stable name."""
    names = list(ds.data_vars)
    if len(names) != 1:
        raise ValueError(f"Expected one data variable for {var} {level}, got {names}")
    da = ds[names[0]]
    keep = {"latitude", "longitude", "time", "step", "valid_time"}
    da = da.drop_vars([c for c in da.coords if c not in keep and c not in da.dims])
    da.name = field_name(var, level)
    da.attrs = dict(FIELD_ATTRS[da.name])
    return da.astype("float32")


def nan_like(template: xr.DataArray, name: str) -> xr.DataArray:
    filler = xr.full_like(template, np.nan)
    filler.name = name
    filler.attrs = dict(FIELD_ATTRS[name])
    return filler


def fetch_step(
    init: dt.datetime, fxx: int, half_deg: float, tmp: Path
) -> tuple[xr.Dataset | None, list[str]]:
    """
    Download, crop and merge all FIELDS for one forecast hour.

    Returns the dataset (missing fields filled with NaN, or None if every field
    is missing) and the names of the missing fields.
    """
    arrays = []
    missing = []
    for var, level in FIELDS:
        name = field_name(var, level)
        try:
            H = herbie_for(init, fxx, var, level, tmp)
            if H.grib is None:
                log.warning("missing %s %s F%03d for %s", var, level, fxx, init)
                missing.append(name)
                continue
            ds = H.xarray(remove_grib=True)
            if isinstance(ds, list):  # cfgrib can split into several datasets
                ds = ds[0]
            ds = crop_box(ds, half_deg).load()
            arrays.append(tidy_field(ds, var, level))
        except Exception as e:  # keep going; one bad field shouldn't sink the cycle
            log.warning("failed %s %s F%03d: %s", var, level, fxx, e)
            missing.append(name)
    if not arrays:
        return None, missing
    arrays += [nan_like(arrays[0], name) for name in missing]
    ds = xr.merge(arrays, compat="override", join="exact", combine_attrs="drop")
    ds = ds[FIELD_NAMES]  # stable variable order
    # Make step a real dimension and keep each step's valid_time alongside it.
    vt = ds["valid_time"].values if "valid_time" in ds.coords else None
    if "valid_time" in ds.coords:
        ds = ds.drop_vars("valid_time")
    ds = ds.expand_dims("step")
    if vt is not None:
        ds = ds.assign_coords(valid_time=("step", [vt]))
    return ds, missing


def nan_step(template: xr.Dataset, init: dt.datetime, fxx: int) -> xr.Dataset:
    """An all-NaN stand-in for a forecast hour where every field was missing."""
    ds = xr.full_like(template, np.nan)
    ds = ds.assign_coords(step=("step", [np.timedelta64(fxx, "h").astype("timedelta64[ns]")]))
    if "valid_time" in template.coords:
        valid = init.replace(tzinfo=None) + dt.timedelta(hours=fxx)
        ds = ds.assign_coords(valid_time=("step", [np.datetime64(valid, "ns")]))
    return ds


def build_cycle(
    init: dt.datetime, max_fxx: int, half_deg: float
) -> tuple[xr.Dataset, dict[str, list[int]]]:
    """
    Fetch every forecast hour of one cycle.

    Returns the dataset (every field and step present, gaps filled with NaN)
    and, for each field, the forecast hours that were missing.
    """
    steps: dict[int, xr.Dataset] = {}
    missing: dict[str, list[int]] = {name: [] for name in FIELD_NAMES}
    for fxx in range(0, max_fxx + 1):
        # One temp dir per forecast hour. Herbie keeps full (non-subset) GRIB
        # files on disk, so this caps usage at one hour's files (tens of MB)
        # instead of a whole cycle (several GB).
        with tempfile.TemporaryDirectory(prefix="hrdps_") as d:
            ds, miss = fetch_step(init, fxx, half_deg, Path(d))
        for name in miss:
            missing[name].append(fxx)
        if ds is not None:
            steps[fxx] = ds
    if not steps:
        raise RuntimeError(f"No data retrieved for cycle {init}")
    template = next(iter(steps.values()))
    for fxx in range(0, max_fxx + 1):
        if fxx not in steps:
            steps[fxx] = nan_step(template, init, fxx)
    out = xr.concat([steps[f] for f in sorted(steps)], dim="step", coords="minimal", compat="override")
    n_missing = sum(len(v) for v in missing.values())
    out.attrs.update(
        source="ECCC MSC Datamart, HRDPS continental 2.5 km",
        init_time=init.strftime("%Y-%m-%dT%H:%MZ"),
        center="12N Aeroflex-Andover, 41.0086N 74.7380W",
        crop_half_width_deg_lat=half_deg,
        n_steps=max_fxx + 1,
        complete=int(n_missing == 0),
        n_missing_fields=n_missing,
        missing=json.dumps({k: v for k, v in missing.items() if v}),
        created=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
    )
    return out, missing


def transient_gaps(missing: dict[str, list[int]], max_fxx: int) -> list[str]:
    """Fields missing at some forecast hours but not all: likely a temporary gap worth retrying."""
    n = max_fxx + 1
    return [name for name, hours in missing.items() if 0 < len(hours) < n]


def write_netcdf(ds: xr.Dataset, path: Path) -> None:
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
    ds.to_netcdf(path, encoding=enc)


# --------------------------------------------------------------------- main


def archive_cycle(
    s3,
    bucket: str,
    key: str,
    init: dt.datetime,
    now: dt.datetime,
    max_fxx: int,
    half_deg: float,
    partial_after: float,
) -> bool:
    """Archive one cycle if it's ready. Returns True if a file was uploaded."""
    age_h = (now - init).total_seconds() / 3600
    with tempfile.TemporaryDirectory() as d:
        if not cycle_complete(init, max_fxx, Path(d)):
            if age_h >= partial_after:
                log.warning("cycle %s not available at age %.0f h; it may have expired from Datamart", init, age_h)
            else:
                log.info("cycle %s not complete yet; will retry", init)
            return False

    log.info("archiving cycle %s", init)
    ds, missing = build_cycle(init, max_fxx, half_deg)

    gaps = transient_gaps(missing, max_fxx)
    if gaps and age_h < partial_after:
        log.warning("cycle %s has gaps in %s; not writing yet, will retry (age %.1f h)", init, gaps, age_h)
        return False
    if gaps:
        log.warning("cycle %s still has gaps in %s at age %.1f h; writing what exists", init, gaps, age_h)
    absent = [name for name, hours in missing.items() if len(hours) == max_fxx + 1]
    if absent:
        log.warning("fields missing at every hour for %s: %s; check the names in FIELDS", init, absent)

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / Path(key).name
        write_netcdf(ds, path)
        size_mb = path.stat().st_size / 1e6
        s3.upload_file(str(path), bucket, key)
    log.info(
        "uploaded s3://%s/%s (%.1f MB, %d steps, complete=%d)",
        bucket, key, size_mb, ds.attrs["n_steps"], ds.attrs["complete"],
    )
    return True


def run(
    s3,
    now: dt.datetime,
    bucket: str,
    prefix: str,
    half_deg: float,
    lookback: int,
    max_fxx: int,
    partial_after: float,
) -> int:
    archived = 0
    failed = 0
    for init in recent_cycles(now, lookback):
        key = cycle_key(prefix, init)
        try:
            if s3_exists(s3, bucket, key):
                log.info("already archived %s", key)
                continue
            if archive_cycle(s3, bucket, key, init, now, max_fxx, half_deg, partial_after):
                archived += 1
        except Exception:
            log.exception("cycle %s failed; moving on to the next cycle", init)
            failed += 1
    log.info("done; %d new cycle(s) archived, %d failed", archived, failed)
    return 1 if failed else 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Herbie warns on every full-file download that it won't delete it; we delete
    # each forecast hour's temp dir ourselves, so this is just noise in the log.
    warnings.filterwarnings("ignore", message="Will not remove GRIB file")
    return run(
        s3=s3_client(),
        now=dt.datetime.now(dt.timezone.utc),
        bucket=env("WX_ARCHIVE_BUCKET"),
        prefix=env("WX_ARCHIVE_PREFIX", "hrdps"),
        half_deg=float(env("WX_BOX_HALF_DEG", "2.0")),
        lookback=int(env("WX_LOOKBACK_HOURS", "30")),
        max_fxx=int(env("WX_MAX_FXX", "48")),
        partial_after=float(env("WX_PARTIAL_AFTER_HOURS", "18")),
    )


if __name__ == "__main__":
    sys.exit(main())

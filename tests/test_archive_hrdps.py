"""
Offline tests for archive_hrdps.py. Herbie downloads and S3 are mocked.

Run with:
  uv run --with xarray --with netcdf4 --with pytest pytest -q
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import archive_hrdps as A  # noqa: E402

MAX_FXX = 3  # keep tests fast: steps 0..3
UTC = dt.timezone.utc


def fake_grib_dataset(init: dt.datetime, fxx: int) -> xr.Dataset:
    """A small 2D lat/lon grid around 12N, shaped like a cfgrib dataset."""
    lat1d = np.arange(37.0, 45.0, 0.25)
    lon1d = np.arange(-80.0, -69.0, 0.25)
    lon, lat = np.meshgrid(lon1d, lat1d)
    data = np.full(lat.shape, float(fxx), dtype="float64")
    init_naive = init.replace(tzinfo=None)
    return xr.Dataset(
        {"anyname": (("y", "x"), data)},
        coords={
            "latitude": (("y", "x"), lat),
            "longitude": (("y", "x"), lon + 360.0),  # GRIB-style 0..360
            "time": np.datetime64(init_naive, "ns"),
            "step": np.timedelta64(fxx, "h").astype("timedelta64[ns]"),
            "valid_time": np.datetime64(init_naive + dt.timedelta(hours=fxx), "ns"),
            "heightAboveGround": 10.0,  # an extra coord that tidy_field should drop
        },
    )


class FakeHerbie:
    def __init__(self, init, fxx, available: bool, raises: bool = False):
        self.init, self.fxx, self.raises = init, fxx, raises
        self.grib = "fake://grib" if available else None

    def xarray(self, remove_grib=True):
        if self.raises:
            raise OSError("simulated decode failure")
        return fake_grib_dataset(self.init, self.fxx)


class FakeS3:
    def __init__(self, existing=()):
        self.keys = set(existing)
        self.uploads: dict[str, xr.Dataset] = {}

    def upload_file(self, path, bucket, key):
        with xr.open_dataset(path) as ds:
            self.uploads[key] = ds.load()
        self.keys.add(key)


@pytest.fixture
def herbie(monkeypatch):
    """
    Configure which (field_name, fxx) downloads are missing or fail.
    Use fxx=None to mean every forecast hour.
    """
    cfg = {"missing": set(), "raises": set()}

    def matches(entries, name, fxx):
        return (name, fxx) in entries or (name, None) in entries

    def fake_herbie_for(init, fxx, var, level, save_dir):
        name = A.field_name(var, level)
        return FakeHerbie(
            init,
            fxx,
            available=not matches(cfg["missing"], name, fxx),
            raises=matches(cfg["raises"], name, fxx),
        )

    monkeypatch.setattr(A, "herbie_for", fake_herbie_for)
    return cfg


@pytest.fixture
def s3(monkeypatch):
    fake = FakeS3()
    monkeypatch.setattr(A, "s3_exists", lambda s3, bucket, key: key in s3.keys)
    return fake


def run_at(s3, now, lookback=None, partial_after=18):
    if lookback is None:  # just far enough back to include INIT
        lookback = int((now - INIT).total_seconds() // 3600)
    return A.run(
        s3=s3, now=now, bucket="b", prefix="hrdps", half_deg=2.0,
        lookback=lookback, max_fxx=MAX_FXX, partial_after=partial_after,
    )


INIT = dt.datetime(2026, 11, 11, 12, tzinfo=UTC)
KEY = A.cycle_key("hrdps", INIT)


def test_complete_cycle_is_written(herbie, s3):
    assert run_at(s3, INIT + dt.timedelta(hours=3)) == 0
    ds = s3.uploads[KEY]
    assert list(ds.data_vars) == A.FIELD_NAMES
    assert ds.sizes["step"] == MAX_FXX + 1
    assert ds.attrs["complete"] == 1
    assert not np.isnan(ds["TMP_AGL_2m"]).any()
    # Cropped, with longitudes in -180..180
    assert float(ds["longitude"].max()) < 0
    assert ds.sizes["y"] < 32


def test_transient_gap_on_young_cycle_waits_for_retry(herbie, s3):
    herbie["missing"].add(("GUST_AGL_10m", 2))
    assert run_at(s3, INIT + dt.timedelta(hours=3)) == 0
    assert KEY not in s3.uploads


def test_transient_gap_on_old_cycle_writes_partial(herbie, s3):
    herbie["missing"].add(("GUST_AGL_10m", 2))
    assert run_at(s3, INIT + dt.timedelta(hours=20)) == 0
    ds = s3.uploads[KEY]
    assert ds.attrs["complete"] == 0
    assert json.loads(ds.attrs["missing"]) == {"GUST_AGL_10m": [2]}
    gust = ds["GUST_AGL_10m"]
    assert np.isnan(gust.isel(step=2)).all()
    assert not np.isnan(gust.isel(step=1)).any()


def test_decode_failure_counts_as_missing(herbie, s3):
    herbie["raises"].add(("TMP_AGL_2m", 1))
    assert run_at(s3, INIT + dt.timedelta(hours=20)) == 0
    ds = s3.uploads[KEY]
    assert np.isnan(ds["TMP_AGL_2m"].isel(step=1)).all()


def test_field_missing_everywhere_does_not_block(herbie, s3):
    herbie["missing"].add(("DPT_AGL_2m", None))
    assert run_at(s3, INIT + dt.timedelta(hours=3)) == 0
    ds = s3.uploads[KEY]
    assert "DPT_AGL_2m" in ds.data_vars
    assert np.isnan(ds["DPT_AGL_2m"]).all()
    assert ds.attrs["complete"] == 0


def test_whole_missing_step_is_filled(herbie, s3):
    for name in A.FIELD_NAMES:
        herbie["missing"].add((name, 1))
    assert run_at(s3, INIT + dt.timedelta(hours=20)) == 0
    ds = s3.uploads[KEY]
    assert ds.sizes["step"] == MAX_FXX + 1
    assert np.isnan(ds["TMP_AGL_2m"].isel(step=1)).all()
    assert ds["step"].values[1] == np.timedelta64(1, "h")
    assert ds["valid_time"].values[1] == np.datetime64("2026-11-11T13:00")


def test_one_failing_cycle_does_not_stop_the_run(herbie, s3, monkeypatch):
    newer = INIT
    older = INIT - dt.timedelta(hours=6)
    real_build = A.build_cycle

    def flaky_build(init, max_fxx, half_deg):
        if init == newer:
            raise RuntimeError("simulated crash")
        return real_build(init, max_fxx, half_deg)

    monkeypatch.setattr(A, "build_cycle", flaky_build)
    rc = run_at(s3, INIT + dt.timedelta(hours=3), lookback=10)
    assert rc == 1
    assert A.cycle_key("hrdps", newer) not in s3.uploads
    assert A.cycle_key("hrdps", older) in s3.uploads


def test_already_archived_is_skipped(herbie, s3):
    s3.keys.add(KEY)
    assert run_at(s3, INIT + dt.timedelta(hours=3)) == 0
    assert s3.uploads == {}


def test_unpublished_cycle_is_skipped(herbie, s3):
    herbie["missing"].add(("UGRD_AGL_10m", MAX_FXX))  # last hour of the first field
    assert run_at(s3, INIT + dt.timedelta(hours=3)) == 0
    assert s3.uploads == {}

"""
Live inputs: build the model's inputs for one issue time T from the real-time feeds,
in exactly the training format.

The trick is to not write a second sample builder. build_store() writes a tiny store
with the month store's layout (windsock/build.py) covering T - 1 h .. T + 6 h, plus a
one-run HRRR forecast companion store, using the same fetch/regrid/gridding code as
the backfill. windsock.samples.MonthSamples then reads it unchanged, so a live sample is
built by the same code as a training sample. Only the frames a sample at T reads are
filled; everything after T is NaN (no targets yet).

Layout of out_dir:
  <out_dir>/<YYYYMMDDTHHMM>.zarr          main store (time axis T - 1 h .. T + 6 h, 10 min)
  <out_dir>/hrrrf/<YYYYMMDDTHHMM>.zarr    HRRR run floor(T - 1 h), forecast hours 1..8

Sources and latency (run a few minutes after T):
  GOES    MCMIPC CONUS scans that ended by each step (noaa-goes19), ~5 min latency
  MRMS    latest file at or before each step (noaa-mrms-pds), ~2 min
  HRRR    analysis and f01..f08 of the run from floor(T - 1 h) (noaa-hrrr-bdp-pds);
          f07 (needed for the 6 h lead) is out ~65 min after the run starts
  Stations  IEM's ASOS service (same source and format as the training histories)
"""

from __future__ import annotations

import csv
import http.client
import io
import logging
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from windsock import build as B, hrrr, samples as SM, stations as S

log = logging.getLogger("windsock.live")

IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_FIELDS = ["tmpf", "dwpf", "sknt", "drct", "gust", "alti", "mslp", "metar"]
IEM_BATCH = 150          # stations per request (keeps the URL ~2 kB)
ISSUE_STEP = int(pd.Timedelta(hours=1) / B.STEP)   # the issue time's index on the store's time axis: 6


def stamp(T: pd.Timestamp) -> str:
    return f"{T:%Y%m%dT%H%M}"


# ------------------------------------------------------------------ stations

def fetch_obs(t0: pd.Timestamp, t1: pd.Timestamp, sids: list[str], pause: float = 2.0) -> pd.DataFrame:
    """IEM ASOS reports (routine and special METARs) in [t0, t1) for sids, in the
    training histories' format (S.load_reports' input)."""
    frames = []
    for k in range(0, len(sids), IEM_BATCH):
        q = "&".join(f"station={s}" for s in sids[k:k + IEM_BATCH])
        q += "&" + "&".join(f"data={f}" for f in IEM_FIELDS)
        q += (f"&year1={t0.year}&month1={t0.month}&day1={t0.day}&hour1={t0.hour}&minute1={t0.minute}"
              f"&year2={t1.year}&month2={t1.month}&day2={t1.day}&hour2={t1.hour}&minute2={t1.minute}"
              "&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no"
              "&report_type=3&report_type=4")
        frames.append(pd.read_csv(io.StringIO(_iem_get(f"{IEM_URL}?{q}")), na_values=["M"],
                                  keep_default_na=False, low_memory=False))
        time.sleep(pause)
    df = pd.concat(frames, ignore_index=True)
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    for c in ("tmpf", "dwpf", "sknt", "drct", "gust", "alti"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["valid"] >= t0) & (df["valid"] < t1)]
    return df.sort_values(["valid", "station"]).reset_index(drop=True)


def _iem_get(url: str) -> str:
    wait = 10
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read().decode()
        except (OSError, http.client.HTTPException) as e:   # URLError, timeouts, dropped connections
            if attempt == 4:
                raise
            log.warning("IEM request failed (%s); retrying in %d s", e, wait)
            time.sleep(wait)
            wait *= 2
    raise RuntimeError("unreachable")


def obs_from_files(paths, t0, t1) -> pd.DataFrame:
    """The same report table from saved IEM history CSVs (backtests on archived times)."""
    df = S.load_reports(paths)
    return df[(df["valid"] >= t0) & (df["valid"] < t1)].reset_index(drop=True)


def input_sids(stations_csv: str) -> list[str]:
    """The stations the training histories were fetched for (in_crop)."""
    with open(stations_csv) as f:
        return [r["sid"] for r in csv.DictReader(f) if r["in_crop"] == "True"]


# --------------------------------------------------------------------- store

def axes(T: pd.Timestamp):
    """(times, hours, HRRR init) for issue time T, as build() would lay them out."""
    times = pd.date_range(T - B.LOOKBACK, T + SM.LEADS * B.STEP, freq=B.STEP)
    hours = pd.date_range(times[0].floor("h") - pd.Timedelta(hours=1), times[-1], freq="h")
    init = (T - hrrr.LATENCY).floor("h")
    return times, hours, init


def build_store(T, out_dir: str, raw_obs: pd.DataFrame, hrrr_static: str,
                stations_csv: str = "config/stations.csv", workers: int = 4,
                require_hrrrf: tuple[int, ...] = tuple(range(1, 8))) -> dict:
    """
    Write the live stores for issue time T (a whole 10-min step) and return a report:
    {"store", "hrrrf_store", "missing": [...], "timing": {stage: seconds}}.
    raw_obs: IEM reports covering at least (T - 2 h, T] (fetch_obs / obs_from_files).
    Raises if a required HRRR forecast hour (default f01..f07) is unavailable, so the
    caller can wait and retry; other gaps are NaN, as in the training stores.
    """
    import zarr

    T = pd.Timestamp(T)
    T = T.tz_localize("UTC") if T.tzinfo is None else T.tz_convert("UTC")
    assert T == T.floor(B.STEP), "issue time must be on the 10-min grid"
    times, hours, init = axes(T)
    k = ISSUE_STEP
    assert times[k] == T
    out = Path(out_dir)
    path, fpath = out / f"{stamp(T)}.zarr", out / "hrrrf" / f"{stamp(T)}.zarr"
    fpath.parent.mkdir(parents=True, exist_ok=True)
    timing, missing = {}, []

    # HRRR forecast first: it's the input most likely to be late.
    t = time.time()
    fc = _hrrr_forecast(init, workers)
    late = [fh for fh in require_hrrrf if fc[fh - 1] is None]
    if late:
        raise RuntimeError(f"HRRR {init:%Y-%m-%d %HZ} forecast hours {late} not available yet")
    missing += [f"hrrrf f{fh:02d}" for fh in range(1, hrrr.FCST_HOURS + 1) if fc[fh - 1] is None]
    _write_hrrrf(fpath, init, fc)
    timing["hrrr_forecast"] = time.time() - t

    table = pd.read_csv(stations_csv, keep_default_na=False)
    target_sids = table.loc[table["role"].isin(["target", "holdout"]), "sid"].tolist()
    root = B.create_store(str(path), times, hours, target_sids)
    B.write_static(root, hrrr_static)

    # Stations: inputs at every past step, targets left NaN after T
    t = time.time()
    obs = S.to_si(S.qc(raw_obs))
    past = times[:k + 1]
    grid = np.full(root["stations"].shape, np.nan, dtype=np.float32)
    grid[:k + 1] = S.grid_inputs(obs, past, table, B.TARGET)
    root["stations"][...] = grid
    tg = np.full(root["targets"].shape, np.nan, dtype=np.float32)
    tg[:k + 1] = S.point_targets(obs, past, target_sids)
    root["targets"][...] = tg
    timing["stations"] = time.time() - t
    n_rep = int(np.nansum(grid[k, -1]))
    if n_rep < 400:
        missing.append(f"stations: only {n_rep} cells reporting at T")

    # GOES (frames T - 50 min .. T) and MRMS (T - 20 min .. T)
    t = time.time()
    g_steps = [k - f for f in SM.GOES_FRAMES]
    gfiles = B.goes_files(times[g_steps])
    goes_arr = np.full(root["goes"].shape, np.nan, dtype=np.float16)
    sats = np.zeros(len(times), dtype="int8")
    with ProcessPoolExecutor(workers, mp_context=B.SPAWN) as ex:
        for s, res in zip(g_steps, ex.map(B._goes_one, gfiles)):
            if res is None or isinstance(res, B.Failed):
                missing.append(f"goes {times[s]:%H:%M}: {res or 'no scan'}")
                continue
            goes_arr[s], sats[s] = res
    root["goes"][...] = goes_arr
    root["goes_sat"][...] = sats
    timing["goes"] = time.time() - t

    t = time.time()
    m_steps = [k - f for f in SM.MRMS_FRAMES]
    mrms_arr = np.full(root["mrms"].shape, np.nan, dtype=np.float16)
    items = []
    for p_idx, product in enumerate(B.mrms.PRODUCTS):
        for s, key in zip(m_steps, B.mrms_files(times[m_steps], product)):
            items.append((s, p_idx, product, key))
    with ProcessPoolExecutor(workers, mp_context=B.SPAWN) as ex:
        for (s, p_idx, product, key), res in zip(items, ex.map(B._mrms_one, [(p, kk) for _, _, p, kk in items])):
            if res is None or isinstance(res, B.Failed):
                missing.append(f"mrms {product} {times[s]:%H:%M}: {res or 'no file'}")
                continue
            mrms_arr[s, p_idx] = res
    root["mrms"][...] = mrms_arr
    timing["mrms"] = time.time() - t

    # HRRR analysis at the run's start (the sample's T - 1 h input and anchor fallback)
    t = time.time()
    hi = int(hours.get_indexer([init])[0])
    ana = B._hrrr_one(init)
    if ana is None:
        missing.append(f"hrrr analysis {init:%H}Z")
    else:
        root["hrrr"][hi] = ana
    timing["hrrr_analysis"] = time.time() - t

    root.attrs.update(live_issue=T.isoformat(), live_missing=missing)
    zarr.consolidate_metadata(str(path), zarr_format=2)
    return {"store": str(path), "hrrrf_store": str(fpath), "missing": missing, "timing": timing,
            "stations_reporting": n_rep}


def _hrrr_forecast(init: pd.Timestamp, workers: int) -> list:
    """Encoded forecast fields (as in the hrrrf stores) for fh 1..FCST_HOURS; None if missing."""
    def one(fh):
        res = B._hrrrf_one((init, fh))
        return None if isinstance(res, B.Failed) else res
    with ThreadPoolExecutor(min(8, max(2, workers))) as ex:
        return list(ex.map(one, range(1, hrrr.FCST_HOURS + 1)))


def _write_hrrrf(fpath: Path, init: pd.Timestamp, fc: list):
    """A one-run hrrrf store, laid out like build_hrrr_forecasts' output."""
    import zarr
    from numcodecs import Blosc

    nf, nc = hrrr.FCST_HOURS, len(hrrr.FCST_CHANNELS)
    x0, y0, bx, by = B.hrrrf_box()
    root = zarr.open_group(str(fpath), mode="w", zarr_format=2)
    a = root.create_array("hrrrf", shape=(1, nf, nc, by, bx), chunks=(1, 1, nc, by, bx), dtype="float16",
                          fill_value=np.nan, compressors=Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE))
    a.attrs["_ARRAY_DIMENSIONS"] = ["hour", "fh", "hrrrf_channel", "y", "x"]
    for f, res in enumerate(fc):
        if res is not None:
            a[0, f] = res
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    for name, vals, dims in (("hour", np.array([(init - epoch) // pd.Timedelta(seconds=1)], dtype="int64"), ("hour",)),
                             ("fh", np.arange(1, nf + 1, dtype="int16"), ("fh",)),
                             ("hrrrf_channel", np.array(hrrr.FCST_CHANNELS, dtype="U8"), ("hrrrf_channel",))):
        c = root.create_array(name, shape=vals.shape, dtype=vals.dtype, chunks=vals.shape, fill_value=None)
        c[...] = vals
        c.attrs["_ARRAY_DIMENSIONS"] = list(dims)
    root.attrs.update(grid=B.TARGET.name, crs=B.G.HRRR_PROJ4, hrrr_winds="earth-relative", x0=x0, y0=y0,
                      encode={k: list(v) for k, v in hrrr.FCST_ENCODE.items()})
    zarr.consolidate_metadata(str(fpath), zarr_format=2)

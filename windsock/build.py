"""
Build a training-data Zarr store for a time range on the full DOMAIN grid.

Layout (Zarr v2 with xarray dimension names, consolidated metadata):
  time        10-min steps; covers [start - LOOKBACK, end)
  hour        hourly steps for HRRR (valid times), same span
  goes        (time, goes_band, y, x)    float16  latest CONUS scan that *ended* by each step
  goes_sat    (time,)                    int8     16 / 19, 0 if missing
  mrms        (time, mrms_product, y, x) float16  latest file at or before each step
  stations    (time, station_channel, y, x) float32  latest report in the past hour, + mask
  hrrr        (hour, hrrr_channel, y, x) float32  analysis valid at that hour
  targets     (time, target_station, station_channel) float32  report nearest each step (+-15 min)
  terrain, land  (y, x)                  float32  from HRRR, 3x3 mean
  lat, lon    (y, x)

Nothing here enforces latency except GOES (scan end time). The sample builder
applies HRRR's 1 h latency and picks lead-time targets.
"""

from __future__ import annotations

import datetime as dt
import logging
import multiprocessing
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from windsock import goes, grid as G, hrrr, mrms, stations as S

log = logging.getLogger("windsock.build")

STEP = pd.Timedelta(minutes=10)
LOOKBACK = pd.Timedelta(hours=1)
GOES_MAX_AGE = pd.Timedelta(minutes=10)
MRMS_MAX_AGE = pd.Timedelta(minutes=10)
TARGET = G.DOMAIN

GOES_SWITCH = pd.Timestamp("2025-04-07", tz="UTC")  # GOES-19 operational as GOES-East

# Worker processes must start fresh ("spawn"), not fork. A forked worker inherits
# the parent's open S3 connections, and sharing them across processes corrupts
# the TLS stream (seen on Linux as "SSL record layer failure"). macOS spawns by
# default, which is why this only showed up on EC2.
SPAWN = multiprocessing.get_context("spawn")


# ----------------------------------------------------------------- S3 access


@lru_cache(maxsize=1)
def _s3():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    return boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED, max_pool_connections=64))


def _list(bucket: str, prefix: str) -> list[str]:
    keys, token = [], None
    while True:
        kw = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kw["ContinuationToken"] = token
        r = _s3().list_objects_v2(**kw)
        keys += [o["Key"] for o in r.get("Contents", [])]
        if not r.get("IsTruncated"):
            return keys
        token = r["NextContinuationToken"]


def _get(bucket: str, key: str, attempts: int = 4) -> bytes:
    for k in range(attempts):
        try:
            return _s3().get_object(Bucket=bucket, Key=key)["Body"].read()
        except Exception:
            if k == attempts - 1:
                raise
            time.sleep(2 ** k)
    raise RuntimeError("unreachable")


# ------------------------------------------------------------ file selection

GOES_RE = re.compile(r"_s(\d{13})\d_e(\d{13})\d_")


def _goes_time(s: str) -> pd.Timestamp:
    return pd.Timestamp(dt.datetime.strptime(s, "%Y%j%H%M%S"), tz="UTC")


def goes_files(times: pd.DatetimeIndex) -> list[tuple[str, str] | None]:
    """For each step, (bucket, key) of the latest MCMIPC scan that ended at or before it."""
    hours = pd.date_range(times[0].floor("h") - pd.Timedelta(hours=1), times[-1].ceil("h"), freq="h")
    scans = []
    for h in hours:
        bucket = "noaa-goes16" if h < GOES_SWITCH else "noaa-goes19"
        for key in _list(bucket, f"ABI-L2-MCMIPC/{h:%Y}/{h:%j}/{h:%H}/"):
            m = GOES_RE.search(key)
            if m:
                scans.append((_goes_time(m.group(2)), bucket, key))
    scans.sort()
    ends = pd.DatetimeIndex([s[0] for s in scans], tz="UTC")  # tz even when empty
    out = []
    for t in times:
        i = ends.searchsorted(t, side="right") - 1
        out.append((scans[i][1], scans[i][2]) if i >= 0 and t - ends[i] <= GOES_MAX_AGE else None)
    return out


def mrms_files(times: pd.DatetimeIndex, product: str) -> list[str | None]:
    prefix = mrms.PRODUCTS[product]
    files = []
    for day in pd.date_range(times[0].floor("D"), times[-1].floor("D"), freq="D"):
        for key in _list("noaa-mrms-pds", f"CONUS/{prefix}/{day:%Y%m%d}/"):
            m = re.search(r"_(\d{8}-\d{6})\.grib2", key)
            if m:
                files.append((pd.Timestamp(dt.datetime.strptime(m.group(1), "%Y%m%d-%H%M%S"), tz="UTC"), key))
    files.sort()
    stamps = pd.DatetimeIndex([f[0] for f in files], tz="UTC")  # tz even when empty (a listing can come back empty)
    out = []
    for t in times:
        i = stamps.searchsorted(t, side="right") - 1
        out.append(files[i][1] if i >= 0 and t - stamps[i] <= MRMS_MAX_AGE else None)
    return out


# ------------------------------------------------------------------ workers


class Failed(str):
    """A worker's error message; the step is left as NaN and counted."""


def _goes_one(item):
    if item is None:
        return None
    import netCDF4

    bucket, key = item
    try:
        data = _get(bucket, key)
        with netCDF4.Dataset("mem.nc", memory=data) as ds:
            arr, meta = goes.read_bands(ds, target=TARGET)
        return arr.astype(np.float16), meta["satellite"]
    except Exception as e:
        return Failed(f"{key}: {e}")


def _mrms_one(item):
    product, key = item
    if key is None:
        return None
    try:
        return mrms.regrid(product, _get("noaa-mrms-pds", key), TARGET).astype(np.float16)
    except Exception as e:
        return Failed(f"{key}: {e}")


def _hrrr_one(valid):
    try:
        return hrrr.fetch(valid.to_pydatetime().replace(tzinfo=None), TARGET, workers=4)
    except Exception as e:
        log.warning("HRRR %s failed: %s", valid, e)
        return None


# -------------------------------------------------------------------- store

TIME_CHUNK = 6  # goes/mrms/stations chunk length along time (see create_store)
WRITE_BLOCK = 144  # steps per write: one day, a whole number of TIME_CHUNKs


class BlockWriter:
    """
    Collect per-step results and write them in blocks of whole time chunks.

    Writing one step at a time rewrote (and re-read) a whole 6-step chunk for every
    step, serially in the main process. Here each block covers whole chunks
    starting on a chunk boundary, so no two writes touch the same chunk, and zarr
    writes a block's chunks concurrently. Blocks are written on background threads
    while the main process keeps collecting results.

    Steps never set stay NaN (the fill value). A block with no data is skipped,
    which leaves the same NaN fill (or what an earlier pass wrote to other
    products of those chunks).
    """

    def __init__(self, arr, n: int, item_shape, dtype, index=(), block: int = WRITE_BLOCK, threads: int = 2):
        assert block % TIME_CHUNK == 0 and arr.chunks[0] == TIME_CHUNK
        self.arr, self.n, self.index, self.block = arr, n, tuple(index), block
        self.item_shape, self.dtype = tuple(item_shape), dtype
        self.pool = ThreadPoolExecutor(threads)
        self.pending: list = []
        self.max_pending = threads
        self._new(0)

    def _new(self, k0: int):
        self.k0 = k0
        self.buf = np.full((min(self.block, self.n - k0), *self.item_shape), np.nan, dtype=self.dtype)
        self.any = False

    def put(self, k: int, value):
        """Set step k. Steps must arrive in order (ex.map preserves it)."""
        while k >= self.k0 + len(self.buf):
            self._flush()
        self.buf[k - self.k0] = value
        self.any = True

    def _flush(self):
        if self.any:
            sel = (slice(self.k0, self.k0 + len(self.buf)), *self.index)
            buf = self.buf

            def write():
                self.arr[sel] = buf

            self.pending.append(self.pool.submit(write))
            while len(self.pending) > self.max_pending:
                self.pending.pop(0).result()  # bound memory; re-raises write errors
        self._new(self.k0 + len(self.buf))

    def close(self):
        if self.k0 < self.n:
            self._flush()
        for f in self.pending:
            f.result()
        self.pending.clear()
        self.pool.shutdown()


def open_store(path: str):
    """A zarr store for a local path or an s3:// URL (credentials from the environment/instance role)."""
    if path.startswith("s3://"):
        from zarr.storage import FsspecStore

        return FsspecStore.from_url(path, storage_options={"anon": False})
    return path


def create_store(store, times, hours, target_sids: list[str]):
    import zarr

    root = zarr.open_group(store, mode="w", zarr_format=2)
    ny, nx = TARGET.ny, TARGET.nx
    nt, nh = len(times), len(hours)

    from numcodecs import Blosc

    compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)

    def arr(name, shape, dims, dtype, chunks, fill=np.nan):
        a = root.create_array(name, shape=shape, chunks=chunks, dtype=dtype, fill_value=fill, compressors=compressor)
        a.attrs["_ARRAY_DIMENSIONS"] = list(dims)
        return a

    T = TIME_CHUNK
    arr("goes", (nt, len(goes.BANDS), ny, nx), ("time", "goes_band", "y", "x"), "float16", (T, len(goes.BANDS), ny, nx))
    arr("goes_sat", (nt,), ("time",), "int8", (nt,), fill=None)
    arr("mrms", (nt, len(mrms.PRODUCTS), ny, nx), ("time", "mrms_product", "y", "x"), "float16", (T, len(mrms.PRODUCTS), ny, nx))
    arr("stations", (nt, len(S.CHANNELS) + 1, ny, nx), ("time", "station_channel", "y", "x"), "float32", (T, len(S.CHANNELS) + 1, ny, nx))
    arr("hrrr", (nh, len(hrrr.CHANNELS), ny, nx), ("hour", "hrrr_channel", "y", "x"), "float32", (1, len(hrrr.CHANNELS), ny, nx))
    arr("targets", (nt, len(target_sids), len(S.CHANNELS)), ("time", "target_station", "station_channel_t"), "float32", (nt, len(target_sids), len(S.CHANNELS)))

    def coord(name, values, dims, dtype=None):
        values = np.asarray(values)
        a = root.create_array(name, shape=values.shape, dtype=dtype or values.dtype, chunks=values.shape, fill_value=None)
        a[...] = values
        a.attrs["_ARRAY_DIMENSIONS"] = list(dims)
        return a

    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    t = coord("time", ((times - epoch) // pd.Timedelta(seconds=1)).to_numpy().astype("int64"), ("time",))
    t.attrs.update(units="seconds since 1970-01-01", calendar="proleptic_gregorian")
    h = coord("hour", ((hours - epoch) // pd.Timedelta(seconds=1)).to_numpy().astype("int64"), ("hour",))
    h.attrs.update(units="seconds since 1970-01-01", calendar="proleptic_gregorian")
    coord("goes_band", np.array(goes.BANDS, dtype="int16"), ("goes_band",))
    coord("mrms_product", np.array(list(mrms.PRODUCTS), dtype="U8"), ("mrms_product",))
    coord("station_channel", np.array(S.CHANNELS + ["mask"], dtype="U8"), ("station_channel",))
    coord("station_channel_t", np.array(S.CHANNELS, dtype="U8"), ("station_channel_t",))
    coord("hrrr_channel", np.array(hrrr.CHANNELS, dtype="U8"), ("hrrr_channel",))
    coord("target_station", np.array(target_sids, dtype="U8"), ("target_station",))
    lon, lat = TARGET.lonlat
    coord("lat", lat.astype("float32"), ("y", "x"))
    coord("lon", lon.astype("float32"), ("y", "x"))
    coord("y", TARGET.y.astype("float64"), ("y",))
    coord("x", TARGET.x.astype("float64"), ("x",))
    root.attrs.update(
        grid=TARGET.name, grid_i0=TARGET.i0, grid_j0=TARGET.j0, grid_factor=TARGET.factor,
        crs=G.HRRR_PROJ4, created=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        note="GOES = latest scan ended by each step; MRMS = latest file at/before step; "
             "HRRR at valid time (apply 1 h latency when sampling); targets = nearest report within 15 min",
        hrrr_winds="earth-relative",
    )
    return root


def write_static(root, hrrr_static_grib: str):
    """Terrain and land mask from the HRRR static GRIB (HGT/LAND surface)."""
    import eccodes

    with open(hrrr_static_grib, "rb") as f:
        while (g := eccodes.codes_grib_new_from_file(f)) is not None:
            name = {"orog": "terrain", "lsm": "land"}.get(eccodes.codes_get(g, "shortName"))
            if name:
                v = eccodes.codes_get_values(g).reshape(G.HRRR_NY, G.HRRR_NX)
                vals = TARGET.coarsen_hrrr(v).astype("float32")
                a = root.create_array(name, shape=vals.shape, dtype="float32", chunks=vals.shape, fill_value=None)
                a[...] = vals
                a.attrs["_ARRAY_DIMENSIONS"] = ["y", "x"]
            eccodes.codes_release(g)


def build(
    start: str,
    end: str,
    out: str,
    iem_dir: str,
    hrrr_static: str,
    stations_csv: str = "config/stations.csv",
    workers: int = 8,
):
    import zarr

    t0 = pd.Timestamp(start, tz="UTC") - LOOKBACK
    t1 = pd.Timestamp(end, tz="UTC")
    times = pd.date_range(t0, t1, freq=STEP, inclusive="left")
    hours = pd.date_range(t0.floor("h") - pd.Timedelta(hours=1), t1, freq="h", inclusive="left")

    table = pd.read_csv(stations_csv, keep_default_na=False)
    target_sids = table.loc[table["role"].isin(["target", "holdout"]), "sid"].tolist()
    store = open_store(out)
    root = create_store(store, times, hours, target_sids)
    write_static(root, hrrr_static)

    # Stations (fast, in-process)
    paths = sorted(Path(iem_dir).glob("*.csv"))
    raw = S.load_reports(paths)
    raw = raw[(raw["valid"] >= t0 - pd.Timedelta(hours=2)) & (raw["valid"] < t1 + pd.Timedelta(hours=1))]
    obs = S.to_si(S.qc(raw))
    log.info("stations: %d reports from %d files", len(obs), len(paths))
    day = WRITE_BLOCK  # 10-min steps per day; a month at once would be ~6 GB in memory
    for k in range(0, len(times), day):
        root["stations"][k : k + day] = S.grid_inputs(obs, times[k : k + day], table, TARGET)
    root["targets"][...] = S.point_targets(obs, times, target_sids)

    # GOES
    gfiles = goes_files(times)
    log.info("GOES: %d/%d steps have a scan", sum(f is not None for f in gfiles), len(times))
    sats = np.zeros(len(times), dtype="int8")
    failed = 0
    w = BlockWriter(root["goes"], len(times), root["goes"].shape[1:], np.float16)
    with ProcessPoolExecutor(workers, mp_context=SPAWN) as ex:
        for k, res in enumerate(ex.map(_goes_one, gfiles, chunksize=4)):
            if isinstance(res, Failed):
                failed += 1
                log.warning("GOES step %d failed: %s", k, res)
                if k >= 40 and failed > k / 2:
                    raise RuntimeError(f"GOES: {failed} of the first {k + 1} steps failed; stopping")
            elif res is not None:
                w.put(k, res[0])
                sats[k] = res[1]
            if k % 144 == 0:
                log.info("GOES %d/%d", k, len(times))
    w.close()
    root["goes_sat"][...] = sats
    log.info("GOES done; %d steps failed", failed)

    # MRMS
    for p_idx, product in enumerate(mrms.PRODUCTS):
        mfiles = mrms_files(times, product)
        log.info("MRMS %s: %d/%d steps have a file", product, sum(f is not None for f in mfiles), len(times))
        failed = 0
        w = BlockWriter(root["mrms"], len(times), root["mrms"].shape[2:], np.float16, index=(p_idx,))
        with ProcessPoolExecutor(workers, mp_context=SPAWN) as ex:
            for k, res in enumerate(ex.map(_mrms_one, [(product, f) for f in mfiles], chunksize=8)):
                if isinstance(res, Failed):
                    failed += 1
                    log.warning("MRMS %s step %d failed: %s", product, k, res)
                elif res is not None:
                    w.put(k, res)
                if k % 720 == 0:
                    log.info("MRMS %s %d/%d", product, k, len(times))
        w.close()  # this product's writes finish before the next product reads its chunks
        log.info("MRMS %s done; %d steps failed", product, failed)

    # HRRR
    with ThreadPoolExecutor(max(2, workers // 2)) as ex:
        for k, res in enumerate(ex.map(_hrrr_one, hours)):
            if res is not None:
                root["hrrr"][k] = res
    log.info("HRRR: %d hours", len(hours))

    zarr.consolidate_metadata(store, zarr_format=2)
    log.info("done: %s", out)


# ------------------------------------------------------- HRRR forecast stores

def hrrrf_box():
    """The part of the domain the HRRR forecast stores keep: the samples' 192x192 input
    window around 12N, clipped to the domain -> (x0, y0, nx, ny)."""
    from windsock import samples as SM

    x0, y0 = max(0, SM.CX - SM.INPUT // 2), max(0, SM.CY - SM.INPUT // 2)
    x1, y1 = min(TARGET.nx, SM.CX + SM.INPUT // 2), min(TARGET.ny, SM.CY + SM.INPUT // 2)
    return x0, y0, x1 - x0, y1 - y0


def _hrrrf_one(item):
    init, fh = item
    x0, y0, nx, ny = hrrrf_box()
    try:
        f = hrrr.fetch_forecast(init.to_pydatetime().replace(tzinfo=None), fh, TARGET, workers=6)
        for c, (off, scale) in hrrr.FCST_ENCODE.items():
            i = hrrr.FCST_CHANNELS.index(c)
            f[i] = (f[i] - off) / scale
        return f[:, y0:y0 + ny, x0:x0 + nx].astype(np.float16)
    except Exception as e:
        return Failed(f"{init} f{fh:02d}: {e}")


def build_hrrr_forecasts(start: str, end: str, out: str, workers: int = 16):
    """
    A companion store of HRRR forecasts for the month store built from the same
    start/end: hrrrf (hour, fh, channel, y, x) float16 holds forecast hours
    1..FCST_HOURS of the run initialized at each `hour` (the main store's hour axis),
    so a sample issued at T reads the run from floor(T - 1 h) at its valid time.
    Only the samples' input window is kept (hrrrf_box; attrs x0, y0 locate it in the domain).
    A missing run or file is NaN. Chunks are one (hour, fh) field stack.
    """
    import zarr
    from numcodecs import Blosc

    t0 = pd.Timestamp(start, tz="UTC") - LOOKBACK
    t1 = pd.Timestamp(end, tz="UTC")
    hours = pd.date_range(t0.floor("h") - pd.Timedelta(hours=1), t1, freq="h", inclusive="left")
    nh, nf, nc = len(hours), hrrr.FCST_HOURS, len(hrrr.FCST_CHANNELS)
    x0, y0, bx, by = hrrrf_box()
    store = open_store(out)
    root = zarr.open_group(store, mode="w", zarr_format=2)
    comp = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    a = root.create_array("hrrrf", shape=(nh, nf, nc, by, bx), chunks=(1, 1, nc, by, bx),
                          dtype="float16", fill_value=np.nan, compressors=comp)
    a.attrs["_ARRAY_DIMENSIONS"] = ["hour", "fh", "hrrrf_channel", "y", "x"]
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    for name, vals, dims in (("hour", ((hours - epoch) // pd.Timedelta(seconds=1)).to_numpy().astype("int64"), ("hour",)),
                             ("fh", np.arange(1, nf + 1, dtype="int16"), ("fh",)),
                             ("hrrrf_channel", np.array(hrrr.FCST_CHANNELS, dtype="U8"), ("hrrrf_channel",))):
        c = root.create_array(name, shape=vals.shape, dtype=vals.dtype, chunks=vals.shape, fill_value=None)
        c[...] = vals
        c.attrs["_ARRAY_DIMENSIONS"] = list(dims)
    root["hour"].attrs.update(units="seconds since 1970-01-01", calendar="proleptic_gregorian")
    root.attrs.update(grid=TARGET.name, crs=G.HRRR_PROJ4, hrrr_winds="earth-relative", x0=x0, y0=y0,
                      created=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                      note="hrrrf[h, f] = run initialized at hour[h], forecast hour fh[f]; stored (x - offset) / scale",
                      encode={k: list(v) for k, v in hrrr.FCST_ENCODE.items()})

    items = [(h, f) for h in hours for f in range(1, nf + 1)]
    failed = 0
    writes = ThreadPoolExecutor(8)
    pending = []
    with ProcessPoolExecutor(workers, mp_context=SPAWN) as ex:
        for n, res in enumerate(ex.map(_hrrrf_one, items, chunksize=2)):
            if isinstance(res, Failed):
                failed += 1
                log.warning("HRRR forecast failed: %s", res)
                if n >= 80 and failed > n / 2:
                    raise RuntimeError(f"HRRR forecasts: {failed} of the first {n + 1} failed; stopping")
                continue
            h, f = divmod(n, nf)
            pending.append(writes.submit(a.__setitem__, (h, f), res))
            if len(pending) > 64:
                pending.pop(0).result()
            if n % (nf * 48) == 0:
                log.info("HRRR forecasts %d/%d", n, len(items))
    for p in pending:
        p.result()
    writes.shutdown()
    zarr.consolidate_metadata(store, zarr_format=2)
    log.info("HRRR forecasts done: %d hours x %d forecast hours, %d failed: %s", nh, nf, failed, out)
    return failed

"""
Training samples from a month store (windsock/build.py) for metnet3-pytorch.

Geometry (9 km cells; metnet3's "4 km" level is our 9 km level):
  input_2496  INPUT x INPUT (192 = 1,728 km) centered on 12N. MetNet-3 always
              predicts the center of its input, so the window is centered on 12N
              itself. Cells beyond the domain (7 columns past HRRR's east edge)
              are zero with a 0 in the in-domain mask channel.
  input_4996  2*INPUT cells (3,456 km) around the same center, 2x2-averaged to
              INPUT x INPUT at 18 km. Mostly outside the 2,100 km domain, so it
              carries the in-domain mask too.
  targets     OUT x OUT (32 = 288 km) at the center: OUTPUT_12N minus its last
              row and column. Station targets are bin indices at station cells
              and -100 (cross-entropy's ignore index) everywhere else.
  precip      MRMS rate at lead time on the same box, nearest-upsampled 4x
              (metnet3 predicts precipitation at 4x the surface resolution).

Each sample is (issue time T, lead L in 10-min steps 1..36). Inputs use only data
available at T: GOES and MRMS up to T, station grids at T and T-1 h, and HRRR from
the latest hour at or before T - 1 h (HRRR's latency).

Optional (hrrrf=True): the same HRRR run's forecast for the valid time T + L, from
the companion store <zarr_dir>/hrrrf/YYYY-MM.zarr (windsock.build.build_hrrr_forecasts),
linearly interpolated between the bracketing forecast hours. It goes into
input_2496 as 24 normalized channels plus an availability mask and the forecast
age (hours since the run's start, / 8).

Station dropout (training only): sample(..., drop=r) hides each station cell of
the input grids with probability r (values and mask, at both station frames), so
the model learns to forecast at stations it can't see (MetNet-3's densification;
holdout stations are always unseen). box_drop=True hides every station in the
output box (practice for the holdout situation).

Anchored targets (anchor=True, seed3 on): temperature and dewpoint are predicted
as the change from an anchor, in 0.1 K bins: the station cell's latest
observation where the model can see it, else the HRRR forecast for the valid time
at that cell (else the T - 1 h analysis). Four input channels carry the anchor
values and which kind each is. Gust events (gust-or-sustained >= 15/20/25 kt) get
their own yes/no targets g15/g20/g25. sample() then also returns "anchor"
((stations, 2): the t and td anchors), which is not a model input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from windsock import grid as G

INPUT = 192
OUT = 32
LEADS = 36                    # 10-min steps: 10 min .. 6 h
GOES_FRAMES = (0, 1, 2, 3, 4, 5)   # steps back from T: the last hour
MRMS_FRAMES = (0, 1, 2)            # last 30 min
STATION_FRAMES = (0, 6)            # T and T - 1 h
TARGET_VARS = ("t", "td", "u", "v", "gust")   # station_channel_t order: t td u v gust p
BINS = {  # equal-width bins over a physical range (SI units)
    "t": (128, 240.0, 310.0),
    "td": (128, 230.0, 300.0),
    "u": (128, -25.0, 25.0),
    "v": (128, -25.0, 25.0),
    "gust": (128, 0.0, 35.0),
}
ANCHOR_VARS = {"dt": 0, "dtd": 1}          # change targets -> station channel (t, td)
BINS["dt"] = (240, -12.0, 12.0)
BINS["dtd"] = (240, -12.0, 12.0)
EVENTS = {"g15": 15, "g20": 20, "g25": 25}   # yes/no gust targets (kt)
KT = 0.514444


def surface_vars(anchor: bool = False) -> tuple:
    return ("dt", "dtd", "u", "v", "gust", *EVENTS) if anchor else TARGET_VARS


def surface_bins(anchor: bool = False) -> dict:
    return {v: (2 if v in EVENTS else BINS[v][0]) for v in surface_vars(anchor)}


PRECIP_BINS = 64              # MRMS rate (mm/h): bin 0 = dry, then log-spaced to 100 mm/h
IGNORE = -100
CLIP = 10.0                   # normalized inputs are clipped to +-CLIP (MRMS is heavy-tailed: mostly 0, rare cores)

# 12N's domain cell is the window center; the target box starts at OUTPUT_12N's origin.
_ox, _oy = G.OUTPUT_12N.offset_in(G.DOMAIN)
CX, CY = _ox + OUT // 2, _oy + OUT // 2


def window(a: np.ndarray, cx: int, cy: int, n: int) -> np.ndarray:
    """(..., ny, nx) -> (..., n, n) centered on (cx, cy) so that the n//2 cell is the
    center; cells outside the array are NaN."""
    ny, nx = a.shape[-2:]
    x0, y0 = cx - n // 2, cy - n // 2
    out = np.full(a.shape[:-2] + (n, n), np.nan, dtype=np.float32)
    xs, ys = max(0, x0), max(0, y0)
    xe, ye = min(nx, x0 + n), min(ny, y0 + n)
    if xs < xe and ys < ye:
        out[..., ys - y0:ye - y0, xs - x0:xe - x0] = a[..., ys:ye, xs:xe]
    return out


def coarsen2(a: np.ndarray) -> np.ndarray:
    """2x2 nan-mean over the last two axes (all-NaN blocks stay NaN)."""
    import warnings

    s = a.shape
    b = a.reshape(s[:-2] + (s[-2] // 2, 2, s[-1] // 2, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(b, axis=(-3, -1)).astype(np.float32)


def bin_index(x: np.ndarray, var: str) -> np.ndarray:
    n, lo, hi = BINS[var]
    i = np.floor((x - lo) / (hi - lo) * n)
    i = np.clip(i, 0, n - 1)
    return np.where(np.isfinite(x), i, IGNORE).astype(np.int64)


def bin_centers(var: str) -> np.ndarray:
    n, lo, hi = BINS[var]
    return lo + (np.arange(n) + 0.5) * (hi - lo) / n


PRECIP_EDGES = np.concatenate([[0.1], np.geomspace(0.1, 100.0, PRECIP_BINS - 1)[1:]])


def precip_index(r: np.ndarray) -> np.ndarray:
    i = np.searchsorted(PRECIP_EDGES, np.nan_to_num(r, nan=0.0), side="right")
    i = np.clip(i, 0, PRECIP_BINS - 1)
    return np.where(np.isfinite(r), i, IGNORE).astype(np.int64)


class MonthSamples:
    """Random-access samples from one month store. Open it inside each DataLoader
    worker (zarr handles aren't shared across processes)."""

    def __init__(self, path: str, stations_csv: str, stats: dict | None = None, roles=("target",),
                 hrrrf: bool = False, anchor: bool = False):
        import zarr

        self.path = path
        self.anchor = anchor
        self.f = None
        if hrrrf:
            parent, name = str(path).rstrip("/").rsplit("/", 1)   # also works for s3:// URLs
            self.f = zarr.open_group(f"{parent}/hrrrf/{name}", mode="r")
            self.f_hours = pd.to_datetime(self.f["hour"][:], unit="s", utc=True)
            self.f_x0, self.f_y0 = int(self.f.attrs["x0"]), int(self.f.attrs["y0"])
            self.f_nf = self.f["hrrrf"].shape[1]
        r = zarr.open_group(path, mode="r")
        self.r = r
        self.times = pd.to_datetime(r["time"][:], unit="s", utc=True)
        self.hours = pd.to_datetime(r["hour"][:], unit="s", utc=True)
        self.step = self.times[1] - self.times[0]
        assert self.step == pd.Timedelta(minutes=10)
        self.hrrr_channels = list(r["hrrr_channel"][:])
        self.goes_bands = list(r["goes_band"][:])

        tab = pd.read_csv(stations_csv, keep_default_na=False).set_index("sid")
        sids = list(r["target_station"][:])
        x0, y0 = CX - OUT // 2, CY - OUT // 2
        keep = []
        for k, s in enumerate(sids):
            if tab.at[s, "role"] not in roles:
                continue
            px, py = int(tab.at[s, "domain_ix"]) - x0, int(tab.at[s, "domain_iy"]) - y0
            if 0 <= px < OUT and 0 <= py < OUT:
                keep.append((k, s, px, py))
        self.target_stations = keep
        self.box0 = (x0, y0)                       # output box origin in domain cells

        # static fields over the input window
        self.static = np.stack([window(r[n][:], CX, CY, INPUT) for n in ("terrain", "land", "lat", "lon")])
        dom = np.ones((r["terrain"].shape), dtype=np.float32)
        self.inmask = np.nan_to_num(window(dom, CX, CY, INPUT))
        self.inmask_wide = np.nan_to_num(coarsen2(window(dom, CX, CY, 2 * INPUT)))
        self.stats = stats or self.compute_stats()

    # ------------------------------------------------------------------ stats
    def compute_stats(self, n: int = 48, seed: int = 0) -> dict:
        """Per-channel mean and std from n random steps (smoke test: this month)."""
        rng = np.random.default_rng(seed)
        steps = np.sort(rng.choice(len(self.times), size=n, replace=False))
        hours = np.sort(rng.choice(len(self.hours), size=min(n, len(self.hours)), replace=False))

        def ms(a):  # (n, c, y, x) -> mean, std per c
            a = a.astype(np.float32)
            m = np.nanmean(a, axis=(0, 2, 3))
            s = np.nanstd(a, axis=(0, 2, 3))
            return np.nan_to_num(m).tolist(), np.maximum(np.nan_to_num(s, nan=1.0), 1e-3).tolist()

        out = {}
        for name in ("goes", "mrms"):
            out[name] = ms(np.stack([self.r[name][int(k)] for k in steps]))
        out["stations"] = ms(np.stack([self.r["stations"][int(k)][:-1] for k in steps]))  # values, not the mask
        out["hrrr"] = ms(np.stack([self.r["hrrr"][int(k)] for k in hours]))
        out["static"] = ms(self.static[None])
        if self.f is not None:
            fh = rng.integers(0, self.f_nf, size=len(hours))
            fi = np.sort(rng.choice(len(self.f_hours), size=len(hours), replace=len(hours) > len(self.f_hours)))
            out["hrrrf"] = ms(np.stack([self.f["hrrrf"][int(i), int(j)] for i, j in zip(fi, fh)]))
        return out

    def hrrr_forecast(self, init: pd.Timestamp, valid: pd.Timestamp, raw: bool = False):
        """(channels + 2, INPUT, INPUT): the run from `init` interpolated to `valid`,
        normalized (missing -> 0), then an availability mask and the age / 8.
        raw=True also returns the interpolated stored values over the store's box."""
        x = (valid - init) / pd.Timedelta(hours=1)
        f0 = int(np.clip(np.floor(x), 1, self.f_nf))
        f1 = min(f0 + 1, self.f_nf)
        w = float(np.clip(x - f0, 0.0, 1.0))
        nc = self.f["hrrrf"].shape[2]
        i = int(np.searchsorted(self.f_hours.values, init.to_datetime64()))
        if i < len(self.f_hours) and self.f_hours[i] == init:
            a = self.f["hrrrf"][i, f0 - 1].astype(np.float32)
            if w > 0 and f1 != f0:
                a = (1 - w) * a + w * self.f["hrrrf"][i, f1 - 1].astype(np.float32)
        else:
            a = np.full((nc,) + self.f["hrrrf"].shape[-2:], np.nan, dtype=np.float32)
        stored = a
        cx, cy = CX - self.f_x0, CY - self.f_y0
        a = window(a, cx, cy, INPUT)
        ok = np.isfinite(a[0]).astype(np.float32)
        a = np.nan_to_num(self._norm(a, "hrrrf"))
        age = np.full((1, INPUT, INPUT), x / 8.0, dtype=np.float32)
        out = np.concatenate([a, ok[None], age])
        return (out, stored) if raw else out

    def _norm(self, a: np.ndarray, name: str) -> np.ndarray:
        """Normalize per channel; the channel axis is always third from last."""
        m, s = (np.asarray(v, dtype=np.float32).reshape(-1, 1, 1) for v in self.stats[name])
        return (a - m) / s

    # ---------------------------------------------------------------- indexing
    def issue_steps(self, every: int = 3, days=None) -> np.ndarray:
        """Step indices usable as issue times: enough history and LEADS steps ahead.
        every=3 -> one sample every 30 min. days: optional list of 'YYYY-MM-DD'."""
        first = max(max(GOES_FRAMES), max(STATION_FRAMES), max(MRMS_FRAMES))
        k = np.arange(first, len(self.times) - LEADS)
        k = k[(self.times[k].minute % (10 * every)) == 0]
        k = k[self.times[k] - pd.Timedelta(hours=2) >= self.hours[0]]
        if days is not None:
            d = set(days)
            k = np.array([i for i in k if self.times[i].strftime("%Y-%m-%d") in d])
        return k

    def hrrr_hour_index(self, t: pd.Timestamp) -> int:
        """Latest HRRR hour at or before t."""
        return int(np.searchsorted(self.hours.values, t.to_datetime64(), side="right") - 1)

    def sample(self, k: int, lead: int, drop: float = 0.0, rng=None, box_drop: bool = False) -> dict:
        r = self.r
        T = self.times[k]
        tv = k + lead

        # ---- input_2496 (INPUT, 9 km)
        goes = np.stack([r["goes"][k - f] for f in GOES_FRAMES]).astype(np.float32)      # (F, 8, ny, nx)
        mrms = np.stack([r["mrms"][k - f] for f in MRMS_FRAMES]).astype(np.float32)      # (F, 3, ny, nx)
        stat = np.stack([r["stations"][k - f] for f in STATION_FRAMES]).astype(np.float32)  # (F, 7, ny, nx)
        goes_nan = np.isnan(goes[0, 0])
        mrms_nan = np.isnan(mrms[0, 0])
        goes = self._norm(goes, "goes")
        mrms = self._norm(mrms, "mrms")
        raw0 = stat[0].copy()                  # (7, ny, nx) station grid at T, for anchors
        stat = np.concatenate([self._norm(stat[:, :-1], "stations"), np.nan_to_num(stat[:, -1:])], axis=1)
        hide = np.zeros(stat.shape[-2:], dtype=bool)
        if drop > 0:
            rng = rng or np.random.default_rng()
            hide |= rng.random(hide.shape) < drop
        if box_drop:
            bx, by = self.box0
            hide[by:by + OUT, bx:bx + OUT] = True
        if hide.any():
            stat[:, :, hide] = 0.0            # values (0 = the mean, as for no report) and mask
        hod = 2 * np.pi * (T.hour + T.minute / 60) / 24
        doy = 2 * np.pi * T.dayofyear / 365.25
        consts = np.array([np.sin(hod), np.cos(hod), np.sin(doy), np.cos(doy), float(r["goes_sat"][k] == 19)],
                          dtype=np.float32)
        fine_dom = np.concatenate([
            goes.reshape(-1, *goes.shape[-2:]), mrms.reshape(-1, *mrms.shape[-2:]),
            stat.reshape(-1, *stat.shape[-2:]),
            goes_nan[None].astype(np.float32), mrms_nan[None].astype(np.float32),
        ])
        fine = np.nan_to_num(window(fine_dom, CX, CY, INPUT))
        static = np.nan_to_num(self._norm(self.static, "static"))
        cons = np.broadcast_to(consts[:, None, None], (len(consts), INPUT, INPUT))
        parts = [fine, static, self.inmask[None], cons]
        hi0 = self.hrrr_hour_index(T - pd.Timedelta(hours=1))
        fraw = None
        if self.f is not None:
            fc, fraw = self.hrrr_forecast(self.hours[hi0], self.times[k + lead], raw=True)
            parts.append(fc)
        anchors = None
        if self.anchor:
            anchors, achan = self._anchors(raw0, hide, fraw, hi0)
            parts.append(achan)
        input_2496 = np.clip(np.concatenate(parts), -CLIP, CLIP).astype(np.float32)

        # ---- input_4996 (INPUT at 18 km over 2 * INPUT cells): latest GOES + MRMS
        wide_dom = np.concatenate([goes[0], mrms[0]])
        wide = np.nan_to_num(coarsen2(window(wide_dom, CX, CY, 2 * INPUT)))
        input_4996 = np.clip(np.concatenate([wide, self.inmask_wide[None]]), -CLIP, CLIP).astype(np.float32)

        # ---- HRRR input (latest hour <= T - 1 h) and target (hour nearest T + lead)
        hi = self.hrrr_hour_index(T - pd.Timedelta(hours=1))
        hmean = np.asarray(self.stats["hrrr"][0], dtype=np.float32).reshape(-1, 1, 1)
        # raw (the model normalizes HRRR itself); missing and out-of-domain cells get the
        # channel mean, which normalizes to 0
        hrrr_in = window(r["hrrr"][hi].astype(np.float32), CX, CY, INPUT)
        hrrr_in = np.where(np.isfinite(hrrr_in), hrrr_in, hmean).astype(np.float32)
        stale = np.full((1, INPUT, INPUT), (T - self.hours[hi]) / pd.Timedelta(hours=1), dtype=np.float32)
        tvt = self.times[tv]
        ht = int(np.argmin(np.abs((self.hours - tvt) / pd.Timedelta(minutes=1))))
        hrrr_tgt = window(r["hrrr"][ht].astype(np.float32), CX, CY, OUT)   # raw: the model normalizes
        hrrr_tgt = np.where(np.isfinite(hrrr_tgt), hrrr_tgt, hmean).astype(np.float32)

        # ---- station targets at T + lead
        tg = r["targets"][tv]                         # (53, 6)
        surf = {v: np.full((OUT, OUT), IGNORE, dtype=np.int64) for v in surface_vars(self.anchor)}
        for i, (k_st, _, px, py) in enumerate(self.target_stations):
            for j, v in enumerate(TARGET_VARS):
                if self.anchor and v in ("t", "td"):
                    continue
                surf[v][py, px] = bin_index(np.array(tg[k_st, j]), v)
            if self.anchor:
                for v, j in ANCHOR_VARS.items():
                    surf[v][py, px] = bin_index(np.array(tg[k_st, j] - anchors[i, j]), v)
                g = tg[k_st, TARGET_VARS.index("gust")]
                for v, thr in EVENTS.items():
                    surf[v][py, px] = IGNORE if not np.isfinite(g) else int(g >= thr * KT)

        # ---- precip target: MRMS rate at T + lead
        rate = r["mrms"][tv][list(r["mrms_product"][:]).index("rate")].astype(np.float32)
        p = precip_index(window(rate, CX, CY, OUT))
        p = p.repeat(4, axis=0).repeat(4, axis=1)

        out = dict(lead_times=np.int64(lead), input_2496=input_2496, input_4996=input_4996,
                   hrrr_input_2496=hrrr_in, hrrr_stale_state=stale, hrrr_target=hrrr_tgt,
                   surface_targets=surf, precipitation_targets={"mrms_rate": p})
        if self.anchor:
            out["anchor"] = anchors
        return out

    def _anchors(self, raw0, hide, fraw, hi):
        """Per target station (t, td) anchors and the 4 anchor input channels
        (t and td anchor normalized like station inputs, obs-anchor mask, HRRR-anchor mask)."""
        from windsock import hrrr as H

        n = len(self.target_stations)
        anchors = np.full((n, 2), np.nan, dtype=np.float32)
        chan = np.zeros((4, INPUT, INPUT), dtype=np.float32)
        bx, by = self.box0
        m, sd = (np.asarray(v, dtype=np.float32) for v in self.stats["stations"])
        ana = None
        for i, (_, _, px, py) in enumerate(self.target_stations):
            dx, dy = px + bx, py + by
            seen = raw0[-1, dy, dx] > 0 and not hide[dy, dx]
            for j in (0, 1):                                   # t, td
                v = raw0[j, dy, dx] if seen else np.nan
                kind = 2
                if not np.isfinite(v):
                    kind = 3
                    if fraw is not None:
                        c = H.FCST_CHANNELS.index(("t2m", "d2m")[j])
                        v = fraw[c, dy - self.f_y0, dx - self.f_x0] + 273.15
                    if not np.isfinite(v):
                        if ana is None:
                            ana = self.r["hrrr"][hi]
                        v = ana[self.hrrr_channels.index(("t2m", "d2m")[j]), dy, dx]
                anchors[i, j] = v
                if np.isfinite(v):
                    ix, iy = dx - (CX - INPUT // 2), dy - (CY - INPUT // 2)
                    chan[j, iy, ix] = np.clip((v - m[j]) / sd[j], -CLIP, CLIP)
                    chan[kind, iy, ix] = 1.0
        return anchors, chan


def merged_stats(paths: list[str], stations_csv: str, n_months: int = 6, steps_per_month: int = 24,
                 hrrrf: bool = False) -> dict:
    """Channel stats pooled over up to n_months stores spread across the list (equal
    weight per month; std combines within- and between-month variance)."""
    pick = [paths[int(i)] for i in np.linspace(0, len(paths) - 1, min(n_months, len(paths)))]
    per = [_stats_only(p, stations_csv, steps_per_month, hrrrf) for p in pick]
    out = {}
    for k in per[0]:
        means = np.array([s[k][0] for s in per], dtype=np.float64)
        stds = np.array([s[k][1] for s in per], dtype=np.float64)
        mu = means.mean(0)
        var = (stds ** 2 + (means - mu) ** 2).mean(0)
        out[k] = (mu.tolist(), np.maximum(np.sqrt(var), 1e-3).tolist())
    return out


def _stats_only(path, stations_csv, n, hrrrf=False):
    ms = MonthSamples(path, stations_csv, stats={"static": ([0.0] * 4, [1.0] * 4)}, hrrrf=hrrrf)
    return ms.compute_stats(n=n)


class MultiSamples:
    """Samples across several month stores: index = (store, issue step). Stores are
    opened lazily (once per DataLoader worker)."""

    def __init__(self, paths: list[str], stations_csv: str, stats: dict, hrrrf: bool = False, anchor: bool = False):
        self.paths, self.stations_csv, self.stats, self.hrrrf = list(paths), stations_csv, stats, hrrrf
        self.anchor = anchor
        self._open: dict[int, MonthSamples] = {}

    def store(self, i: int) -> MonthSamples:
        if i not in self._open:
            self._open[i] = MonthSamples(self.paths[i], self.stations_csv, stats=self.stats, hrrrf=self.hrrrf,
                                         anchor=self.anchor)
        return self._open[i]

    def index(self, start=None, end=None, every: int = 3) -> np.ndarray:
        """(store, step) pairs for issue times in [start, end), one every 10*every min."""
        out = []
        for i in range(len(self.paths)):
            ms = self.store(i)
            k = ms.issue_steps(every=every)
            t = ms.times[k]
            ok = np.ones(len(k), bool)
            if start is not None:
                ok &= t >= pd.Timestamp(start, tz="UTC")
            if end is not None:
                ok &= t < pd.Timestamp(end, tz="UTC")
            out += [(i, int(s)) for s in k[ok]]
        return np.array(out, dtype=np.int64).reshape(-1, 2)

    def sample(self, store: int, step: int, lead: int, drop: float = 0.0, box_drop: bool = False) -> dict:
        return self.store(store).sample(step, lead, drop=drop, box_drop=box_drop)

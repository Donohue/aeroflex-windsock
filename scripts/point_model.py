#!/usr/bin/env python3
"""
Gradient-boosted point model: per-station forecasts of t, td, u, v, speed and
gust at leads 1-6 h. It's the strongest cheap baseline the neural model has to
beat: a LAMP-style statistical correction trained on our own data.

For each (issue time T, station, lead L) the model sees only what was available
at T:
  - HRRR at the station from the run initialized at T - 1 h: the forecast for
    T + L, and its forecast for T (so it can see how wrong HRRR is right now).
    Winds are rotated to earth-relative.
  - The station's latest report in (T - 60 min, T], and changes over 1 h and 3 h.
  - Recent gustiness at the station: peak gust over the last 1 h and 3 h, and how
    many reports in the last 3 h carried a gust group.
  - The latest reports and 3 h peak gust at FWN and MMU (the nearest long-record
    ASOS sites) and at upstream MPO, AVP, BGM and MDT.
  - Lead, hour of day (UTC), day of year, station ID, lat/lon/elevation.
It predicts the error of HRRR (obs - HRRR) and adds it back. One model per
variable covers all leads and stations. Gust (gust if reported, else sustained
speed, as in the training targets) gets 10/50/90 % quantile models; the median
is the point forecast.

Splits (CLAUDE.md): train Oct 2022 - Sep 2024. Jul-Sep 2024 is held out from the
first fit for early stopping, then the model is refit on the whole train period
with that many rounds. The validation year (Oct 2024 - Sep 2025) is only
predicted, never used to fit or choose anything. POINT_EVAL=test predicts the sealed test
year instead, with the same recipe.

Targets are the 46 target stations. The 7 holdout stations are predicted with the
station ID left blank, to see how well the model carries over to new sites.

Writes data/baselines/point_model/point_2024-10_2025-09.csv.gz, which
scripts/score_baselines.py picks up as the "point" source.

Usage:
  uv run --with pandas --with numpy --with pyproj --with scikit-learn scripts/point_model.py
"""

from __future__ import annotations

import glob
import os
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windsock import stations as S  # noqa: E402
from windsock.hrrr import rotate_winds  # noqa: E402

UTC = "UTC"
TRAIN = (pd.Timestamp("2022-10-01", tz=UTC), pd.Timestamp("2024-10-01", tz=UTC))
STOP_SPLIT = pd.Timestamp("2024-07-01", tz=UTC)  # early-stopping slice: Jul-Sep 2024
# Years to predict: POINT_EVAL=validation (default) or test (the sealed year, predicted once
# with the same recipe for a model chosen for publication; nothing is fit or chosen on it).
EVAL_PERIODS = {"validation": ("2024-10-01", "2025-10-01"), "test": ("2025-10-01", "2026-10-01")}
VAL = tuple(pd.Timestamp(x, tz=UTC) for x in EVAL_PERIODS[os.environ.get("POINT_EVAL", "validation")])
LEADS = range(1, 7)
OBS_VARS = ["t", "td", "u", "v", "speed", "gust", "p"]
HRRR_VARS = ["t", "td", "u", "v", "speed", "gust"]
HIST_VARS = ["gmax1", "gmax3", "ngust3"]  # recent gustiness (see load_obs)
# Nearest long-record sites, plus upstream sites to the W, NW and SW: fronts and
# gusty spells usually arrive from that side.
NEIGHBORS = ["FWN", "MMU", "MPO", "AVP", "BGM", "MDT"]
H = pd.Timedelta(hours=1)
TS = "datetime64[ns, UTC]"  # one time resolution everywhere (pandas reads CSV times as microseconds)

# variable -> (loss, quantile). Losses match how each is scored:
# t/td/u/v squared error (MAE / vector RMSE), speed and gust absolute error / median.
MODELS = {
    "t": ("squared_error", None),
    "td": ("squared_error", None),
    "u": ("squared_error", None),
    "v": ("squared_error", None),
    "speed": ("absolute_error", None),
    "gust": ("quantile", 0.5),
    "gust_q10": ("quantile", 0.1),
    "gust_q90": ("quantile", 0.9),
}
PARAMS = dict(learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0,
              max_bins=255, random_state=0)
MAX_ITER, PATIENCE = 1500, 30
RISK_THRESHOLDS_KT = (15, 20, 25)  # gust-risk classifiers (see main)

log = logging.getLogger("point_model")


# ---------------------------------------------------------------------------- data

def load_obs(sids):
    paths = [p for s in sids for p in glob.glob(str(ROOT / f"data/raw/iem/{s}_2022-10_2026-10.csv"))]
    raw = S.load_reports(paths)
    lo, hi = TRAIN[0] - pd.Timedelta(hours=6), VAL[1] + pd.Timedelta(hours=8)
    raw = raw[(raw["valid"] >= lo) & (raw["valid"] < hi)]
    obs = S.to_si(S.qc(raw))
    obs["speed"] = np.where(obs["u"].notna(), np.hypot(obs["u"], obs["v"]), obs["speed"])  # as score_baselines
    obs["valid"] = obs["valid"].astype(TS)
    obs = obs[["station", "valid", *OBS_VARS]].sort_values(["station", "valid"])
    # Recent gustiness, up to and including each report: peak gust-or-sustained over
    # the last 1 h and 3 h, and how many reports in the last 3 h carried a gust group.
    # Gusts come and go, so the latest report alone often misses a gusty spell.
    obs["has_gust"] = (obs["gust"] > obs["speed"] + 0.1).astype(float)
    g = obs.set_index("valid").groupby("station")
    obs["gmax1"] = g["gust"].rolling("1h").max().to_numpy()
    obs["gmax3"] = g["gust"].rolling("3h").max().to_numpy()
    obs["ngust3"] = g["has_gust"].rolling("3h").sum().to_numpy()
    return obs.drop(columns="has_gust").reset_index(drop=True)


def asof(obs, times, sids, direction, tolerance):
    """(time, station) -> the chosen report, as score_baselines.asof, plus its time."""
    grid = pd.MultiIndex.from_product([times, sids], names=["valid", "station"]).to_frame(index=False).sort_values("valid")
    o = obs[obs["station"].isin(sids)].sort_values("valid").rename(columns={"valid": "obs_time"})
    o["valid"] = o["obs_time"]
    m = pd.merge_asof(grid, o, on="valid", by="station", direction=direction, tolerance=tolerance)
    if direction == "backward":  # inputs use (T - window, T]
        old = (m["valid"] - m["obs_time"]) >= tolerance
        m.loc[old, OBS_VARS + HIST_VARS + ["obs_time"]] = np.nan
    return m.set_index(["valid", "station"])


def load_hrrr(table):
    files = sorted(glob.glob(str(ROOT / "data/baselines/hrrr_points/hrrr_points_*.csv.gz")))
    h = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    h["init"] = pd.to_datetime(h["init"], utc=True).astype(TS)
    lon = h["station"].map(dict(zip(table["sid"], table["lon"])))
    h["u"], h["v"] = rotate_winds(h["u"].to_numpy(), h["v"].to_numpy(), lon.to_numpy())
    h["speed"] = np.hypot(h["u"], h["v"])
    extra = []
    xf = sorted(glob.glob(str(ROOT / "data/baselines/hrrr_extra/hrrr_extra_*.csv.gz")))
    if xf:  # v3: fields that say whether wind aloft will mix down (extract_hrrr_points.py --extra)
        x = pd.concat((pd.read_csv(f) for f in xf), ignore_index=True)
        x["init"] = pd.to_datetime(x["init"], utc=True).astype(TS)
        xlon = x["station"].map(dict(zip(table["sid"], table["lon"]))).to_numpy()
        for lev in ("80", "925", "850"):
            u, v = rotate_winds(x[f"u{lev}"].to_numpy(), x[f"v{lev}"].to_numpy(), xlon)
            x[f"x_u{lev}"], x[f"x_v{lev}"], x[f"x_s{lev}"] = u, v, np.hypot(u, v)
        for c in ("wmax10", "t925", "t850", "hpbl", "fricv", "cape", "refc"):
            x[f"x_{c}"] = x[c]
        extra = [c for c in x.columns if c.startswith("x_")]
        h = h.merge(x[["init", "station", "lead_h", *extra]].drop_duplicates(["init", "station", "lead_h"]),
                    on=["init", "station", "lead_h"], how="left")
        log.info("HRRR extra fields from %d files: %.1f%% of rows matched", len(xf), 100 * h["x_s850"].notna().mean())
    # Issue time T uses the run from T - 1 h; its forecast hour L + 1 is valid at T + L.
    h["issue"] = h["init"] + H
    h["lead_h"] = h["lead_h"] - 1
    h = h[h["lead_h"].between(0, max(LEADS))]
    return h[["issue", "station", "lead_h", *HRRR_VARS, *extra]].drop_duplicates(["issue", "station", "lead_h"])


def build(obs, hrrr, table, sids, codes, start, end):
    """Feature rows for every (issue, station, lead) with issue in [start, end)."""
    issues = pd.date_range(start, end, freq="h", inclusive="left").astype(TS)
    ns = len(sids)
    iss = np.repeat(issues.to_numpy(), ns)
    sta = np.tile(np.array(sids, dtype=object), len(issues))
    base = pd.DataFrame({"issue": pd.to_datetime(iss, utc=True).astype(TS), "station": sta})

    def at(offset):
        t = issues - offset
        tab = asof(obs, t, sids, "backward", S.INPUT_WINDOW)
        return tab.reindex(pd.MultiIndex.from_arrays([t.repeat(ns), sta]))

    now, m1, m3 = at(pd.Timedelta(0)), at(H), at(3 * H)
    for v in OBS_VARS + HIST_VARS:
        base[f"now_{v}"] = now[v].to_numpy()
    obs_time = pd.to_datetime(pd.Series(now["obs_time"].to_numpy()), utc=True).astype(TS)
    base["now_age_min"] = ((base["issue"] - obs_time) / pd.Timedelta(minutes=1)).to_numpy()
    for v in ["t", "td", "u", "v", "gust", "p"]:
        base[f"d1_{v}"] = now[v].to_numpy() - m1[v].to_numpy()
    for v in ["t", "td", "u", "v", "p"]:
        base[f"d3_{v}"] = now[v].to_numpy() - m3[v].to_numpy()

    nb_tab = asof(obs, issues, NEIGHBORS, "backward", S.INPUT_WINDOW)
    for nb in NEIGHBORS:
        x = nb_tab.xs(nb, level="station").reindex(issues)
        for v in ["t", "td", "u", "v", "gust", "p", "gmax3"]:
            base[f"nb_{nb}_{v}"] = np.repeat(x[v].to_numpy(), ns)

    h0 = hrrr.loc[hrrr["lead_h"] == 0, ["issue", "station", *HRRR_VARS]].rename(columns={v: f"hrrr0_{v}" for v in HRRR_VARS})
    base = base.merge(h0, on=["issue", "station"], how="left")
    for v in HRRR_VARS:
        base[f"err0_{v}"] = base[f"now_{v}"] - base[f"hrrr0_{v}"]

    st = table.set_index("sid")
    base["lat"] = base["station"].map(st["lat"]).astype(float)
    base["lon"] = base["station"].map(st["lon"]).astype(float)
    base["elev"] = base["station"].map(st["elevation_m"]).astype(float)
    base["station_code"] = base["station"].map(codes).astype(float)  # NaN for holdouts
    base["hour"] = base["issue"].dt.hour
    doy = base["issue"].dt.dayofyear.to_numpy()
    base["doy_sin"], base["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)

    truth_times = pd.date_range(start + H, end + max(LEADS) * H, freq="h").astype(TS)
    truth = asof(obs, truth_times, sids, "nearest", S.TARGET_TOLERANCE)
    hl = hrrr[hrrr["lead_h"].isin(LEADS)].rename(columns={v: f"hrrr_{v}" for v in HRRR_VARS})

    frames = []
    for lead in LEADS:
        f = base.copy()
        f["lead_h"] = lead
        tv = truth.reindex(pd.MultiIndex.from_arrays([f["issue"] + lead * H, f["station"]]))
        for v in HRRR_VARS:
            f[f"obs_{v}"] = tv[v].to_numpy()
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df = df.merge(hl, on=["issue", "station", "lead_h"], how="left")
    for v in ["t", "u", "v", "gust"]:
        df[f"htrend_{v}"] = df[f"hrrr_{v}"] - df[f"hrrr0_{v}"]
    if "x_s850" in df:  # v3: how much stronger the wind is aloft, and how well mixed the low levels are
        df["x_lapse925"] = df["hrrr_t"] - df["x_t925"]          # K; large = well mixed
        df["x_lapse850"] = df["hrrr_t"] - df["x_t850"]
        df["x_mix925"] = df["x_s925"] - df["hrrr_speed"]       # wind waiting to mix down
        df["x_mix850"] = df["x_s850"] - df["hrrr_speed"]
        df["x_wmax_gap"] = df["x_wmax10"] - df["hrrr_speed"]
    return df


def feature_columns(df):
    skip = {"issue", "station"} | {f"obs_{v}" for v in HRRR_VARS}
    return [c for c in df.columns if c not in skip]


# ---------------------------------------------------------------------------- model

def target_of(name):
    return "gust" if name.startswith("gust") else name


def fit_one(name, Xtr, ytr, Xstop, ystop, Xall, yall, cat_idx):
    loss, q = MODELS[name]
    kw = dict(loss=loss, categorical_features=[cat_idx], **PARAMS)
    if q is not None:
        kw["quantile"] = q
    t0 = time.time()
    m = HistGradientBoostingRegressor(max_iter=MAX_ITER, early_stopping=True, n_iter_no_change=PATIENCE,
                                      scoring="loss", **kw)
    m.fit(Xtr, ytr, X_val=Xstop, y_val=ystop)
    n = max(50, m.n_iter_ - PATIENCE)
    final = HistGradientBoostingRegressor(max_iter=n, early_stopping=False, **kw)
    final.fit(Xall, yall)
    log.info("%-9s %4d rounds (early stop) -> refit on all train in %.0f s total", name, n, time.time() - t0)
    return final


def fit_risk(thr, Xtr, ytr, Xstop, ystop, Xall, yall, cat_idx):
    """Classifier for gust >= thr kt: early-stop on Jul-Sep 2024, refit on all train.
    Returns the final model and the early-stop model's probabilities on Jul-Sep 2024."""
    kw = dict(loss="log_loss", categorical_features=[cat_idx], **PARAMS)
    t0 = time.time()
    m = HistGradientBoostingClassifier(max_iter=MAX_ITER, early_stopping=True, n_iter_no_change=PATIENCE,
                                       scoring="loss", **kw)
    m.fit(Xtr, ytr, X_val=Xstop, y_val=ystop)
    p_stop = m.predict_proba(Xstop)[:, 1]
    n = max(50, m.n_iter_ - PATIENCE)
    final = HistGradientBoostingClassifier(max_iter=n, early_stopping=False, **kw).fit(Xall, yall)
    log.info("p_gust%-4d %4d rounds (early stop) -> refit on all train in %.0f s total", thr, n, time.time() - t0)
    return final, p_stop


def best_cutoff(p, y):
    """Probability cutoff that maximizes CSI (hits / (hits + misses + false alarms))."""
    best, best_csi = 0.5, -1.0
    for c in np.arange(0.05, 0.951, 0.01):
        fc = p >= c
        hits, misses, fas = (fc & (y == 1)).sum(), (~fc & (y == 1)).sum(), (fc & (y == 0)).sum()
        csi = hits / max(hits + misses + fas, 1)
        if csi > best_csi:
            best, best_csi = float(c), csi
    return best


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    table = pd.read_csv(ROOT / "config/stations.csv", keep_default_na=False)
    targets = table.loc[table["role"] == "target", "sid"].tolist()
    holdouts = table.loc[table["role"] == "holdout", "sid"].tolist()
    codes = {s: i for i, s in enumerate(targets)}

    t0 = time.time()
    obs = load_obs(sorted(set(targets + holdouts + NEIGHBORS)))
    hrrr = load_hrrr(table)
    log.info("loaded %d reports and %d HRRR rows in %.0f s", len(obs), len(hrrr), time.time() - t0)

    train = build(obs, hrrr, table, targets, codes, *TRAIN)
    val = build(obs, hrrr, table, targets + holdouts, codes, *VAL)
    cols = feature_columns(train)
    cat_idx = cols.index("station_code")
    log.info("train %d rows, val %d rows, %d features", len(train), len(val), len(cols))

    train = train[train["hrrr_t"].notna()]
    Xall = train[cols].to_numpy(np.float32)
    early = (train["issue"] < STOP_SPLIT).to_numpy()
    Xv = val[cols].to_numpy(np.float32)

    out = val[["issue", "station", "lead_h"]].copy()
    for name in MODELS:
        v = target_of(name)
        y = (train[f"obs_{v}"] - train[f"hrrr_{v}"]).to_numpy(np.float32)
        ok = np.isfinite(y)
        m = fit_one(name, Xall[ok & early], y[ok & early], Xall[ok & ~early], y[ok & ~early], Xall[ok], y[ok], cat_idx)
        out[name] = val[f"hrrr_{v}"].to_numpy() + m.predict(Xv)

    out["speed"] = out["speed"].clip(lower=0)
    out["gust"] = np.maximum(out["gust"], out["speed"])  # gust-or-sustained is never below sustained
    out["gust_q10"] = np.minimum(np.maximum(out["gust_q10"], out["speed"]), out["gust"])
    out["gust_q90"] = np.maximum(out["gust_q90"], out["gust"])

    # Gust risk: chance of gust-or-sustained >= 15/20/25 kt, one classifier each.
    # The warning cutoff per threshold maximizes CSI on Jul-Sep 2024 (the early-stop
    # slice of the train years, never the validation year). risk_gust is the highest
    # threshold warned for, or the median gust if that is higher: a single "plan for
    # gusts to" number whose threshold calls match the warnings.
    obs_g = train["obs_gust"].to_numpy()
    okg = np.isfinite(obs_g)
    risk = out["gust"].to_numpy().copy()
    cutoffs = {}
    for thr in RISK_THRESHOLDS_KT:
        y = (obs_g >= thr * S.KT).astype(np.int8)
        m, p_stop = fit_risk(thr, Xall[okg & early], y[okg & early], Xall[okg & ~early], y[okg & ~early],
                             Xall[okg], y[okg], cat_idx)
        cut = best_cutoff(p_stop, y[okg & ~early])
        cutoffs[thr] = cut
        out[f"p_gust{thr}"] = m.predict_proba(Xv)[:, 1]
        risk = np.where(out[f"p_gust{thr}"].to_numpy() >= cut, np.maximum(risk, thr * S.KT + 0.01), risk)
    out["risk_gust"] = risk
    log.info("gust-risk cutoffs (CSI-best on Jul-Sep 2024): %s", {k: round(v, 3) for k, v in cutoffs.items()})
    out = out[val["hrrr_t"].notna().to_numpy()]

    dest = ROOT / "data/baselines/point_model"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"point_{VAL[0]:%Y-%m}_{(VAL[1] - pd.Timedelta(days=1)):%Y-%m}.csv.gz"
    out.to_csv(path, index=False, float_format="%.3f")
    log.info("wrote %s (%d rows) in %.1f min", path.relative_to(ROOT), len(out), (time.time() - t0) / 60)


if __name__ == "__main__":
    main()

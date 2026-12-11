#!/usr/bin/env python3
"""
Score baseline forecasts against station observations on the validation year.

Issue times: every hour on the hour. Leads: 1..6 h. A forecast for (station,
issue T, lead L) is verified against the station's report nearest T + L within
15 min (the same rule as the training targets).

Baselines (each only uses what was published by issue time):
  persistence  the station's latest report in (T - 60 min, T]
  hrrr         HRRR run initialized at T - 1 h, forecast hour L + 1, nearest grid
               point; winds rotated from grid-relative to earth-relative
  lamp         GFS LAMP (IEM model LAV) run at T - 1 h, forecast hour L + 1;
               a blank gust means no gust expected (gust = sustained speed)
  point        gradient-boosted point model (scripts/point_model.py), if
               data/baselines/point_model/point_*.csv.gz exists
  plan         the point model's risk-weighted "plan-for" gust (its 90 % gust
               quantile). Only its gust columns differ from point; the others are
               copies of point, so read plan's gust and gust-threshold columns only.
  risk         the point model's gust-risk call (v3+): gust warned for 15/20/25 kt
               when the classifier's chance passes its cutoff. Read its
               gust-threshold columns only; its other columns copy point.
  nn, nnplan   (and nnrisk: risk_gust from scripts/tune_nn_risk.py, when present)
               the neural model (scripts/predict_nn.py; NN_FILE or the newest
               data/baselines/nn/nn_*.csv.gz): expected values, and its 90 % gust
               quantile as nnplan. Box stations only, so it has its own "+nn" tables.
  nbm          NBM hourly station guidance (scripts/extract_nbm.py), if
               data/baselines/nbm/nbm_*.csv.gz exists: the newest run published
               by T (by S3 LastModified). NBM has no OQN, so when NBM is present
               the holdout tables leave OQN out.

Each comparison table is computed on the cases where every source in it has a
forecast and there's an observation.

Usage:
  uv run --with pandas --with numpy --with pyproj scripts/score_baselines.py
Writes: data/baselines/scores_<group>.csv and prints summary tables.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windsock import grid as G  # noqa: E402
from windsock import stations as S  # noqa: E402
from windsock.hrrr import rotate_winds as rotate_hrrr_winds  # noqa: E402  (grid- to earth-relative)

# SCORE_PERIOD=validation (default; Oct 2024 - Sep 2025) or test (Oct 2025 - Sep 2026: the
# sealed year, scored once for a model chosen for publication; never tune on it).
import os  # noqa: E402
PERIODS = {"validation": ("2024-10-01", "2025-10-01"), "test": ("2025-10-01", "2026-10-01")}
PERIOD = os.environ.get("SCORE_PERIOD", "validation")
START, END = (pd.Timestamp(x, tz="UTC") for x in PERIODS[PERIOD])
LEADS = range(1, 7)
KT = S.KT
GUST_THRESHOLDS_KT = (15, 20, 25)
CALM_MS = 5 * KT  # direction scored only when observed wind >= 5 kt
VARS = ["t", "td", "u", "v", "speed", "gust"]
NAMED = {"12N": "K12N", "FWN": "KFWN", "MMU": "KMMU"}

# Big misses: the share of cases off by more than a pilot would shrug at.
MISS_T_K = 3 * 5 / 9          # 3 deg F (also used for dew point)
MISS_WIND_KT = 5              # speed and gust
MISS_DIR_DEG = 30             # direction, when observed wind >= 5 kt
# High-impact hours, defined by what was observed at the valid time:
GUSTY_KT = 20                 # gusty: observed gust-or-sustained >= 20 kt
CHANGE_WIND_KT = 10           # changing: wind vector changed >= 10 kt since issue time,
CHANGE_T_K = 3.0              #   or temperature changed >= 3 K (fronts, outflow, mixing onset)


def load_obs(sids):
    paths = [p for s in sids for p in glob.glob(str(ROOT / f"data/raw/iem/{s}_2022-10_2026-10.csv"))]
    raw = S.load_reports(paths)
    raw = raw[(raw["valid"] >= START - pd.Timedelta(hours=2)) & (raw["valid"] < END + pd.Timedelta(hours=8))]
    obs = S.to_si(S.qc(raw))
    obs["speed"] = np.where(obs["u"].notna(), np.hypot(obs["u"], obs["v"]), obs["speed"])
    return obs


def asof(obs, times, sids, direction, tolerance):
    grid = pd.MultiIndex.from_product([times, sids], names=["valid", "station"]).to_frame(index=False).sort_values("valid")
    o = obs[obs["station"].isin(sids)].sort_values("valid").rename(columns={"valid": "obs_time"})
    o["valid"] = o["obs_time"]
    m = pd.merge_asof(grid, o, on="valid", by="station", direction=direction, tolerance=tolerance)
    if direction == "backward":
        old = (m["valid"] - m["obs_time"]) >= tolerance
        m.loc[old, VARS] = np.nan
    return m.set_index(["valid", "station"])[VARS]


def build_cases(sids, table):
    issues = pd.date_range(START, END, freq="h", inclusive="left")
    obs = load_obs(sids)
    truth = asof(obs, pd.date_range(START + pd.Timedelta(hours=1), END + pd.Timedelta(hours=6), freq="h"), sids,
                 "nearest", S.TARGET_TOLERANCE)
    persist = asof(obs, issues, sids, "backward", S.INPUT_WINDOW)

    rows = []
    for lead in LEADS:
        idx = pd.MultiIndex.from_product([issues, sids], names=["issue", "station"])
        valid = idx.get_level_values("issue") + pd.Timedelta(hours=lead)
        tv = truth.reindex(pd.MultiIndex.from_arrays([valid, idx.get_level_values("station")])).to_numpy()
        pv = persist.reindex(pd.MultiIndex.from_arrays([idx.get_level_values("issue"), idx.get_level_values("station")])).to_numpy()
        df = pd.DataFrame(idx.to_frame(index=False))
        df["lead_h"] = lead
        for k, v in enumerate(VARS):
            df[f"obs_{v}"] = tv[:, k]
            df[f"persistence_{v}"] = pv[:, k]
        rows.append(df)
    cases = pd.concat(rows, ignore_index=True)

    # HRRR
    files = sorted(glob.glob(str(ROOT / "data/baselines/hrrr_points/hrrr_points_*.csv.gz")))
    if files:
        h = pd.concat(pd.read_csv(f) for f in files)
        h["init"] = pd.to_datetime(h["init"], utc=True)
        lon = h["station"].map(dict(zip(table["sid"], table["lon"])))
        h["u"], h["v"] = rotate_hrrr_winds(h["u"].to_numpy(), h["v"].to_numpy(), lon.to_numpy())
        h["speed"] = np.hypot(h["u"], h["v"])
        h["issue"] = h["init"] + pd.Timedelta(hours=1)
        h["lead_h"] = h["lead_h"] - 1
        h = h[h["lead_h"].isin(LEADS)].rename(columns={v: f"hrrr_{v}" for v in VARS})
        cases = cases.merge(h[["issue", "station", "lead_h"] + [f"hrrr_{v}" for v in VARS]],
                            on=["issue", "station", "lead_h"], how="left")

    # Gradient-boosted point model (scripts/point_model.py)
    pf = sorted(glob.glob(str(ROOT / "data/baselines/point_model/point_*.csv.gz")))
    if pf:
        p = pd.concat(pd.read_csv(f) for f in pf)
        p["issue"] = pd.to_datetime(p["issue"], utc=True)
        # plan: the risk-weighted "plan-for" gust (90 % quantile); other variables as point
        extra = ["plan"] + (["risk"] if "risk_gust" in p else [])
        for v in VARS:
            p[f"plan_{v}"] = p["gust_q90"] if v == "gust" else p[v]
            if "risk_gust" in p:
                p[f"risk_{v}"] = p["risk_gust"] if v == "gust" else p[v]
        p = p.rename(columns={v: f"point_{v}" for v in VARS})
        keep = [f"{s}_{v}" for s in ["point", *extra] for v in VARS]
        cases = cases.merge(p[["issue", "station", "lead_h"] + keep], on=["issue", "station", "lead_h"], how="left")

    # LAMP (named sites only)
    lamp = []
    for sid, icao in NAMED.items():
        for f in glob.glob(str(ROOT / f"data/baselines/lamp/{icao}_LAV_*.csv")):
            d = pd.read_csv(f)
            if d.empty:
                continue
            d["runtime"] = pd.to_datetime(d["runtime"], utc=True)
            d["ftime"] = pd.to_datetime(d["ftime"], utc=True)
            d["station"] = sid
            lamp.append(d)
    if lamp:
        L = pd.concat(lamp)
        L["issue"] = L["runtime"] + pd.Timedelta(hours=1)
        L["lead_h"] = ((L["ftime"] - L["issue"]) / pd.Timedelta(hours=1)).round().astype(int)
        L = L[L["lead_h"].isin(LEADS)].copy()
        spd = pd.to_numeric(L["wsp"], errors="coerce") * KT
        rad = np.radians(pd.to_numeric(L["wdr"], errors="coerce"))
        out = pd.DataFrame({"issue": L["issue"], "station": L["station"], "lead_h": L["lead_h"]})
        out["lamp_t"] = (pd.to_numeric(L["tmp"], errors="coerce") - 32) * 5 / 9 + 273.15
        out["lamp_td"] = (pd.to_numeric(L["dpt"], errors="coerce") - 32) * 5 / 9 + 273.15
        out["lamp_u"] = np.where(spd == 0, 0.0, -spd * np.sin(rad))
        out["lamp_v"] = np.where(spd == 0, 0.0, -spd * np.cos(rad))
        out["lamp_speed"] = spd
        gst = pd.to_numeric(L["gst"] if "gst" in L else np.nan, errors="coerce") * KT
        out["lamp_gust"] = np.where(gst.notna(), np.maximum(gst, spd), spd)
        cases = cases.merge(out.drop_duplicates(["issue", "station", "lead_h"]), on=["issue", "station", "lead_h"], how="left")

    # Neural model (scripts/predict_nn.py): NN_FILE, or the newest data/baselines/nn/nn_*.csv.gz.
    # Covers the stations in its 32x32 output box only. "nnplan" is its 90 % gust quantile.
    import os
    nn_file = os.environ.get("NN_FILE") or (sorted(glob.glob(str(ROOT / "data/baselines/nn/nn_*.csv.gz")),
                                                   key=os.path.getmtime) or [None])[-1]
    if nn_file:
        q = pd.read_csv(nn_file)
        q["issue"] = pd.to_datetime(q["issue"], utc=True)
        nn_names = ["nn", "nnplan"] + (["nnrisk"] if "risk_gust" in q else [])
        for v in VARS:
            q[f"nnplan_{v}"] = q["gust_q90"] if v == "gust" else q[v]
            if "risk_gust" in q:
                q[f"nnrisk_{v}"] = q["risk_gust"] if v == "gust" else q[v]
        q = q.rename(columns={v: f"nn_{v}" for v in VARS})
        keep = [f"{s}_{v}" for s in nn_names for v in VARS]
        cases = cases.merge(q[["issue", "station", "lead_h"] + keep], on=["issue", "station", "lead_h"], how="left")
        print(f"neural model forecasts: {Path(nn_file).name}")

    # NBM (scripts/extract_nbm.py): the newest run published by issue time
    nf = sorted(glob.glob(str(ROOT / "data/baselines/nbm/nbm_*.csv.gz")))
    if nf:
        cases = cases.merge(nbm_forecasts(nf), on=["issue", "station", "lead_h"], how="left")
    return cases


def nbm_forecasts(files):
    """
    NBM forecasts per (issue, station, lead). For issue T, use the newest run that
    S3 shows as published by T (runs normally land 40-80 min after nominal time).
    A LastModified more than 6 h after runtime is taken as a re-upload, and the run
    counts as published at runtime + 1 h.
    """
    N = pd.concat(pd.read_csv(f) for f in files)
    for c in ("runtime", "ftime", "available"):
        N[c] = pd.to_datetime(N[c], utc=True, format="ISO8601")
    lag = N["available"] - N["runtime"]
    N["available"] = N["available"].where(lag <= pd.Timedelta(hours=6), N["runtime"] + pd.Timedelta(hours=1))
    runs = N.groupby(["station", "runtime"], as_index=False)["available"].first()

    issues = pd.DataFrame({"issue": pd.date_range(START, END, freq="h", inclusive="left")})
    pick = []
    for sid, r in runs.groupby("station"):
        r = r.sort_values("available")
        m = pd.merge_asof(issues, r[["available", "runtime"]], left_on="issue", right_on="available",
                          direction="backward", tolerance=pd.Timedelta(hours=6))
        m["station"] = sid
        pick.append(m.dropna(subset=["runtime"]))
    pick = pd.concat(pick)
    age = ((pick["issue"] - pick["runtime"]) / pd.Timedelta(hours=1)).round().astype(int)
    print("NBM run age at issue (h):", age.value_counts(normalize=True).sort_index().round(3).to_dict())

    rows = []
    for lead in LEADS:
        p = pick[["issue", "station", "runtime"]].copy()
        p["lead_h"] = lead
        p["ftime"] = p["issue"] + pd.Timedelta(hours=lead)
        rows.append(p)
    p = pd.concat(rows).merge(N.drop(columns=["lead_h", "available"]), on=["station", "runtime", "ftime"], how="inner")
    spd = p["wsp"] * KT
    rad = np.radians(p["wdr"] * 10)
    out = p[["issue", "station", "lead_h"]].copy()
    out["nbm_t"] = (p["tmp"] - 32) * 5 / 9 + 273.15
    out["nbm_td"] = (p["dpt"] - 32) * 5 / 9 + 273.15
    out["nbm_u"] = np.where(spd == 0, 0.0, -spd * np.sin(rad))
    out["nbm_v"] = np.where(spd == 0, 0.0, -spd * np.cos(rad))
    out["nbm_speed"] = spd
    out["nbm_gust"] = np.fmax(p["gst"] * KT, spd)  # gust-or-sustained, as in the targets
    return out.drop_duplicates(["issue", "station", "lead_h"])


def ang_diff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def _common(c: pd.DataFrame, sources, vars_) -> pd.DataFrame:
    """Rows where the observation and every source have all of vars_."""
    cols = [f"obs_{v}" for v in vars_] + [f"{s}_{v}" for s in sources for v in vars_]
    return c.dropna(subset=cols)


def metrics(c: pd.DataFrame, sources) -> dict[str, dict]:
    """
    Per-source metrics. Each metric uses the cases where the obs and *every*
    source have the variables it needs, so sources are compared on identical cases
    metric by metric (e.g. light 'VRB' winds have speed but no u/v).
    """
    out = {s: {} for s in sources}
    for v in ("t", "td"):
        cc = _common(c, sources, [v])
        for s in sources:
            e = cc[f"{s}_{v}"] - cc[f"obs_{v}"]
            out[s][f"{v}_n"], out[s][f"{v}_mae"], out[s][f"{v}_bias"] = len(cc), e.abs().mean(), e.mean()
            out[s][f"{v}_miss3f"] = (e.abs() > MISS_T_K).mean()
    cc = _common(c, sources, ["speed"])
    for s in sources:
        e = cc[f"{s}_speed"] - cc["obs_speed"]
        out[s]["speed_n"], out[s]["speed_mae_kt"], out[s]["speed_bias_kt"] = len(cc), e.abs().mean() / KT, e.mean() / KT
        out[s]["speed_miss5"] = (e.abs() > MISS_WIND_KT * KT).mean()
    cc = _common(c, sources, ["u", "v"])
    windy = cc["obs_speed"] >= CALM_MS
    d_o = np.degrees(np.arctan2(-cc["obs_u"], -cc["obs_v"])) % 360
    for s in sources:
        out[s]["vector_n"] = len(cc)
        out[s]["vector_rmse_kt"] = np.sqrt(((cc[f"{s}_u"] - cc["obs_u"]) ** 2 + (cc[f"{s}_v"] - cc["obs_v"]) ** 2).mean()) / KT
        d_f = np.degrees(np.arctan2(-cc[f"{s}_u"], -cc[f"{s}_v"])) % 360
        out[s]["dir_mae_deg"] = ang_diff(d_f[windy], d_o[windy]).mean()
        out[s]["dir_miss30"] = (ang_diff(d_f[windy], d_o[windy]) > MISS_DIR_DEG).mean()
    cc = _common(c, sources, ["gust"])
    for s in sources:
        e = cc[f"{s}_gust"] - cc["obs_gust"]
        out[s]["gust_n"], out[s]["gust_mae_kt"], out[s]["gust_bias_kt"] = len(cc), e.abs().mean() / KT, e.mean() / KT
        out[s]["gust_miss5"] = (e.abs() > MISS_WIND_KT * KT).mean()
        for thr in GUST_THRESHOLDS_KT:
            ob, fc = cc["obs_gust"] >= thr * KT, cc[f"{s}_gust"] >= thr * KT
            hits, misses, fas = (ob & fc).sum(), (ob & ~fc).sum(), (~ob & fc).sum()
            out[s][f"g{thr}_events"] = int(ob.sum())
            out[s][f"g{thr}_pod"] = hits / max(hits + misses, 1)
            out[s][f"g{thr}_far"] = fas / max(hits + fas, 1)
            out[s][f"g{thr}_csi"] = hits / max(hits + misses + fas, 1)
    return out


def score(cases, sources, label):
    rows = []
    for lead, c in cases.groupby("lead_h"):
        for s, m in metrics(c, sources).items():
            rows.append({"group": label, "lead_h": lead, "source": s, **m})
    res = pd.DataFrame(rows)
    return res, int(res["t_n"].iloc[0]) if len(res) else 0, int((cases["lead_h"] == 1).sum())


def main():
    table = pd.read_csv(ROOT / "config/stations.csv", keep_default_na=False)
    targets = table.loc[table["role"] == "target", "sid"].tolist()
    holdouts = table.loc[table["role"] == "holdout", "sid"].tolist()
    cases = build_cases(targets + holdouts, table)
    out_dir = ROOT / "data/baselines"
    have_hrrr = "hrrr_t" in cases
    have_lamp = "lamp_t" in cases

    results = []
    srcs = (["persistence"] + (["hrrr"] if have_hrrr else []) + (["point", "plan"] if "point_t" in cases else [])
            + (["risk"] if "risk_gust" in cases else [])
            + (["nbm"] if "nbm_t" in cases else []))
    for label, sids in (("targets", targets), ("holdouts", holdouts)):
        r, n, total = score(cases[cases["station"].isin(sids)], srcs, label)
        print(f"{label}: {n:,} of {total:,} lead-1 cases scored for temperature")
        results.append(r)
    for sid in NAMED:
        r, n, total = score(cases[cases["station"] == sid], srcs, sid)
        print(f"{sid}: {n:,} of {total:,} lead-1 cases scored for temperature")
        results.append(r)
    if have_lamp:
        # IEM archives only the 00/06/12/18Z LAMP runs, so these tables cover issue
        # times 01/07/13/19Z only: a fair three-way comparison, but not every hour of the day.
        for sid in NAMED:
            r, n, total = score(cases[cases["station"] == sid], srcs + ["lamp"], f"{sid} (LAMP hours)")
            print(f"{sid} (LAMP hours): {n:,} of {total:,} lead-1 cases scored for temperature")
            results.append(r)
    # High-impact hours. Selected on the observation, so a source that forecasts high
    # looks better here than it is overall: read these with the full-sample tables.
    gusty = cases["obs_gust"] >= GUSTY_KT * KT
    dwind = np.hypot(cases["obs_u"] - cases["persistence_u"], cases["obs_v"] - cases["persistence_v"])
    changing = (dwind >= CHANGE_WIND_KT * KT) | ((cases["obs_t"] - cases["persistence_t"]).abs() >= CHANGE_T_K)
    named = list(NAMED)
    for kind, mask in (("gusty", gusty), ("changing", changing)):
        for label, sel in ((f"targets, {kind}", cases["station"].isin(targets)),
                           *((f"{sid}, {kind}", cases["station"] == sid) for sid in named)):
            r, n, total = score(cases[sel & mask], srcs, label)
            print(f"{label}: {n:,} lead-1 cases scored for temperature")
            results.append(r)
        if have_lamp:
            label = f"12N+FWN+MMU (LAMP hours), {kind}"
            r, n, total = score(cases[cases["station"].isin(named) & mask], srcs + ["lamp"], label)
            print(f"{label}: {n:,} lead-1 cases scored for temperature")
            results.append(r)

    if "nn_t" in cases:
        # Neural model: only stations in its output box, so it gets its own tables
        # (on identical cases with every other source in them).
        box = sorted(cases.loc[cases["nn_t"].notna(), "station"].unique())
        nn_srcs = srcs + ["nn", "nnplan"] + (["nnrisk"] if "nnrisk_gust" in cases else [])
        for label, sel in (("box targets +nn", cases["station"].isin([s for s in box if s in targets])),
                           ("box holdouts +nn", cases["station"].isin([s for s in box if s in holdouts])),
                           *((f"{sid} +nn", cases["station"] == sid) for sid in NAMED)):
            r, n, total = score(cases[sel], nn_srcs, label)
            print(f"{label}: {n:,} lead-1 cases scored for temperature")
            results.append(r)
        for kind, mask in (("gusty", gusty), ("changing", changing)):
            r, n, total = score(cases[cases["station"].isin([s for s in box if s in targets]) & mask], nn_srcs,
                                f"box targets +nn, {kind}")
            results.append(r)
        if have_lamp:
            r, n, total = score(cases[cases["station"].isin(named)], nn_srcs + ["lamp"], "12N+FWN+MMU (LAMP hours) +nn")
            print(f"12N+FWN+MMU (LAMP hours) +nn: {n:,} lead-1 cases scored for temperature")
            results.append(r)

    res = pd.concat(results, ignore_index=True)
    res.to_csv(out_dir / ("scores.csv" if PERIOD == "validation" else f"scores_{PERIOD}.csv"), index=False, float_format="%.4f")

    pd.set_option("display.width", 250, "display.max_columns", 40)
    cols = ["t_mae", "td_mae", "speed_mae_kt", "speed_bias_kt", "vector_rmse_kt", "dir_mae_deg", "gust_mae_kt",
            "gust_bias_kt", "g15_events", "g15_csi", "g20_events", "g20_csi", "g25_events", "g25_csi"]
    miss = ["t_n", "t_miss3f", "td_miss3f", "speed_miss5", "dir_miss30", "gust_n", "gust_miss5"]
    for group, g in res.groupby("group", sort=False):
        print(f"\n=== {group} ===")
        print(g.set_index(["lead_h", "source"])[cols].round(2).to_string())
        print(f"\n--- {group}: big misses (share of cases off by > 3 F, > 5 kt, > 30 deg) ---")
        print(g.set_index(["lead_h", "source"])[miss].round(3).to_string())


if __name__ == "__main__":
    main()

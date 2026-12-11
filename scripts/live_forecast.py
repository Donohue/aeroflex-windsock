#!/usr/bin/env python3
"""
One live forecast: build the inputs for issue time T from the real-time feeds
(windsock/live.py), run the model on CPU (or a GPU if there is one), and write

  <out>/forecast_<T>.csv    every box station x lead: t, td, u, v, speed, gust,
                            gust_q90, p_gust15/20/25, risk_gust (SI units, as predict_nn.py)
  <out>/forecast.json       12N for the website (web/README.md format; knots, degrees)
  <out>/run_<T>.json        timing per stage, missing inputs, model, host

Parity check (--compare <month store>): also builds every sample from the archived
month store for the same T and reports how far the live inputs and forecasts are
from the training-format ones. Use it on an archived T, e.g.
  --issue 2025-09-15T18:00 --compare s3://cavu-wx-rgz2b4/zarr/2025-09.zarr

Usage (needs eccodes, netCDF4 etc., like build_month.py, plus torch and metnet3-pytorch):
  python scripts/live_forecast.py --model-dir models/seed3 --issue now --out live/out
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from windsock import live as L, samples as SM  # noqa: E402
from predict_nn import INPUT_KEYS, KT, decode  # noqa: E402
from windsock import model as CM  # noqa: E402
from tune_nn_risk import risk_gust  # noqa: E402

log = logging.getLogger("live")
SITE = "12N"
LEAD_STEPS = {"all": 1, "30min": 3, "hourly": 6}   # --leads -> model lead step (10 min each)


def default_issue(now: pd.Timestamp, delay: pd.Timedelta) -> pd.Timestamp:
    """The latest whole hour T with T + delay <= now."""
    return (now - delay).floor("h")


def batched(store_samples, leads):
    """Stack samples for the given leads into one model batch."""
    bs = [store_samples(lead) for lead in leads]
    batch = {k: torch.from_numpy(np.stack([b[k] for b in bs])) for k in INPUT_KEYS}
    anc = np.stack([b["anchor"] for b in bs]) if "anchor" in bs[0] else None
    return batch, anc


def run_model(model, ms, k, leads, centers, px, py, anchor, batch):
    out = {}
    for i in range(0, len(leads), batch):
        b, anc = batched(lambda lead: ms.sample(k, lead), leads[i:i + batch])
        with torch.no_grad():
            pred = model(**b)
        for f, v in decode(pred, centers, px, py, anchor, anc).items():
            out.setdefault(f, []).append(v)
    return {f: np.concatenate(v) for f, v in out.items()}       # (len(leads), S)


def to_frame(T, leads, stations, fc, cutoffs):
    rows = []
    for i, lead in enumerate(leads):
        for j, (_, sid, _, _) in enumerate(stations):
            rows.append((T, T + lead * pd.Timedelta(minutes=10), sid, lead * 10, *(fc[f][i, j] for f in fc)))
    df = pd.DataFrame(rows, columns=["issue", "valid", "station", "lead_min", *fc])
    df["speed"] = np.hypot(df["u"], df["v"])
    df["gust"] = np.maximum(df["gust"], df["speed"])
    df["gust_q90"] = np.maximum(df["gust_q90"], df["gust"])
    if cutoffs:
        df["risk_gust"] = risk_gust(df, cutoffs)
    return df


def web_json(df, T, obs_now, model_name):
    """12N steps for web/forecast.json: "now" from the latest report, then each lead."""
    def step(valid, u, v, spd_ms, gust_ms):
        spd = float(spd_ms) / KT
        gust = float(gust_ms) / KT if np.isfinite(gust_ms) else np.nan
        d = (np.degrees(np.arctan2(-u, -v)) + 360) % 360 if spd >= 0.5 else 0.0
        return {"valid": valid.strftime("%Y-%m-%dT%H:%M:%SZ"), "dir": int(round(d)) % 360, "spd": int(round(spd)),
                # a gust is shown only when it stands clear of the sustained wind
                "gust": int(round(gust)) if np.isfinite(gust) and gust - spd >= 4 else None}

    steps = []
    if obs_now is not None:
        steps.append(step(T, obs_now["u"], obs_now["v"], obs_now["speed"], obs_now["gust_obs"]))
    d = df[df["station"] == SITE].sort_values("lead_min")
    for r in d.itertuples():
        steps.append(step(r.valid, r.u, r.v, r.speed, r.gust))
    # issued: the data time T (latest observations used); generated: when this forecast was actually made
    return {"station": SITE, "issued": T.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "generated": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": model_name, "sample": False, "steps": steps}


def latest_obs(raw, T):
    """12N's latest report in (T - 1 h, T], in SI, or None."""
    from windsock import stations as S

    o = S.to_si(S.qc(raw))
    o = o[(o["station"] == SITE) & (o["valid"] > T - pd.Timedelta(hours=1)) & (o["valid"] <= T)]
    if o.empty or not np.isfinite(o.iloc[-1]["speed"]):
        return None
    r = o.iloc[-1]
    gust = r["gust"] if r["gust"] > r["speed"] + 0.01 else np.nan
    return {"u": r["u"] if np.isfinite(r["u"]) else 0.0, "v": r["v"] if np.isfinite(r["v"]) else 0.0,
            "speed": r["speed"], "gust_obs": gust}


def parity(live_ms, arch_path, T, leads, stations_csv, stats, hrrrf, anchor, model, centers, px, py, fc_live, batch):
    """Compare live samples and forecasts with the archived month store's at T."""
    arch = SM.MonthSamples(arch_path, stations_csv, stats=stats, roles=("target", "holdout"), hrrrf=hrrrf, anchor=anchor)
    ka = int(arch.times.get_indexer([T])[0])
    assert ka >= 0, f"{T} is not in {arch_path}"
    assert [s for _, s, _, _ in arch.target_stations] == [s for _, s, _, _ in live_ms.target_stations]
    rep = {"archive": arch_path, "inputs": {}}
    a, b = arch.sample(ka, leads[-1]), live_ms.sample(L.ISSUE_STEP, leads[-1])
    groups = channel_groups(a["input_2496"].shape[0], hrrrf, anchor)
    for key in INPUT_KEYS + (("anchor",) if anchor else ()):
        x, y = np.asarray(a[key], dtype=np.float64), np.asarray(b[key], dtype=np.float64)
        d = np.abs(x - y)
        rep["inputs"][key] = {"max_abs": float(np.nanmax(d)) if d.size else 0.0,
                              "frac_diff": float(np.mean(d > 1e-3))}
        if key == "input_2496":
            rep["input_2496_groups"] = {g: {"max_abs": float(d[sl].max()), "frac_diff": float(np.mean(d[sl] > 1e-3))}
                                        for g, sl in groups.items()}
    fc_arch = run_model(model, arch, ka, leads, centers, px, py, anchor, batch)
    rep["forecast_max_abs_diff"] = {f: float(np.nanmax(np.abs(fc_arch[f] - fc_live[f]))) for f in fc_live}
    return rep


def channel_groups(n, hrrrf, anchor):
    """input_2496 channel slices by source (windsock/samples.py's concatenation order)."""
    nG, nM, nS = 6 * 8, 3 * 3, 2 * 7
    edges = [("goes", nG), ("mrms", nM), ("stations", nS), ("nan_masks", 2), ("static", 4), ("in_domain", 1), ("consts", 5)]
    if hrrrf:
        edges.append(("hrrrf", 26))
    if anchor:
        edges.append(("anchor", 4))
    out, i = {}, 0
    for name, w in edges:
        out[name] = slice(i, i + w)
        i += w
    assert i == n, f"channel layout {i} != {n}"
    return out


def peak_rss_mb() -> float:
    """Peak resident memory of this process and its (finished) worker processes, MB."""
    import resource

    kb = 1 if sys.platform == "darwin" else 1024      # ru_maxrss: bytes on macOS, KB on Linux
    r = [resource.getrusage(w).ru_maxrss for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return round(max(r) * kb / 2**20, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="best.pt, stats.json and optionally risk_cutoffs.json")
    ap.add_argument("--issue", default="now", help="ISO time (UTC) or 'now' (latest hour at least --delay ago)")
    ap.add_argument("--delay", default="15min", help="with --issue now: how long after T to start")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None, help="where to build the stores (default <out>/stores)")
    ap.add_argument("--hrrr-static", default=str(ROOT / "data/raw/hrrr/hrrr_20230115T00_static.grib2"))
    ap.add_argument("--leads", default="30min", choices=sorted(LEAD_STEPS),
                    help="forecast steps out to 6 h: 'all' (every 10 min), '30min' or 'hourly'")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--retries", type=int, default=6, help="waits for a late HRRR run")
    ap.add_argument("--retry-wait", type=int, default=300)
    ap.add_argument("--compare", default=None, help="archived month store for a parity check")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.threads:
        torch.set_num_threads(a.threads)
    stations_csv = str(ROOT / "config/stations.csv")
    timing, t_all = {}, time.time()

    T = default_issue(pd.Timestamp.now(tz="UTC"), pd.Timedelta(a.delay)) if a.issue == "now" else \
        pd.Timestamp(a.issue, tz="UTC")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not Path(a.hrrr_static).exists():                     # first run outside the training setup
        from windsock import hrrr as H
        log.info("fetching HRRR static fields to %s", H.fetch_static(a.hrrr_static))
    work = Path(a.work or out / "stores")
    log.info("issue time %s", T)

    # ---- observations
    t = time.time()
    raw = L.fetch_obs(T - pd.Timedelta(hours=2), T + pd.Timedelta(minutes=1), L.input_sids(stations_csv))
    timing["iem"] = time.time() - t
    log.info("IEM: %d reports from %d stations in %.0f s", len(raw), raw["station"].nunique(), timing["iem"])

    # ---- stores (retry while the HRRR run is still coming out)
    for attempt in range(a.retries + 1):
        try:
            rep = L.build_store(T, str(work), raw, a.hrrr_static, stations_csv, a.workers)
            break
        except RuntimeError as e:
            if "not available yet" not in str(e) or attempt == a.retries:
                raise
            log.info("%s; waiting %d s", e, a.retry_wait)
            time.sleep(a.retry_wait)
    timing.update({f"build_{k}": v for k, v in rep["timing"].items()})
    log.info("stores built: %s; missing: %s", {k: round(v, 1) for k, v in rep["timing"].items()}, rep["missing"])

    # ---- model
    t = time.time()
    md = Path(a.model_dir)
    loaded = CM.load(md)                       # best.pt, or the published model.safetensors + config.json
    model, stats, cutoffs = loaded["model"], loaded["stats"], loaded["cutoffs"]
    hrrrf, anchor = loaded["hrrrf"], loaded["anchor"]
    ms = SM.MonthSamples(rep["store"], stations_csv, stats=stats, roles=("target", "holdout"), hrrrf=hrrrf, anchor=anchor)
    probe = ms.sample(L.ISSUE_STEP, 6)
    assert probe["input_2496"].shape[0] == CM.input_2496_channels(hrrrf, anchor), "input layout changed"
    timing["model_load"] = time.time() - t

    stations = ms.target_stations
    px = torch.tensor([p for *_, p, _ in stations])
    py = torch.tensor([q for *_, q in stations])
    centers = {v: torch.tensor(SM.bin_centers(v), dtype=torch.float32) for v in SM.surface_vars(anchor) if v not in SM.EVENTS}
    leads = list(range(LEAD_STEPS[a.leads], SM.LEADS + 1, LEAD_STEPS[a.leads]))

    t = time.time()
    fc = run_model(model, ms, L.ISSUE_STEP, leads, centers, px, py, anchor, a.batch)
    timing["inference"] = time.time() - t
    timing["inference_per_lead"] = timing["inference"] / len(leads)
    log.info("inference: %d leads in %.1f s (%.2f s per lead, %d threads)", len(leads), timing["inference"],
             timing["inference_per_lead"], torch.get_num_threads())

    df = to_frame(T, leads, stations, fc, cutoffs)
    s = L.stamp(T)
    df.to_csv(out / f"forecast_{s}.csv", index=False, float_format="%.3f")
    model_name = loaded["name"]
    (out / "forecast.json").write_text(json.dumps(web_json(df, T, latest_obs(raw, T), model_name), indent=1))

    run = {"issue": T.isoformat(), "model": model_name, "checkpoint_step": loaded["step"], "leads": len(leads),
           "stations": len(stations), "stations_reporting": rep["stations_reporting"], "missing": rep["missing"],
           "timing_s": {k: round(v, 2) for k, v in timing.items()}, "host": socket.gethostname(),
           "machine": platform.machine(), "cpus": os.cpu_count(), "torch_threads": torch.get_num_threads()}
    if a.compare:
        t = time.time()
        run["parity"] = parity(ms, a.compare, T, leads, stations_csv, stats, hrrrf, anchor, model, centers, px, py, fc, a.batch)
        run["timing_s"]["parity"] = round(time.time() - t, 1)
    run["timing_s"]["total"] = round(time.time() - t_all, 1)
    run["peak_rss_mb"] = peak_rss_mb()
    (out / f"run_{s}.json").write_text(json.dumps(run, indent=1, default=str))
    log.info("done in %.0f s: %s", run["timing_s"]["total"], json.dumps(run, default=str)[:2000])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Run a trained model (scripts/train.py checkpoint) over month stores and write
station forecasts in the point model's format, for scripts/score_baselines.py.

Issue times: every hour on the hour. Leads 1..6 h (model leads 6, 12, ..., 36 in
10-min steps). Stations: target and holdout stations inside the model's 32x32
output box (holdouts were never trained on as targets).

From each station's predicted bins:
  t, td, u, v, gust   expected value over bin centers (SI units)
  speed               |(u, v)| of the expected wind
  gust_q90            90 % quantile of the gust distribution ("plan-for" gust)
  p_gust15/20/25      chance that gust-or-sustained >= 15/20/25 kt (from the gust
                      distribution, or the yes/no gust heads for --anchor models)
  obs_t, obs_gust     the store's station target at the valid time (for
                      scripts/tune_nn_risk.py; scoring uses the IEM reports)
Anchored models (train.py --anchor): t and td are the anchor plus the expected change.

Usage:
  uv run --with torch --with metnet3-pytorch --with zarr --with numcodecs \\
    --with pandas --with numpy --with pyproj \\
    scripts/predict_nn.py runs/seed1/best.pt runs/seed1/stats.json data/zarr \\
      --months 2024-10:2025-09 --out data/baselines/nn/nn_seed1_2024-10_2025-09.csv.gz
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from windsock import samples as SM  # noqa: E402
from smoke_train import build_model, to_device  # noqa: E402

log = logging.getLogger("predict")
KT = 0.514444
INPUT_KEYS = ("lead_times", "hrrr_input_2496", "hrrr_stale_state", "input_2496", "input_4996")


class Cases(torch.utils.data.Dataset):
    def __init__(self, paths, stations_csv, stats, cases, hrrrf=False, anchor=False):
        self.paths, self.stations_csv, self.stats, self.cases = paths, stations_csv, stats, cases
        self.hrrrf, self.anchor = hrrrf, anchor
        self.open = {}

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, i):
        s, step, lead = (int(x) for x in self.cases[i])
        if s not in self.open:
            self.open[s] = SM.MonthSamples(self.paths[s], self.stations_csv, stats=self.stats, roles=("target", "holdout"),
                                           hrrrf=self.hrrrf, anchor=self.anchor)
        ms = self.open[s]
        b = ms.sample(step, lead)
        tg = ms.r["targets"][step + lead]
        ks = [k for k, *_ in ms.target_stations]
        extra = {"idx": np.int64(i), "obs_t": tg[ks, 0], "obs_gust": tg[ks, SM.TARGET_VARS.index("gust")]}
        if self.anchor:
            extra["anchor"] = b["anchor"]
        return {k: b[k] for k in INPUT_KEYS} | extra


def decode(pred, centers, px, py, anchor, anc=None) -> dict:
    """Station forecasts from one batch of model output: {field: (B, S) array} for t, td,
    u, v, gust, gust_q90, p_gust15/20/25 (SI units). centers: {var: bin centers tensor};
    px, py: the stations' cells in the output box; anc: (B, S, 2) anchors for anchored models."""
    out = {}
    for v in centers:
        logit = pred.surface[v].float()[:, :, py, px]          # (B, nbins, S)
        p = logit.softmax(1)
        ev = (p * centers[v][None, :, None]).sum(1).cpu().numpy()
        if v in SM.ANCHOR_VARS:                                 # dt, dtd: anchor + expected change
            out[("t", "td")[SM.ANCHOR_VARS[v]]] = anc[:, :, SM.ANCHOR_VARS[v]] + ev
        else:
            out[v] = ev
        if v == "gust":
            cdf = p.cumsum(1)
            q = (cdf < 0.9).sum(1).clamp(max=len(centers[v]) - 1)  # first bin reaching 90 %
            out["gust_q90"] = centers[v][q].cpu().numpy()
            if not anchor:
                for thr in (15, 20, 25):
                    out[f"p_gust{thr}"] = (p * (centers[v] >= thr * KT)[None, :, None]).sum(1).cpu().numpy()
    if anchor:
        for v, thr in SM.EVENTS.items():
            out[f"p_gust{thr}"] = pred.surface[v].float()[:, :, py, px].softmax(1)[:, 1].cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("stats")
    ap.add_argument("zarr_dir")
    ap.add_argument("--months", default="2024-10:2025-09")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--max-cases", type=int, default=None, help="testing: only the first N cases")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    stations_csv = str(ROOT / "config/stations.csv")
    stats = json.loads(Path(a.stats).read_text())

    first, last = a.months.split(":")
    paths = [str(Path(a.zarr_dir) / f"{m}.zarr") for m in pd.period_range(first, last, freq="M")
             if (Path(a.zarr_dir) / f"{m}.zarr").exists()]
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    hrrrf = bool(ck.get("config", {}).get("hrrrf", False))
    anchor = bool(ck.get("config", {}).get("anchor", False))
    stores = [SM.MonthSamples(p, stations_csv, stats=stats, roles=("target", "holdout"), hrrrf=hrrrf, anchor=anchor)
              for p in paths]
    cases = []
    for s, ms in enumerate(stores):
        for k in ms.issue_steps(every=6):                       # hourly issue times
            for lh in range(1, 7):
                cases.append((s, int(k), lh * 6))
    cases = np.array(cases, dtype=np.int64)
    if a.max_cases:
        cases = cases[: a.max_cases]
    stations = stores[0].target_stations                        # (k, sid, px, py), same box in every store
    log.info("%d stores, %d issue times x 6 leads = %d cases, %d stations in the box", len(paths),
             len(cases) // 6, len(cases), len(stations))

    probe = stores[0].sample(int(cases[0][1]), 6)
    model = build_model(ck["size"], probe["hrrr_input_2496"].shape[0], probe["input_2496"].shape[0],
                        probe["input_4996"].shape[0], stats["hrrr"], SM.surface_bins(anchor))
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    log.info("loaded %s (step %s, val loss %s) on %s", a.checkpoint, ck.get("step"), ck.get("val_loss"), dev)

    px = torch.tensor([p for *_, p, _ in stations], device=dev)
    py = torch.tensor([q for *_, q in stations], device=dev)
    centers = {v: torch.tensor(SM.bin_centers(v), device=dev, dtype=torch.float32)
               for v in SM.surface_vars(anchor) if v not in SM.EVENTS}
    dl = torch.utils.data.DataLoader(Cases(paths, stations_csv, stats, cases, hrrrf, anchor), batch_size=a.batch,
                                     num_workers=a.workers, pin_memory=dev.type == "cuda")
    out = {k: np.full((len(cases), len(stations)), np.nan, dtype=np.float32)
           for k in ("t", "td", "u", "v", "gust", "gust_q90", "p_gust15", "p_gust20", "p_gust25", "obs_t", "obs_gust")}
    t0 = time.time()
    with torch.no_grad():
        for nb, b in enumerate(dl):
            idx = b.pop("idx").numpy()
            out["obs_t"][idx] = b.pop("obs_t").numpy()
            out["obs_gust"][idx] = b.pop("obs_gust").numpy()
            anc = b.pop("anchor").numpy() if anchor else None
            b = to_device(b, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.bf16):
                pred = model(**b)
            for f, val in decode(pred, centers, px, py, anchor, anc).items():
                out[f][idx] = val
            if nb % 200 == 0:
                done = (nb + 1) * a.batch
                log.info("%d / %d cases (%.0f s)", min(done, len(cases)), len(cases), time.time() - t0)

    rows = []
    for c, (s, k, lead) in enumerate(cases):
        issue = stores[s].times[k]
        for j, (_, sid, _, _) in enumerate(stations):
            rows.append((issue, sid, lead // 6, *(out[f][c, j] for f in out)))
    df = pd.DataFrame(rows, columns=["issue", "station", "lead_h", *out])
    df["speed"] = np.hypot(df["u"], df["v"])
    df["gust"] = np.maximum(df["gust"], df["speed"])
    df["gust_q90"] = np.maximum(df["gust_q90"], df["gust"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False, float_format="%.3f")
    log.info("wrote %s: %d rows in %.1f min", a.out, len(df), (time.time() - t0) / 60)


if __name__ == "__main__":
    main()

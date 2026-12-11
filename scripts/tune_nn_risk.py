#!/usr/bin/env python3
"""
Gust-risk warnings for the neural model, the way scripts/point_model.py makes them:
for each threshold (15/20/25 kt), the cutoff on p_gust{thr} that maximizes CSI on a
tuning slice of predictions (Jul-Sep 2024, the train years' held-out slice: never
the validation year), against the station targets in the predictions file
(obs_gust). Then risk_gust = the highest threshold warned for (+0.01 m/s, so a
rounded CSV still counts it), or the median gust if that is higher.

Writes the cutoffs as JSON and adds a risk_gust column to each --apply file
(scripts/score_baselines.py scores it as "nnrisk").

Usage:
  uv run --with pandas --with numpy scripts/tune_nn_risk.py \\
    data/baselines/nn/tune_seed2_2024-07_2024-09.csv.gz --out data/baselines/nn/risk_seed2.json \\
    --apply data/baselines/nn/nn_seed2_2024-10_2025-09.csv.gz
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

KT = 0.514444
THRESHOLDS = (15, 20, 25)


def best_cutoff(p, y):
    """Probability cutoff that maximizes CSI (hits / (hits + misses + false alarms))."""
    best, best_csi = 0.5, -1.0
    for c in np.arange(0.02, 0.951, 0.01):
        fc = p >= c
        hits, misses, fas = (fc & y).sum(), (~fc & y).sum(), (fc & ~y).sum()
        csi = hits / max(hits + misses + fas, 1)
        if csi > best_csi:
            best, best_csi = float(c), csi
    return best, best_csi


def risk_gust(df, cutoffs):
    risk = df["gust"].to_numpy().copy()
    for thr in THRESHOLDS:
        warn = df[f"p_gust{thr}"].to_numpy() >= cutoffs[str(thr)]
        risk = np.where(warn, np.maximum(risk, thr * KT + 0.01), risk)
    return risk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tune")
    ap.add_argument("--out", required=True)
    ap.add_argument("--apply", nargs="*", default=[])
    ap.add_argument("--stations", default="config/stations.csv")
    a = ap.parse_args()
    roles = pd.read_csv(a.stations, keep_default_na=False).set_index("sid")["role"]
    d = pd.read_csv(a.tune)
    d = d[d["station"].map(roles).eq("target") & d["obs_gust"].notna()]
    cutoffs, info = {}, {}
    for thr in THRESHOLDS:
        y = (d["obs_gust"] >= thr * KT).to_numpy()
        c, csi = best_cutoff(d[f"p_gust{thr}"].to_numpy(), y) if y.any() else (1.01, 0.0)  # no events: never warn
        cutoffs[str(thr)] = round(c, 2)
        info[thr] = dict(cutoff=c, csi=round(float(csi), 3), events=int(y.sum()))
    print(f"tuned on {len(d):,} station cases: {info}")
    with open(a.out, "w") as f:
        json.dump(cutoffs, f)
    for path in a.apply:
        q = pd.read_csv(path)
        q["risk_gust"] = risk_gust(q, cutoffs)
        q.to_csv(path, index=False, float_format="%.3f")
        print(f"added risk_gust to {path}")


if __name__ == "__main__":
    main()

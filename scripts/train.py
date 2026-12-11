#!/usr/bin/env python3
"""
Step 7: train the seed model (scaled-down metnet3-pytorch) on the month stores.

Split (CLAUDE.md): the train years are Oct 2022 - Sep 2024. This run trains on
issue times before --val-start (default 2024-07-01) and validates on Jul - Sep 2024,
the same early-stopping slice the point model uses. The validation year (Oct 2024 -
Sep 2025) is not touched here; it's for the head-to-head scoring later.

Validation uses a fixed set of (issue time, lead) pairs (--val-samples, seeded),
so scores are comparable across evaluations. The best checkpoint by validation
loss is kept as best.pt; last.pt is written at the end. Each eval also reports
station temperature and gust MAE (bin expected value vs the observed bin center).

Options for the second run: --hrrrf adds the HRRR forecast for each sample's valid
time (needs zarr_dir/hrrrf/YYYY-MM.zarr), and --station-dropout R hides each input
station cell with a probability drawn per training sample from U(0, R).

seed3 options: --anchor predicts temperature and dewpoint as the change from an
anchor (latest visible observation, else HRRR; see windsock/samples.py) and adds yes/no
gust targets g15/g20/g25, whose "yes" class is weighted by --event-weight in the
loss. --box-drop P hides every station in the output box in a share P of training
samples. The loss is computed here (compute_loss: the library's loss plus class
weights), and validation reports station T, Td and gust MAE.

Learning rate: linear warmup, then cosine decay to 10% at --steps. --max-hours
stops early (the schedule still assumes --steps).

Usage:
  uv run --with torch --with metnet3-pytorch --with zarr --with numcodecs \\
    --with pandas --with numpy --with pyproj \\
    scripts/train.py data/zarr --size base --steps 15000 --batch 8 --bf16 --out runs/seed1
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from windsock import samples as SM  # noqa: E402
from smoke_train import SIZES, build_model, to_device  # noqa: E402

MODEL_KEYS = ("lead_times", "hrrr_input_2496", "hrrr_stale_state", "input_2496", "input_4996")


def compute_loss(model, b, event_weight=1.0):
    """metnet3's loss (cross-entropy per surface variable and precipitation, plus the
    scaled HRRR MSE), with the "yes" class of the gust-event targets weighted."""
    import torch.nn.functional as F

    pred = model(**{k: b[k] for k in MODEL_KEYS})
    surf = {}
    for v, tgt in b["surface_targets"].items():
        logit = pred.surface[v].float().flatten(2)
        w = None
        if v in SM.EVENTS and event_weight != 1.0:
            w = torch.tensor([1.0, event_weight], device=logit.device)
        surf[v] = F.cross_entropy(logit, tgt.flatten(1), weight=w, ignore_index=SM.IGNORE)
    precip = {v: F.cross_entropy(pred.precipitation[v].float().flatten(2), tgt.flatten(1), ignore_index=SM.IGNORE)
              for v, tgt in b["precipitation_targets"].items()}
    mean, var = model.hrrr_norm_statistics
    normed = (b["hrrr_target"] - mean[:, None, None]) * var.clamp(min=1e-5).rsqrt()[:, None, None]
    hrrr = F.mse_loss(model.mse_loss_scaler(pred.hrrr.float()), normed)
    surf = {v: torch.nan_to_num(x) for v, x in surf.items()}   # a batch with no valid targets for a variable
    total = sum(surf.values()) + sum(precip.values()) + hrrr * model.hrrr_loss_weight
    return total, dict(surface=surf, precipitation=precip, hrrr=hrrr), pred


@torch.no_grad()
def evaluate(model, loader, dev, anchor=False, event_weight=1.0):
    """Mean validation loss (unweighted events) and station MAE of the bin-expected
    value for t, td and gust (vs the observed bin center; for anchored targets the
    change bins, which gives the same error)."""
    model.eval()
    losses, err = [], {"t": [], "td": [], "gust": []}
    names = {"t": "dt", "td": "dtd", "gust": "gust"} if anchor else {"t": "t", "td": "td", "gust": "gust"}
    for b in loader:
        b.pop("anchor", None)
        b = to_device(b, dev)
        loss, _, pred = compute_loss(model, b)
        losses.append(loss.item())
        for k, v in names.items():
            logits = pred.surface[v].float()
            centers = torch.tensor(SM.bin_centers(v), device=dev, dtype=logits.dtype)
            ev = (logits.softmax(1) * centers[None, :, None, None]).sum(1)
            tgt = b["surface_targets"][v]
            ok = tgt != SM.IGNORE
            if ok.any():
                err[k].append((ev[ok] - centers[tgt.clamp(min=0)][ok]).abs().mean().item())
    model.train()
    return (float(np.mean(losses)) if losses else float("nan"),
            {k: float(np.mean(e)) if e else float("nan") for k, e in err.items()})

log = logging.getLogger("train")


class Pairs(torch.utils.data.Dataset):
    """(store, step) issue times with a lead: random per draw (train) or fixed (val)."""

    def __init__(self, paths, stations_csv, stats, index, leads=None, seed=0, hrrrf=False, dropout=0.0,
                 anchor=False, box_drop=0.0):
        self.paths, self.stations_csv, self.stats = paths, stations_csv, stats
        self.index, self.leads, self.seed = index, leads, seed
        self.hrrrf, self.dropout, self.anchor, self.box_drop = hrrrf, dropout, anchor, box_drop
        self.ms = None

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        if self.ms is None:
            self.ms = SM.MultiSamples(self.paths, self.stations_csv, self.stats, hrrrf=self.hrrrf, anchor=self.anchor)
        store, step = self.index[i]
        drop, box = 0.0, False
        if self.leads is not None:
            lead = int(self.leads[i])                  # validation: fixed lead, all stations visible
        else:
            rng = np.random.default_rng()
            lead = int(rng.integers(1, SM.LEADS + 1))
            drop = float(rng.uniform(0, self.dropout)) if self.dropout > 0 else 0.0
            box = bool(self.box_drop > 0 and rng.random() < self.box_drop)
        return self.ms.sample(int(store), int(step), lead, drop=drop, box_drop=box)


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zarr_dir", help="directory holding YYYY-MM.zarr stores")
    ap.add_argument("--months", default="2022-10:2024-09", help="first:last month (inclusive)")
    ap.add_argument("--val-start", default="2024-07-01")
    ap.add_argument("--size", default="base", choices=SIZES)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--val-samples", type=int, default=480)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--out", default=str(ROOT / "runs/seed"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--hrrrf", action="store_true", help="add the HRRR forecast for the valid time")
    ap.add_argument("--station-dropout", type=float, default=0.0, help="max per-sample station dropout rate")
    ap.add_argument("--anchor", action="store_true", help="T/Td as change from an anchor; gust event targets")
    ap.add_argument("--event-weight", type=float, default=1.0, help="loss weight of gust events' yes class")
    ap.add_argument("--box-drop", type=float, default=0.0, help="share of samples with every box station hidden")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0, help="torch seed (weight init)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import pandas as pd

    dev = torch.device(a.device if a.device != "auto" else
                       "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stations_csv = str(ROOT / "config/stations.csv")
    first, last = a.months.split(":")
    months = [str(m) for m in pd.period_range(first, last, freq="M")]
    paths = [str(Path(a.zarr_dir) / f"{m}.zarr") for m in months if (Path(a.zarr_dir) / f"{m}.zarr").exists()]
    missing = sorted(set(months) - {Path(p).stem for p in paths})
    if missing:
        log.warning("missing month stores: %s", missing)

    t0 = time.time()
    train_paths = [p for p in paths if Path(p).stem < a.val_start[:7]] or paths  # (one-month local tests)
    stats = SM.merged_stats(train_paths, stations_csv, hrrrf=a.hrrrf)          # from train months only
    (out / "stats.json").write_text(json.dumps(stats))
    torch.manual_seed(a.seed)
    ms = SM.MultiSamples(paths, stations_csv, stats, hrrrf=a.hrrrf, anchor=a.anchor)
    train_idx = ms.index(end=a.val_start)
    val_all = ms.index(start=a.val_start)
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(val_all), size=min(a.val_samples, len(val_all)), replace=False))
    val_idx, val_leads = val_all[pick], rng.integers(1, SM.LEADS + 1, size=len(pick))
    probe = ms.sample(*train_idx[0], 6)
    log.info("%d month stores; %d train issue times (< %s), %d val (fixed subset of %d); stats in %.0f s",
             len(paths), len(train_idx), a.val_start, len(val_idx), len(val_all), time.time() - t0)

    model = build_model(a.size, probe["hrrr_input_2496"].shape[0], probe["input_2496"].shape[0],
                        probe["input_4996"].shape[0], stats["hrrr"], SM.surface_bins(a.anchor)).to(dev)
    log.info("model %s: %.1fM parameters on %s (%s)", a.size, sum(p.numel() for p in model.parameters()) / 1e6, dev,
             torch.cuda.get_device_name(0) if dev.type == "cuda" else dev.type)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    def loader(ds, shuffle):
        return torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=shuffle, num_workers=a.workers,
                                           persistent_workers=a.workers > 0, drop_last=shuffle,
                                           pin_memory=dev.type == "cuda", prefetch_factor=4 if a.workers else None)

    train_dl = loader(Pairs(paths, stations_csv, stats, train_idx, hrrrf=a.hrrrf, dropout=a.station_dropout,
                            anchor=a.anchor, box_drop=a.box_drop), True)
    val_dl = loader(Pairs(paths, stations_csv, stats, val_idx, leads=val_leads, hrrrf=a.hrrrf, anchor=a.anchor), False)
    fields = ["step", "lr", "loss", "surface", "precip", "hrrr", "sec_per_step", "data_wait", "peak_mem_gb",
              "val_loss", "val_t_mae_k", "val_td_mae_k", "val_gust_mae_ms", "elapsed_h"]
    fcsv = open(out / "train_log.csv", "w", newline="")
    w = csv.DictWriter(fcsv, fieldnames=fields)
    w.writeheader()
    cfg = dict(vars(a), months=[Path(p).stem for p in paths], params=sum(p.numel() for p in model.parameters()))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    best = float("inf")
    step, t_train = 0, time.time()
    acc = dict(loss=0.0, surface=0.0, precip=0.0, hrrr=0.0, n=0, wait=0.0, dt=0.0)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stop = False
    while not stop:
        t_wait = time.time()
        for b in train_dl:
            t_got = time.time()
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a.steps, a.warmup, a.lr)
            b.pop("anchor", None)
            b = to_device(b, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.bf16):
                loss, parts, _ = compute_loss(model, b, a.event_weight)
            if not torch.isfinite(loss):
                log.warning("non-finite loss at step %d; skipping batch", step)
                opt.zero_grad(set_to_none=True)
                t_wait = time.time()
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_done = time.time()
            step += 1
            acc["loss"] += loss.item()
            acc["surface"] += sum(v.item() for v in parts["surface"].values())
            acc["precip"] += sum(v.item() for v in parts["precipitation"].values())
            acc["hrrr"] += parts["hrrr"].item()
            acc["n"] += 1
            acc["wait"] += t_got - t_wait
            acc["dt"] += t_done - t_wait
            hours = (time.time() - t_train) / 3600
            if a.max_hours and hours >= a.max_hours:
                log.info("time limit of %.1f h reached at step %d", a.max_hours, step)
                stop = True
            if step >= a.steps:
                stop = True
            row = None
            if step % a.log_every == 0 or stop:
                n = max(acc["n"], 1)
                row = dict(step=step, lr=opt.param_groups[0]["lr"], loss=acc["loss"] / n, surface=acc["surface"] / n,
                           precip=acc["precip"] / n, hrrr=acc["hrrr"] / n, sec_per_step=acc["dt"] / n,
                           data_wait=acc["wait"] / max(acc["dt"], 1e-9),
                           peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan"),
                           elapsed_h=hours)
                acc = dict(loss=0.0, surface=0.0, precip=0.0, hrrr=0.0, n=0, wait=0.0, dt=0.0)
            if step % a.eval_every == 0 or stop:
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.bf16):
                    vl, mae = evaluate(model, val_dl, dev, anchor=a.anchor)
                row = row or dict(step=step, elapsed_h=hours)
                row.update(val_loss=vl, val_t_mae_k=mae["t"], val_td_mae_k=mae["td"], val_gust_mae_ms=mae["gust"])
                ck = {"model": model.state_dict(), "size": a.size, "step": step, "val_loss": vl, "config": cfg}
                if vl < best:
                    best = vl
                    torch.save(ck, out / "best.pt")
                    log.info("new best val loss %.4f at step %d", vl, step)
            if row:
                w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})
                fcsv.flush()
                log.info("step %d %s", step, {k: round(v, 3) for k, v in row.items() if k != "step" and isinstance(v, float)})
            t_wait = time.time()
            if stop:
                break
    torch.save({"model": model.state_dict(), "size": a.size, "step": step, "config": cfg}, out / "last.pt")
    hours = (time.time() - t_train) / 3600
    log.info("done: %d steps in %.2f h (%.0f steps/h); best val loss %.4f", step, hours, step / hours, best)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step 6 smoke test: train a scaled-down metnet3-pytorch on one month store.

Two modes:
  --overfit-day 2023-01-10   train on that day's samples only; the loss should
                             fall a long way (the model can memorize a day).
  (default)                  train on the month minus its last 5 days, and report
                             validation loss and station MAE on those 5 days.

Logs one CSV row per --log-every steps: step, train loss and its parts, seconds
per step (and how much of it was waiting on data), peak GPU memory, and, at eval
steps, validation loss plus station temperature and gust MAE decoded from the
predicted bins. The summary line gives steps per hour, which with the instance
price gives dollars per 1k steps.

Usage:
  uv run --with torch --with metnet3-pytorch --with zarr --with numcodecs \\
    --with pandas --with numpy --with pyproj \\
    scripts/smoke_train.py data/zarr/2023-01.zarr --size tiny --steps 300 --overfit-day 2023-01-10
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windsock import samples as SM  # noqa: E402

log = logging.getLogger("smoke")

from windsock.model import SIZES, build_model  # noqa: E402,F401  (re-exported for train.py / predict_nn.py)


class TorchSamples(torch.utils.data.Dataset):
    """(issue step, random lead) pairs; each worker opens its own zarr handle."""

    def __init__(self, path, stations_csv, stats, steps, seed=0):
        self.path, self.stations_csv, self.stats, self.steps = path, stations_csv, stats, np.asarray(steps)
        self.seed = seed
        self.ms = None

    def __len__(self):
        return len(self.steps)

    def __getitem__(self, i):
        if self.ms is None:
            self.ms = SM.MonthSamples(self.path, self.stations_csv, stats=self.stats)
        rng = np.random.default_rng((self.seed, i, int(time.time() * 1e3) % 1_000_000))
        return self.ms.sample(int(self.steps[i]), int(rng.integers(1, SM.LEADS + 1)))


def to_device(b, dev):
    if isinstance(b, dict):
        return {k: to_device(v, dev) for k, v in b.items()}
    return b.to(dev, non_blocking=True)



@torch.no_grad()
def evaluate(model, loader, dev, max_batches):
    """Mean validation loss, and station MAE of the bin-expected value for t and gust."""
    model.eval()
    losses, err = [], {"t": [], "gust": []}
    for n, b in enumerate(loader):
        if n >= max_batches:
            break
        b = to_device(b, dev)
        loss, _ = model(**b)
        losses.append(loss.item())
        pred = model(**{k: v for k, v in b.items() if not k.endswith("targets") and k != "hrrr_target"})
        for v in err:
            logits = pred.surface[v]                                   # (B, nbins, H, W)
            centers = torch.tensor(SM.bin_centers(v), device=dev, dtype=logits.dtype)
            ev = (logits.softmax(1) * centers[None, :, None, None]).sum(1)
            tgt = b["surface_targets"][v]
            ok = tgt != SM.IGNORE
            truth = centers[tgt.clamp(min=0)]                           # bin center of the observed value
            if ok.any():
                err[v].append((ev[ok] - truth[ok]).abs().mean().item())
    model.train()
    return (float(np.mean(losses)) if losses else float("nan"),
            {v: float(np.mean(e)) if e else float("nan") for v, e in err.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zarr")
    ap.add_argument("--size", default="tiny", choices=SIZES)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overfit-day", default=None)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bf16", action="store_true", help="autocast to bfloat16 (CUDA)")
    ap.add_argument("--out", default=str(ROOT / "data/smoke"))
    ap.add_argument("--max-minutes", type=float, default=None, help="stop after this much training time")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    dev = torch.device(a.device if a.device != "auto" else
                       "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stations_csv = str(ROOT / "config/stations.csv")

    t0 = time.time()
    ms = SM.MonthSamples(a.zarr, stations_csv)
    (out / "stats.json").write_text(json.dumps(ms.stats))
    all_steps = ms.issue_steps(every=3)
    if a.overfit_day:
        train_steps = ms.issue_steps(every=3, days=[a.overfit_day])
        val_steps = train_steps
    else:
        cut = ms.times[-1].normalize() - np.timedelta64(5, "D")
        train_steps = all_steps[ms.times[all_steps] < cut]
        val_steps = all_steps[ms.times[all_steps] >= cut]
    probe = ms.sample(int(train_steps[0]), 6)
    log.info("store %s: %d issue times (train %d, val %d), %d target stations in the %dx%d box; stats in %.0f s",
             a.zarr, len(all_steps), len(train_steps), len(val_steps), len(ms.target_stations), SM.OUT, SM.OUT,
             time.time() - t0)
    log.info("input_2496 %s, input_4996 %s, hrrr %s", probe["input_2496"].shape, probe["input_4996"].shape,
             probe["hrrr_input_2496"].shape)

    model = build_model(a.size, probe["hrrr_input_2496"].shape[0], probe["input_2496"].shape[0],
                        probe["input_4996"].shape[0], ms.stats["hrrr"]).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    log.info("model %s: %.1fM parameters on %s", a.size, nparams / 1e6, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)

    def loader(steps, shuffle):
        return torch.utils.data.DataLoader(
            TorchSamples(a.zarr, stations_csv, ms.stats, steps), batch_size=a.batch, shuffle=shuffle,
            num_workers=a.workers, persistent_workers=a.workers > 0, drop_last=shuffle,
            pin_memory=dev.type == "cuda")

    train_dl, val_dl = loader(train_steps, True), loader(val_steps, False)
    tag = f"{a.size}_{'overfit_' + a.overfit_day if a.overfit_day else 'month'}_{dev.type}"
    csv_path = out / f"smoke_{tag}.csv"
    fields = ["step", "loss", "surface", "precip", "hrrr", "sec_per_step", "data_wait", "peak_mem_gb",
              "val_loss", "val_t_mae_k", "val_gust_mae_ms"]
    w = csv.DictWriter(open(csv_path, "w", newline=""), fieldnames=fields)
    w.writeheader()

    step, t_train = 0, time.time()
    acc = dict(loss=0.0, surface=0.0, precip=0.0, hrrr=0.0, n=0, wait=0.0, dt=0.0)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    while step < a.steps:
        t_wait = time.time()
        for b in train_dl:
            t_got = time.time()
            b = to_device(b, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.bf16):
                loss, parts = model(**b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if dev.type == "mps":
                torch.mps.synchronize()
            elif dev.type == "cuda":
                torch.cuda.synchronize()
            t_done = time.time()
            step += 1
            acc["loss"] += loss.item()
            acc["surface"] += sum(v.item() for v in parts.surface.values())
            acc["precip"] += sum(v.item() for v in parts.precipitation.values())
            acc["hrrr"] += parts.hrrr.item()
            acc["n"] += 1
            acc["wait"] += t_got - t_wait
            acc["dt"] += t_done - t_wait
            row = None
            if step % a.log_every == 0 or step == a.steps:
                n = acc["n"]
                row = dict(step=step, loss=acc["loss"] / n, surface=acc["surface"] / n, precip=acc["precip"] / n,
                           hrrr=acc["hrrr"] / n, sec_per_step=acc["dt"] / n, data_wait=acc["wait"] / max(acc["dt"], 1e-9),
                           peak_mem_gb=(torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else
                                        torch.mps.driver_allocated_memory() / 1e9 if dev.type == "mps" else float("nan")))
                acc = dict(loss=0.0, surface=0.0, precip=0.0, hrrr=0.0, n=0, wait=0.0, dt=0.0)
            if step % a.eval_every == 0 or step == a.steps:
                vl, mae = evaluate(model, val_dl, dev, max_batches=20)
                row = row or dict(step=step)
                row.update(val_loss=vl, val_t_mae_k=mae["t"], val_gust_mae_ms=mae["gust"])
            if row:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
                log.info("step %d %s", step, {k: round(v, 3) for k, v in row.items() if k != "step" and isinstance(v, float)})
            t_wait = time.time()
            if a.max_minutes and (time.time() - t_train) / 60 >= a.max_minutes:
                log.info("time limit of %.0f min reached at step %d", a.max_minutes, step)
                a.steps = step
            if step >= a.steps:
                break

    hours = (time.time() - t_train) / 3600
    log.info("done: %d steps in %.2f h -> %.0f steps/hour; log %s", step, hours, step / hours, csv_path)
    torch.save({"model": model.state_dict(), "size": a.size, "steps": step}, out / f"smoke_{tag}.pt")


if __name__ == "__main__":
    main()

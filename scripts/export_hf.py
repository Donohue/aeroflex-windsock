#!/usr/bin/env python3
"""
Assemble a Hugging Face model repository for a trained model:

  model.safetensors      the weights (from best.pt; no pickled code)
  config.json            what's needed to rebuild it (size, input layout, targets, leads, grid)
                         plus how it was trained
  stats.json             input normalization
  risk_cutoffs.json      gust-warning probability cutoffs (if the model has them)
  README.md              the model card (hf/README.md)
  requirements.txt       pinned dependencies (infra/live/requirements.txt + safetensors)
  windsock/ scripts/ config/ tests/   all the code and the station list; the private bucket name in
                         usage examples is replaced by <your-bucket>; the HRDPS archiver is left out

Then checks that the exported weights load into an identical model (every tensor equal,
and identical output on a random input).

Usage:
  uv run --with torch --with metnet3-pytorch --with safetensors --with numpy --with pandas --with pyproj \\
    scripts/export_hf.py <model dir with best.pt> <out dir> [--name aeroflex-windsock]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windsock import grid as G, hrrr as H, model as CM, samples as SM  # noqa: E402

BUCKET = "cavu-wx-rgz2b4"
SKIP = {"tests/test_archive_hrdps.py"}


def export_code(out: Path):
    for d in ("windsock", "scripts", "config", "tests"):
        for f in sorted((ROOT / d).rglob("*")):
            rel = f.relative_to(ROOT)
            if f.is_dir() or "__pycache__" in rel.parts or str(rel) in SKIP:
                continue
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if f.suffix in (".py", ".sh", ".md", ".txt"):
                dest.write_text(f.read_text().replace(BUCKET, "<your-bucket>"))
            else:
                shutil.copy2(f, dest)
    req = (ROOT / "infra/live/requirements.txt").read_text()
    req = re.sub(r"^# .*\n", "", req, flags=re.M)
    (out / "requirements.txt").write_text(
        "# Pinned to the versions the model was trained and tested with. torch from the CPU or CUDA index.\n"
        "--extra-index-url https://download.pytorch.org/whl/cpu\n" + req + "safetensors>=0.4\n")


def config_for(ck: dict, name: str) -> dict:
    tc = ck.get("config", {})
    hrrrf, anchor = bool(tc.get("hrrrf")), bool(tc.get("anchor"))
    return {
        "name": name,
        "architecture": "MetNet-3 (metnet3-pytorch 0.0.12), scaled down",
        "size": ck["size"],
        "metnet3": CM.SIZES[ck["size"]],
        "parameters": sum(v.numel() for v in ck["model"].values()),
        "checkpoint_step": ck.get("step"),
        "hrrrf": hrrrf,
        "anchor": anchor,
        "inputs": {
            "input_2496_channels": CM.input_2496_channels(hrrrf, anchor),
            "input_4996_channels": CM.INPUT_4996,
            "hrrr_channels": H.CHANNELS,
            "hrrr_forecast_channels": H.FCST_CHANNELS if hrrrf else [],
            "spatial_size": SM.INPUT,
            "note": "Inputs are built by windsock.samples.MonthSamples (training stores) or windsock.live "
                    "(real-time feeds); see README.md.",
        },
        "targets": {
            "surface": SM.surface_bins(anchor),
            "bins": {v: list(SM.BINS[v]) for v in SM.surface_vars(anchor) if v in SM.BINS},
            "gust_events_kt": SM.EVENTS if anchor else {},
            "precipitation_bins": SM.PRECIP_BINS,
            "output_box_cells": SM.OUT,
        },
        "lead_times_minutes": [10 * k for k in range(1, SM.LEADS + 1)],
        "grid": {"name": G.DOMAIN.name, "resolution_km": 9, "crs": G.HRRR_PROJ4,
                 "center": "12N (41.0086N, 74.7380W)", "stations": "config/stations.csv"},
        "training": {k: tc[k] for k in ("months", "val_start", "steps", "batch", "lr", "warmup", "station_dropout",
                                        "event_weight", "box_drop", "weight_decay", "seed") if k in tc},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--name", default="aeroflex-windsock")
    a = ap.parse_args()
    from safetensors.torch import save_file

    md, out = Path(a.model_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(md / "best.pt", map_location="cpu", weights_only=False)
    save_file({k: v.contiguous() for k, v in ck["model"].items()}, str(out / "model.safetensors"),
              metadata={"format": "pt", "name": a.name})
    (out / "config.json").write_text(json.dumps(config_for(ck, a.name), indent=1))
    for f in ("stats.json", "risk_cutoffs.json"):
        if (md / f).exists():
            shutil.copy2(md / f, out / f)
    card = ROOT / "hf/README.md"
    if card.exists():
        shutil.copy2(card, out / "README.md")
    export_code(out)

    # Check: same tensors, same output
    a_ = CM.load(md)["model"]
    b_ = CM.load(out)["model"]
    sa, sb = a_.state_dict(), b_.state_dict()
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa), "weights differ"
    g = torch.Generator().manual_seed(0)
    n2496 = CM.input_2496_channels(bool(ck["config"].get("hrrrf")), bool(ck["config"].get("anchor")))
    x = dict(lead_times=torch.tensor([6]),
             input_2496=torch.randn(1, n2496, SM.INPUT, SM.INPUT, generator=g),
             input_4996=torch.randn(1, CM.INPUT_4996, SM.INPUT, SM.INPUT, generator=g),
             hrrr_input_2496=torch.randn(1, CM.HRRR_CHANNELS, SM.INPUT, SM.INPUT, generator=g),
             hrrr_stale_state=torch.ones(1, 1, SM.INPUT, SM.INPUT))
    with torch.no_grad():
        pa, pb = a_(**x), b_(**x)
    same = all(torch.equal(pa.surface[k], pb.surface[k]) for k in pa.surface)
    assert same, "outputs differ"
    print(f"exported {a.name} to {out}: {len(sa)} tensors equal, identical output on a random input")


if __name__ == "__main__":
    main()

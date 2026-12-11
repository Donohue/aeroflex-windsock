"""
The model: a scaled-down MetNet-3 (metnet3-pytorch, MIT) sized by SIZES, and a loader
for either format a trained model is kept in:

  training checkpoint   <dir>/best.pt (scripts/train.py: state dict + size + config)
  published             <dir>/model.safetensors + <dir>/config.json (scripts/export_hf.py)

both next to stats.json (input normalization) and, optionally, risk_cutoffs.json
(gust-warning probability cutoffs, scripts/tune_nn_risk.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from windsock import samples as SM

SIZES = {  # scaled-down MetNet-3 (the full model is dim 512, depth 12, 32 heads: 227M)
    "tiny": dict(dim=64, attn_depth=2, attn_heads=4, attn_dim_head=32, resnet_block_depth=1),
    "small": dict(dim=128, attn_depth=4, attn_heads=4, attn_dim_head=32, resnet_block_depth=2),
    "medium": dict(dim=256, attn_depth=6, attn_heads=8, attn_dim_head=32, resnet_block_depth=2),   # 15.8M
    "base": dict(dim=384, attn_depth=8, attn_heads=12, attn_dim_head=32, resnet_block_depth=2),     # 34.5M, the plan's 20-40M
}

HRRR_CHANNELS = 34                                    # windsock.hrrr.CHANNELS (analysis input)
INPUT_4996 = 8 + 3 + 1                                # latest GOES bands, MRMS products, in-domain mask


def input_2496_channels(hrrrf: bool, anchor: bool) -> int:
    """input_2496 channels, in windsock.samples' concatenation order: GOES (6 frames x 8),
    MRMS (3 x 3), stations (2 frames x 7), NaN masks (2), static (4), in-domain (1),
    time and satellite constants (5), HRRR forecast (24 + mask + age), anchors (4)."""
    return 6 * 8 + 3 * 3 + 2 * 7 + 2 + 4 + 1 + 5 + (26 if hrrrf else 0) + (4 if anchor else 0)


def build_model(size, hrrr_channels, in_2496, in_4996, stats_hrrr, surface_bins=None):
    from metnet3_pytorch import MetNet3

    mean = torch.tensor(stats_hrrr[0], dtype=torch.float32)
    var = torch.tensor(stats_hrrr[1], dtype=torch.float32) ** 2
    return MetNet3(
        **SIZES[size],
        num_lead_times=SM.LEADS + 1,
        lead_time_embed_dim=32,
        input_spatial_size=SM.INPUT,
        vit_window_size=8,
        input_2496_channels=in_2496,
        input_4996_channels=in_4996,
        surface_and_hrrr_target_spatial_size=SM.OUT,
        crop_size_post_16km=16,
        hrrr_channels=hrrr_channels,
        hrrr_norm_strategy="precalculated",
        hrrr_norm_statistics=torch.stack([mean, var]),
        precipitation_target_bins=dict(mrms_rate=SM.PRECIP_BINS),
        surface_target_bins=surface_bins or {v: SM.BINS[v][0] for v in SM.TARGET_VARS},
    )


def load(model_dir) -> dict:
    """Load a trained model from a directory in either format. Returns
    {model (eval mode, CPU), size, hrrrf, anchor, stats, cutoffs (or None), step, name}."""
    d = Path(model_dir)
    stats = json.loads((d / "stats.json").read_text())
    cutoffs = json.loads((d / "risk_cutoffs.json").read_text()) if (d / "risk_cutoffs.json").exists() else None
    if (d / "model.safetensors").exists():
        from safetensors.torch import load_file

        cfg = json.loads((d / "config.json").read_text())
        state, size, step = load_file(str(d / "model.safetensors")), cfg["size"], cfg.get("checkpoint_step")
        hrrrf, anchor, name = bool(cfg["hrrrf"]), bool(cfg["anchor"]), cfg.get("name", d.name)
    else:
        ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
        state, size, step = ck["model"], ck["size"], ck.get("step")
        hrrrf = bool(ck.get("config", {}).get("hrrrf", False))
        anchor = bool(ck.get("config", {}).get("anchor", False))
        name = f"windsock-{d.name}"
    model = build_model(size, HRRR_CHANNELS, input_2496_channels(hrrrf, anchor), INPUT_4996, stats["hrrr"],
                        SM.surface_bins(anchor))
    model.load_state_dict(state)
    model.eval()
    return dict(model=model, size=size, hrrrf=hrrrf, anchor=anchor, stats=stats, cutoffs=cutoffs, step=step,
                name=name)

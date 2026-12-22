"""Load a trained force model with its test data, and predict force quantiles per pixel.
Used by eval_groups, eval_readout and the force baselines' scoring."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from force_net import heads
from force_net.model import build_model_for
from force_net.train import GPUDataV2

MIN_PX = 20
QS = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)


def build(run: Path, D, te, dev):
    args = json.loads((run / "args.json").read_text())
    inp = args.get("input", "depth")
    sub = {k: np.asarray(D[k][te]) for k in ("rgb", "depth", "inst", "seed", "view", "obj_off")}
    if "K" in D:
        sub["K"] = D["K"][te]
    sub.update({k: v for k, v in D.items() if k.startswith("obj_") and k != "obj_off"})
    data = GPUDataV2(sub, dev, use_depth=not args.get("no_depth", False), input_mode=inp,
                     ignore_creep=args.get("ignore_creep", False))
    in_ch = 3 if args.get("no_depth") else (6 if inp == "xyz" else 4)
    head = args.get("head", "lognormal")
    model = build_model_for(args, in_ch, heads.n_out(head))     # TwoTask for --target both (returns force by default)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    return model.to(dev).eval(), data, args, sub


@torch.no_grad()
def predict(model, data, head, idx):
    x, _ = data.batch(np.asarray(idx))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x).float()
    q = np.stack([heads.quantile_force(out, p, head) for p in QS], 1)          # (B, Q, H, W), NaN = above 200 N
    sigma = heads.lognormal_params(out)[1].cpu().numpy() if head == "lognormal" else None
    return q, sigma

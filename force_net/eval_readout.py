"""Compare point-estimate read-outs of an experts-head run on the test split (no retraining).

    python -m force_net.eval_readout runs/room_v3/08_experts_free_dino [runs/room_v3/07_experts_ranges_dino]

Read-outs, per pixel (all respect P(never): if P(never) > 0.5 the pixel is predicted "never"):
  median  the mixture median (what training/evaluation use now: heads.quantile_force(out, 0.5))
  top     argmax of the router softmax pi, then that expert's median exp(mu_k)   (hard gate at inference)
  mode    the force where the mixture density over log F peaks (grid search)
Scored like train_rooms.evaluate: moving household pixels, error = |log pred - log-middle of the label interval|.
Also reports how often the router is split (max pi < 0.6 / 0.8) and each read-out's error on split vs confident pixels.
Writes <run>/readout_test.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from force_net import heads
from force_net.data import load
from force_net.train import split
from force_net.evaluate import build

GRID = torch.linspace(float(np.log(1e-3)), float(np.log(1e4)), 361)


@torch.no_grad()
def readouts(out, head):
    a, router, mu, sigma = heads.expert_params(out, head)
    pi = torch.softmax(router, 1)
    never = torch.sigmoid(a) > 0.5
    med = torch.from_numpy(heads.quantile_force(out, 0.5, head)).to(out.device)
    top = torch.exp(torch.gather(mu, 1, pi.argmax(1, keepdim=True)).squeeze(1))
    g = GRID.to(out.device).view(1, -1, 1, 1, 1)                                   # (1, J, 1, 1, 1)
    best = torch.full_like(a, -1e30); mode = torch.zeros_like(a)
    for j0 in range(0, g.shape[1], 40):                                            # chunk the grid (memory)
        gj = g[:, j0:j0 + 40]
        dens = (pi.unsqueeze(1) * torch.exp(-0.5 * ((gj - mu.unsqueeze(1)) / sigma.unsqueeze(1)) ** 2)
                / sigma.unsqueeze(1)).sum(2)                                        # (B, j, H, W), density in log F
        v, i = dens.max(1)
        upd = v > best
        best = torch.where(upd, v, best)
        mode = torch.where(upd, gj.view(-1)[i], mode)
    mode = torch.exp(mode)
    nan = torch.full_like(a, float("nan"))
    top = torch.where(never, nan, top); mode = torch.where(never, nan, mode)
    return {"median": med, "top": top, "mode": mode}, pi.max(1).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data/room_v3")
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    D = load(a.data)
    _, _, te = split(D["seed"])
    dev = torch.device("cuda")
    held_all = torch.from_numpy(D["obj_heldout"]).to(dev)
    role_all = torch.from_numpy(D["obj_role"]).to(dev)
    for r in map(Path, a.runs):
        model, data, args, sub = build(r, D, te, dev)
        head = args.get("head", "lognormal")
        assert head in heads.EXPERT_HEADS, f"{r}: not an experts head"
        keep = {k: [] for k in ("median", "top", "mode", "true", "held", "pimax")}
        idx = np.arange(len(te))
        for i in range(0, len(idx), a.bs):
            b = idx[i:i + a.bs]
            x, t = data.batch(b, w_static=args.get("w_static", 0.2))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x).float()
            R, pimax = readouts(out, head)
            gid = (data.off[torch.as_tensor(b, device=dev)].view(-1, 1, 1) + t["inst"] - 1).clamp(min=0)
            m = (t["inst"] > 0) & (t["kind"] == 0) & (role_all[gid] == 0)             # moving household pixels
            mid = torch.where(torch.isfinite(t["lo"]), (t["lo"] + t["hi"]) / 2, t["hi"])
            for k in ("median", "top", "mode"):
                keep[k].append(R[k][m].cpu().numpy())
            keep["true"].append(mid[m].cpu().numpy()); keep["held"].append(held_all[gid][m].cpu().numpy())
            keep["pimax"].append(pimax[m].cpu().numpy())
        K = {k: np.concatenate(v) for k, v in keep.items()}

        def score(pred, msk):
            p = np.log(np.where(np.isfinite(pred[msk]), pred[msk], 1e4))
            e = np.abs(p - K["true"][msk]) / np.log(2)
            return {"n": int(msk.sum()), "err": float(2 ** np.median(e)), "within2": float(np.mean(e <= 1))}

        allm = np.ones(len(K["true"]), bool)
        groups = {"household": allm, "seen": ~K["held"], "held-out": K["held"],
                  "router split (max pi < 0.6)": K["pimax"] < 0.6,
                  "router confident (max pi >= 0.8)": K["pimax"] >= 0.8}
        res = {"split_share": {"max_pi<0.6": float(np.mean(K["pimax"] < 0.6)),
                               "max_pi<0.8": float(np.mean(K["pimax"] < 0.8))},
               "groups": {g: {k: score(K[k], msk) for k in ("median", "top", "mode")} for g, msk in groups.items()
                          if msk.any()}}
        (r / "readout_test.json").write_text(json.dumps(res, indent=1))
        print(f"\n{r.name}: {len(K['true'])} moving household pixels; router split (max pi < 0.6): "
              f"{res['split_share']['max_pi<0.6']:.1%}, < 0.8: {res['split_share']['max_pi<0.8']:.1%}")
        print(f"{'group':34s} {'n':>8s}  " + "  ".join(f"{k:>16s}" for k in ("median", "top", "mode")))
        for g, d in res["groups"].items():
            print(f"{g:34s} {d['median']['n']:8d}  " + "  ".join(
                f"x{d[k]['err']:.3f} ({d[k]['within2']:5.1%})" for k in ("median", "top", "mode")))
        del model, data
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

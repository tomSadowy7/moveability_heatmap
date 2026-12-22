"""Train / evaluate the unconditional manipulability heatmap model.

    python -m force_net.train_tabletop --data data/pilot_v1 --out runs/uncond_rgbd
    python -m force_net.train_tabletop --data data/pilot_v1 --out runs/uncond_rgb --no-depth

Outputs (11 channels at full resolution):
  0..8  cumulative force head: logit P(min horizontal push to move <= LEVELS[k])
  9,10  probe head: logit P(push at this pixel moves its object) at 5 N / 20 N
The whole dataset sits on the GPU (≈1 GB), so there is no DataLoader.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from force_net import heads
from force_net.data_tabletop import LEVELS, load_cache, split_indices
from force_net.model import HeatmapUNet
from force_data.tabletop import MATERIAL_NAMES, SHAPES

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
EVAL_K = {5: 3, 10: 4, 20: 5}         # force (N) -> cumulative channel


def auroc(y, s):
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bal_acc(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    accs = [np.mean(p[y == c] == c) for c in (False, True) if (y == c).any()]
    return float(np.mean(accs)) if accs else float("nan")


class GPUData:
    def __init__(self, D, dev, use_depth):
        self.dev, self.use_depth = dev, use_depth
        self.rgb = torch.from_numpy(D["rgb"]).to(dev)                     # S,H,W,3 u8
        self.depth = torch.from_numpy(D["depth"]).to(dev)                 # S,H,W f16
        self.cls = torch.from_numpy(D["cls"]).to(dev)                     # S,H,W i8
        self.isobj = torch.from_numpy(D["inst"] > 0).to(dev)
        self.puv = torch.from_numpy(D["probe_uv"].astype(np.int64)).to(dev)
        self.plab = torch.from_numpy(D["probe_lab"]).to(dev)
        self.pisobj = torch.from_numpy(D["probe_isobj"]).to(dev)
        self.W = self.rgb.shape[2]

    def batch(self, idx, augment=False):
        idx = torch.as_tensor(idx, device=self.dev)
        rgb = self.rgb[idx].permute(0, 3, 1, 2).float() / 255.0
        dep = self.depth[idx].float().unsqueeze(1)
        cls, isobj = self.cls[idx].long(), self.isobj[idx]
        puv, plab, pisobj = self.puv[idx].clone(), self.plab[idx].long(), self.pisobj[idx]
        if augment:
            B = len(idx)
            flip = torch.rand(B, device=self.dev) < 0.5
            f4 = flip.view(B, 1, 1, 1)
            rgb = torch.where(f4, rgb.flip(-1), rgb)
            dep = torch.where(f4, dep.flip(-1), dep)
            cls = torch.where(flip.view(B, 1, 1), cls.flip(-1), cls)
            isobj = torch.where(flip.view(B, 1, 1), isobj.flip(-1), isobj)
            puv[..., 0] = torch.where(flip.view(B, 1), self.W - 1 - puv[..., 0], puv[..., 0])
            gain = torch.empty(B, 1, 1, 1, device=self.dev).uniform_(0.8, 1.2)
            bias = torch.empty(B, 1, 1, 1, device=self.dev).uniform_(-0.08, 0.08)
            rgb = (rgb * gain + bias).clamp(0, 1)
            dep = torch.where(dep > 0, dep + 0.005 * torch.randn_like(dep), dep)
        x = (rgb - MEAN.to(self.dev)) / STD.to(self.dev)
        if self.use_depth:
            x = torch.cat([x, (dep - 1.2) / 0.6], 1)
        return x, cls, isobj, puv, plab, pisobj


def losses(out, cls, isobj, puv, plab, pisobj, w_static, head="cum"):
    B = out.shape[0]
    w = (cls >= 0).float() * torch.where(isobj, 1.0, w_static)
    l_cum = heads.force_loss(out, cls, w, head)            # force head (see heads.py); probes are the last 2 channels
    bi = torch.arange(B, device=out.device).view(B, 1)
    pl = out[:, -2:].permute(0, 2, 3, 1)[bi, puv[..., 1], puv[..., 0]]           # B,P,2
    pv = (plab >= 0).float()
    pw = pv * torch.where(pisobj, 1.0, w_static).unsqueeze(-1)
    l_pr = (F.binary_cross_entropy_with_logits(pl.float(), plab.clamp(min=0).float(), reduction="none") * pw).sum() / (pw.sum() + 1e-6)
    return l_cum, l_pr


@torch.no_grad()
def predict(model, data, idx, bs=32, head="cum"):
    """N,11,H,W for every head: channels 0-8 = P(moves at <= LEVELS[k]), 9-10 = probe P at 5 / 20 N."""
    model.eval()
    outs = []
    for i in range(0, len(idx), bs):
        x = data.batch(idx[i:i + bs])[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x)
        outs.append(torch.cat([heads.cdf9(o, head), torch.sigmoid(o[:, -2:].float())], 1).cpu())
    return torch.cat(outs).numpy()


@torch.no_grad()
def evaluate(model, data, D, idx, w_static, full=False, head="cum"):
    model.eval()
    tot = [0.0, 0.0]
    for i in range(0, len(idx), 32):
        b = data.batch(idx[i:i + 32])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(b[0])
        lc, lp = losses(out, *b[1:], w_static, head)
        tot[0] += lc.item() * len(b[0]); tot[1] += lp.item() * len(b[0])
    res = dict(loss_cum=tot[0] / len(idx), loss_probe=tot[1] / len(idx))
    P = predict(model, data, idx, head=head)
    cls, inst = D["cls"][idx], D["inst"][idx]
    on = inst > 0
    for F_, k in EVAL_K.items():
        res[f"pix_auroc@{F_}N"] = auroc((cls[on] <= k), P[:, k][on])
    # head-independent force-distribution metrics on object pixels (comparable across heads):
    #   bin_nll: -log P(true force bin) from the 10-bin distribution implied by the 9-level CDF
    #   bin_exact / bin_within1: predicted bin (first level with CDF >= 0.5, else "never") vs the true bin
    Pc = np.maximum.accumulate(P[:, :9], axis=1)
    pmf = np.diff(np.concatenate([np.zeros_like(Pc[:, :1]), Pc, np.ones_like(Pc[:, :1])], 1), axis=1)
    onv = on & (cls >= 0)
    c_on = cls[onv].astype(np.int64)
    p_true = pmf.transpose(0, 2, 3, 1)[onv][np.arange(len(c_on)), c_on]
    res["bin_nll"] = float(-np.mean(np.log(np.clip(p_true, 1e-6, 1))))
    pred_bin = np.where((Pc >= 0.5).any(1), (Pc >= 0.5).argmax(1), 9)[onv]
    res["bin_exact"] = float(np.mean(pred_bin == c_on))
    res["bin_within1"] = float(np.mean(np.abs(pred_bin - c_on) <= 1))
    # probes on objects
    puv, plab, pis = D["probe_uv"][idx], D["probe_lab"][idx], D["probe_isobj"][idx]
    pp = np.stack([P[n, 9:11][:, puv[n, :, 1], puv[n, :, 0]] for n in range(len(idx))])   # N,2,P
    pp = pp.transpose(0, 2, 1)                                                              # N,P,2
    for j, F_ in enumerate((5, 20)):
        m = pis & (plab[..., j] >= 0)
        res[f"probe_auroc@{F_}N"] = auroc(plab[..., j][m] == 1, pp[..., j][m])
        res[f"probe_balacc@{F_}N"] = bal_acc(plab[..., j][m] == 1, pp[..., j][m] > 0.5)
    if not full:
        return res, P
    # object-level: mean prob over the object's visible pixels (>= 20 px)
    sel = np.isin(D["obj_scene"], idx)
    pos = {s: n for n, s in enumerate(idx)}
    rows = []
    for o in np.nonzero(sel)[0]:
        s = D["obj_scene"][o]
        local = o - np.nonzero(D["obj_scene"] == s)[0][0]
        mask = inst[pos[s]] == local + 1
        if mask.sum() < 20:
            continue
        rows.append((o, P[pos[s], :9][:, mask].mean(1)))
    oid = np.array([r[0] for r in rows])
    op = np.stack([r[1] for r in rows])
    fh = D["obj_fmin_h"][oid]
    res["n_objects_eval"] = int(len(oid))
    groups = {"all": np.ones(len(oid), bool)}
    for m, name in enumerate(MATERIAL_NAMES):
        groups[f"mat={name}"] = D["obj_material"][oid] == m
    for s_, name in enumerate(SHAPES):
        groups[f"shape={name}"] = D["obj_shape"][oid] == s_
    groups["hollow"] = D["obj_hollow"][oid]
    groups["anchored"] = D["obj_anchored"][oid]
    groups["normal"] = ~(D["obj_hollow"][oid] | D["obj_anchored"][oid])
    obj = {}
    for F_, k in EVAL_K.items():
        y = fh <= LEVELS[k]
        for g, m in groups.items():
            if m.sum() == 0:
                continue
            obj.setdefault(g, {})[f"acc@{F_}N"] = float(np.mean((op[m, k] > 0.5) == y[m]))
            obj[g][f"balacc@{F_}N"] = bal_acc(y[m], op[m, k] > 0.5)
            obj[g][f"auroc@{F_}N"] = auroc(y[m], op[m, k])
            obj[g]["n"] = int(m.sum())
            obj[g][f"pos_rate@{F_}N"] = float(y[m].mean())
    res["object"] = obj
    # monotonicity of cumulative head (should be non-decreasing in k)
    res["cum_monotone_viol"] = float(np.mean(np.diff(op, axis=1) < -0.02))
    return res, P


def save_viz(D, idx, P, path, n=6, k=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(n, 5, figsize=(16, 3.2 * n), squeeze=False)
    for r in range(n):
        s = idx[r]
        rgb, cls, inst = D["rgb"][s], D["cls"][s], D["inst"][s]
        gt = np.where(cls >= 0, (cls <= k).astype(float), np.nan)
        pr = np.where(cls >= 0, P[r, k], np.nan)
        H, W = cls.shape
        g = np.full((H, W), np.nan)
        for (u, v), l in zip(D["probe_uv"][s], D["probe_lab"][s][:, 1]):
            if l >= 0:
                g[max(v - 3, 0):v + 4, max(u - 3, 0):u + 4] = l
        ax[r, 0].imshow(rgb); ax[r, 0].set_title(f"test seed {D['seeds'][s]}")
        ax[r, 1].imshow(rgb); ax[r, 1].imshow(gt, cmap="RdYlGn", vmin=0, vmax=1, alpha=0.6)
        ax[r, 1].set_title(f"GT movable <= {LEVELS[k]:g} N")
        ax[r, 2].imshow(rgb); ax[r, 2].imshow(pr, cmap="RdYlGn", vmin=0, vmax=1, alpha=0.6)
        ax[r, 2].set_title(f"pred P(movable <= {LEVELS[k]:g} N)")
        ax[r, 3].imshow(rgb); ax[r, 3].imshow(g, cmap="RdYlGn", vmin=0, vmax=1, alpha=0.7)
        ax[r, 3].set_title("GT probe moved @ 20 N")
        ax[r, 4].imshow(rgb); ax[r, 4].imshow(np.where(cls >= 0, P[r, 10], np.nan), cmap="RdYlGn", vmin=0, vmax=1, alpha=0.6)
        ax[r, 4].set_title("pred probe P(moved @ 20 N)")
        for a in ax[r]:
            a.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=75); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--w-static", type=float, default=0.2)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop early")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=0, help="use only the first N training scenes (data-scaling curve)")
    ap.add_argument("--head", choices=heads.HEADS, default="cum",
                    help="force head: cum = BCE on 9 thresholds; lognormal = mean/std of log force + P(never)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    dev = torch.device("cuda")
    t0 = time.time()
    D = load_cache(a.data)
    tr, va, te = split_indices(D["seeds"], a.max_train)
    print(f"loaded {len(D['seeds'])} scenes in {time.time() - t0:.0f}s; split {len(tr)}/{len(va)}/{len(te)}", flush=True)
    data = GPUData(D, dev, use_depth=not a.no_depth)
    model = HeatmapUNet(in_ch=3 if a.no_depth else 4, n_out=heads.n_out(a.head))
    heads.init_head(model, a.head)
    model = model.to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    spe = math.ceil(len(tr) / a.bs)
    total = spe * a.epochs if not a.max_steps else a.max_steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    best, step, log = float("inf"), 0, open(out / "log.jsonl", "w")
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(tr)
        tl = [0.0, 0.0]
        for i in range(0, len(perm), a.bs):
            b = data.batch(perm[i:i + a.bs], augment=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(b[0].contiguous(memory_format=torch.channels_last))
            lc, lp = losses(o, *b[1:], a.w_static, a.head)
            loss = lc + lp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step(); step += 1
            tl[0] += lc.item(); tl[1] += lp.item()
            if a.max_steps and step >= a.max_steps:
                break
        nb = math.ceil(len(perm) / a.bs)
        rec = dict(epoch=ep, step=step, train_cum=tl[0] / nb, train_probe=tl[1] / nb, time=time.time() - t0)
        if ep % 5 == 4 or ep == a.epochs - 1 or a.max_steps:
            vr, _ = evaluate(model, data, D, va, a.w_static, head=a.head)
            rec.update({f"val_{k}": v for k, v in vr.items()})
            vl = vr["loss_cum"] + vr["loss_probe"]
            if vl < best:
                best = vl
                torch.save(model.state_dict(), out / "best.pt")
                rec["saved"] = True
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    for name, idx in (("val", va), ("test", te)):
        res, P = evaluate(model, data, D, idx, a.w_static, full=True, head=a.head)
        (out / f"metrics_{name}.json").write_text(json.dumps(res, indent=1))
        if name == "test":
            save_viz(D, idx, P, out / "test_viz.png")
            np.savez_compressed(out / "test_pred_k4_probe20.npz", seeds=D["seeds"][idx],
                                p10=P[:, 4].astype(np.float16), probe20=P[:, 10].astype(np.float16))
    print("test", json.dumps({k: v for k, v in res.items() if k != "object"}), flush=True)
    print("test object all", json.dumps(res["object"]["all"]), flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

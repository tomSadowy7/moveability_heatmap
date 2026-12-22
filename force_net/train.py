"""Train the log-normal force heatmap model on room_v2 (multi-view rooms, interval force labels).

    python -m force_net.train --data data/room_v3 --out runs/room_v3_lognormal
    python -m force_net.train --data data/room_v2 --out runs/room_v2_ft --init runs/local_lognormal/best.pt

Loss weighting (default "object"): each visible object in an image contributes equally whatever its pixel area,
household objects x --household-weight (2), floor+walls together x --w-static (0.5); "pixel" = the first run's
per-pixel weighting. Checkpoint = best validation household median error (--select), last epoch also saved (last.pt).
Split by room seed (as the tabletop): val 1600-1799, test 1800-1999, train the rest; val/test rooms also contain
the held-out assets. Validation runs every --val-every epochs; the checkpoint with the lowest val loss is kept.
Metrics (object pixels, true masks used only for scoring):
  nll            the interval loss (includes -log(interval width), so it is not comparable with tabletop runs)
  med_err        median |log2(predicted median force / true force)| (true = geometric middle of the interval),
                 i.e. how many doublings off; within_x2 / within_x1.5 = fraction within a factor 2 / 1.5
  bin_within1    9-level bin metric shared with the tabletop runs; auroc@10N = movable at <= 10 N
  fixed_auroc    p_never separating furniture pixels from object pixels
broken down by mass source (ABO measured / scanned estimated) and held-out assets.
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

from force_net import heads
from force_net.data_tabletop import LEVELS
from force_net.data import load
from force_net.model import build_model, build_model_for, load_partial
from force_net.train_tabletop import MEAN, STD, auroc

VAL, TEST = (1600, 1800), (1800, 2000)
MASS_TOL = 1.05                # --target mass: label interval = mass / 1.05 .. mass x 1.05

# --color-jitter (room_v4 onwards): mild appearance augmentation against memorising objects by their exact look
HUE_MAX = 0.2 * math.pi        # per-object hue rotation, up to +-36 deg (0.1 of the colour wheel), textured objects only
SAT_RANGE = (0.8, 1.2)         # per-image saturation scale
BLUR_P, BLUR_SIGMA = 0.3, (0.3, 1.0)    # Gaussian blur, probability and sigma (pixels)
NOISE_P, NOISE_STD = 0.5, 0.02          # Gaussian pixel noise, probability and max std (rgb in 0-1)
TEXTURED = ("abo", "ycb", "asos", "gso")    # real product textures; HILO is painted one flat colour chosen from its
                                            # material, so its colour is a real cue and is not hue-shifted


def color_jitter(rgb, inst, gid, textured):
    """rgb (B,3,H,W) in 0-1, inst (B,H,W) (k+1 = object k, <= 0 not an object), gid (B,H,W) global object index,
    textured (M,) bool. Hue: every textured object gets its own rotation of the chroma plane (YIQ, so brightness is
    kept), redrawn every batch; the rest of the image keeps its hue. Then a per-image saturation scale, and sometimes a
    light blur and pixel noise (fine print and logos become a less reliable ID). Training only."""
    B, _, H, W = rgb.shape
    dev = rgb.device
    ang_obj = torch.empty(len(textured), device=dev).uniform_(-HUE_MAX, HUE_MAX) * textured
    ang = torch.where(inst > 0, ang_obj[gid], torch.zeros((), device=dev)).unsqueeze(1)
    sat = torch.empty(B, 1, 1, 1, device=dev).uniform_(*SAT_RANGE)
    R, G, Bl = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    Y = 0.299 * R + 0.587 * G + 0.114 * Bl
    I = 0.596 * R - 0.274 * G - 0.322 * Bl
    Q = 0.211 * R - 0.523 * G + 0.312 * Bl
    c, s = torch.cos(ang), torch.sin(ang)
    I, Q = sat * (c * I - s * Q), sat * (s * I + c * Q)
    rgb = torch.cat([Y + 0.956 * I + 0.621 * Q, Y - 0.272 * I - 0.647 * Q, Y - 1.106 * I + 1.703 * Q], 1).clamp(0, 1)
    blur = torch.rand(B, device=dev) < BLUR_P
    if blur.any():
        sig = torch.empty(int(blur.sum()), device=dev).uniform_(*BLUR_SIGMA)
        x = torch.arange(-2, 3, device=dev, dtype=torch.float32)
        k1 = torch.exp(-x.view(1, -1) ** 2 / (2 * sig.view(-1, 1) ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
        k = (k1[:, :, None] * k1[:, None, :]).repeat_interleave(3, 0).unsqueeze(1)          # (nb*3, 1, 5, 5)
        xb = rgb[blur].reshape(1, -1, H, W)
        rgb[blur] = F.conv2d(F.pad(xb, (2, 2, 2, 2), mode="replicate"), k, groups=k.shape[0]).view(-1, 3, H, W)
    noisy = (torch.rand(B, 1, 1, 1, device=dev) < NOISE_P).float()
    std = torch.empty(B, 1, 1, 1, device=dev).uniform_(0, NOISE_STD) * noisy
    return (rgb + std * torch.randn_like(rgb)).clamp(0, 1)


class GPUDataV2:
    def __init__(self, D, dev, use_depth, chunk=2048, input_mode="depth", ignore_creep=False, jitter=False,
                 target="force"):
        self.dev, self.use_depth, self.input_mode, self.jitter = dev, use_depth, input_mode, jitter
        if ignore_creep:
            assert "obj_creep" in D, "no creep flags in the cache: run  python -m force_data.tag_motion ... --cache"
        if input_mode == "xyz":
            assert "K" in D, "no camera intrinsics in the cache: run  python -m force_net.data <data> --add-k"
            self.K = torch.from_numpy(np.asarray(D["K"])).to(dev)
        N = len(D["seed"])

        def up(a, dt):
            t = torch.empty(a.shape, dtype=dt, device=dev)
            for i in range(0, N, chunk):
                t[i:i + chunk] = torch.from_numpy(np.ascontiguousarray(a[i:i + chunk])).to(dev)
            return t
        self.rgb = up(D["rgb"], torch.uint8)
        self.depth = up(D["depth"], torch.float16)
        self.inst = up(D["inst"], torch.int16)
        self.off = torch.from_numpy(np.asarray(D["obj_off"])).to(dev)
        t = lambda k, dt: torch.from_numpy(np.asarray(D[f"obj_{k}"])).to(dev, dt)
        self.lo, self.hi, self.kind, self.cls = t("log_lo", torch.float32), t("log_hi", torch.float32), \
            t("kind", torch.int8), t("cls", torch.int8)
        self.role = t("role", torch.int8) if "obj_role" in D else torch.zeros_like(self.kind)
        # mass labels: every movable object's label is its mass in kg (a narrow interval, +-5 %, around it); "heavy"
        # objects are ordinary labels here. Floor / walls stay "fixed".
        m = t("mass", torch.float32).clamp(min=1e-3)
        mlo, mhi = torch.log(m / MASS_TOL), torch.log(m * MASS_TOL)
        mkind = torch.where(self.kind == 2, self.kind, torch.zeros_like(self.kind))
        self.target = target
        if target == "mass":
            # --target mass: the same model and loss on the mass labels; every metric then reads in kg
            self.lo, self.hi, self.kind = mlo, mhi, mkind
            lv = torch.tensor(LEVELS, device=dev)
            self.cls = torch.bucketize(m * MASS_TOL, lv).clamp(max=len(LEVELS) - 1).to(torch.int8)
        elif target == "both":
            # --target both: force labels as usual (metrics stay in N) plus the mass labels for the second head
            self.mlo, self.mhi, self.mkind = mlo, mhi, mkind
        # objects whose label is soft-contact creep (force_data.tag_motion): their pixels are treated like sky,
        # i.e. left out of the loss and of every metric
        self.ignore = t("creep", torch.bool) if ignore_creep else torch.zeros_like(self.kind, dtype=torch.bool)
        from force_net.data import SOURCES
        src = t("source", torch.long)
        self.textured = torch.zeros_like(src, dtype=torch.bool)
        for name in TEXTURED:
            self.textured |= src == SOURCES.index(name)
        self.W = self.rgb.shape[2]

    def backproject(self, idx, dep, flip=None):
        """Per-pixel 3D position in the camera frame (x right, y down, z forward; metres) from z-depth and the
        intrinsics: X = (u + 0.5 - cx) Z / fx, Y = (v + 0.5 - cy) Z / fy. Invalid depth (sky) -> 0.
        A horizontally flipped image is a mirrored scene, so its X is negated. Scaled like the depth channel."""
        B, _, H, W = dep.shape
        K = self.K[idx]
        fx, fy, cx, cy = (K[:, 0, 0].view(B, 1, 1, 1), K[:, 1, 1].view(B, 1, 1, 1),
                          K[:, 0, 2].view(B, 1, 1, 1), K[:, 1, 2].view(B, 1, 1, 1))
        u = torch.arange(W, device=self.dev, dtype=torch.float32).view(1, 1, 1, W) + 0.5
        v = torch.arange(H, device=self.dev, dtype=torch.float32).view(1, 1, H, 1) + 0.5
        if flip is not None:                                   # dep is already flipped: un-flip the pixel grid
            u = torch.where(flip.view(B, 1, 1, 1), W - u, u)
        Z = dep
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        if flip is not None:
            X = torch.where(flip.view(B, 1, 1, 1), -X, X)
        valid = (Z > 0).float()
        return torch.cat([X / 0.6, Y / 0.6, (Z - 1.2) / 0.6 * valid + (-2.0) * (1 - valid)], 1)

    def batch(self, idx, augment=False, w_static=0.2, weighting="pixel", hh_weight=1.0, min_px=20):
        idx = torch.as_tensor(idx, device=self.dev)
        rgb = self.rgb[idx].permute(0, 3, 1, 2).float() / 255.0
        dep = self.depth[idx].float().unsqueeze(1)
        inst = self.inst[idx].long()
        if augment:
            B = len(idx)
            flip = torch.rand(B, device=self.dev) < 0.5
            rgb = torch.where(flip.view(B, 1, 1, 1), rgb.flip(-1), rgb)
            dep = torch.where(flip.view(B, 1, 1, 1), dep.flip(-1), dep)
            inst = torch.where(flip.view(B, 1, 1), inst.flip(-1), inst)
            gain = torch.empty(B, 1, 1, 1, device=self.dev).uniform_(0.75, 1.25)
            bias = torch.empty(B, 1, 1, 1, device=self.dev).uniform_(-0.08, 0.08)
            tint = torch.empty(B, 3, 1, 1, device=self.dev).uniform_(0.92, 1.08)      # light colour
            rgb = (rgb * gain * tint + bias).clamp(0, 1)
            if self.jitter:
                gid0 = (self.off[idx].view(-1, 1, 1) + inst - 1).clamp(min=0)
                rgb = color_jitter(rgb, inst, gid0, self.textured.float())
            dep = torch.where(dep > 0, dep + 0.005 * torch.randn_like(dep), dep)
        x = (rgb - MEAN.to(self.dev)) / STD.to(self.dev)
        if self.input_mode == "xyz":
            x = torch.cat([x, self.backproject(idx, dep, flip if augment else None)], 1)
        elif self.use_depth:
            x = torch.cat([x, (dep - 1.2) / 0.6], 1)
        gid = (self.off[idx].view(-1, 1, 1) + inst - 1).clamp(min=0)
        inst = torch.where((inst > 0) & self.ignore[gid], torch.full_like(inst, -1), inst)
        isobj = inst > 0
        lo = torch.where(isobj, self.lo[gid], torch.zeros_like(gid, dtype=torch.float32))
        hi = torch.where(isobj, self.hi[gid], torch.zeros_like(gid, dtype=torch.float32))
        kind = torch.where(isobj, self.kind[gid].long(), torch.full_like(inst, 2))
        cls = torch.where(isobj, self.cls[gid].long(), torch.full_like(inst, 9))
        if weighting == "object":
            # every visible object in an image gets the same total weight (household x hh_weight), whatever its
            # size; floor + walls together count as w_static of one object; sky is ignored
            B = inst.shape[0]
            K = int(inst.max().item()) + 2
            key = torch.arange(B, device=self.dev).view(B, 1, 1) * K + (inst + 1)
            n = torch.bincount(key.flatten(), minlength=B * K)[key].float().clamp(min=min_px)
            role = torch.where(isobj, self.role[gid].long(), torch.zeros_like(inst))
            mult = torch.where(isobj, torch.where(role == 0, hh_weight, 1.0), torch.full_like(n, w_static))
            w = (inst >= 0).float() * mult / n
        else:
            w = (inst >= 0).float() * torch.where(isobj, 1.0, w_static)
        out = dict(lo=lo, hi=hi, kind=kind, cls=cls, inst=inst, w=w)
        if self.target == "both":
            z = torch.zeros_like(gid, dtype=torch.float32)
            out.update(mlo=torch.where(isobj, self.mlo[gid], z), mhi=torch.where(isobj, self.mhi[gid], z),
                       mkind=torch.where(isobj, self.mkind[gid].long(), torch.full_like(inst, 2)))
        return x, out


def split(seeds):
    s = np.asarray(seeds)
    va = np.nonzero((s >= VAL[0]) & (s < VAL[1]))[0]
    te = np.nonzero((s >= TEST[0]) & (s < TEST[1]))[0]
    tr = np.nonzero((s < VAL[0]) | (s >= TEST[1]))[0]
    return tr, va, te


@torch.no_grad()
def evaluate(model, data, D, idx, w_static, bs=48, max_pix=2_000_000, rng_seed=0, head="lognormal"):
    model.eval()
    tot, n = 0.0, 0
    keep = {k: [] for k in ("med", "true_mid", "kind", "cls", "p10", "pnever", "isobj", "src", "held", "role",
                            "route", "true_route", "mode")}
    rng = np.random.default_rng(rng_seed)
    src_all, held_all = torch.from_numpy(D["obj_source"]).to(data.dev), torch.from_numpy(D["obj_heldout"]).to(data.dev)
    role_all = torch.from_numpy(D["obj_role"]).to(data.dev)
    mode_all = torch.from_numpy(motion_proxy(D)).to(data.dev)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x, t = data.batch(b, w_static=w_static)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        out = out.float()
        loss = heads.interval_loss(out, t["lo"], t["hi"], t["kind"], t["w"] * (t["inst"] > 0), head)
        if head in heads.EXPERT_HEADS:
            route, true_route = heads.expert_params(out, head)[1].argmax(1), heads.label_range(t["lo"], t["hi"], t["kind"])
        else:
            route = true_route = torch.zeros_like(t["kind"])
        tot += loss.item() * len(b); n += len(b)
        a = heads.never_logit(out, head)
        med = torch.from_numpy(heads.quantile_force(out, 0.5, head)).to(data.dev)
        P10 = heads.cdf9(out, head)[:, 4]
        valid = t["inst"] >= 0
        gid = (data.off[torch.as_tensor(b, device=data.dev)].view(-1, 1, 1) + t["inst"] - 1).clamp(min=0)
        sel = valid.flatten().nonzero().squeeze(1)
        if len(sel) > max_pix // max(1, len(idx) // bs):
            sel = sel[torch.as_tensor(rng.choice(len(sel), max_pix // max(1, len(idx) // bs), replace=False),
                                      device=data.dev)]
        f = lambda v: v.flatten()[sel].cpu().numpy()
        mid = torch.where(torch.isfinite(t["lo"]), (t["lo"] + t["hi"]) / 2, t["hi"])   # log middle of the interval
        keep["med"].append(f(med)); keep["true_mid"].append(f(mid)); keep["kind"].append(f(t["kind"]))
        keep["cls"].append(f(t["cls"])); keep["p10"].append(f(P10)); keep["pnever"].append(f(torch.sigmoid(a)))
        keep["isobj"].append(f(t["inst"] > 0)); keep["src"].append(f(src_all[gid])); keep["held"].append(f(held_all[gid])); keep["role"].append(f(role_all[gid]))
        keep["route"].append(f(route)); keep["true_route"].append(f(true_route)); keep["mode"].append(f(mode_all[gid]))
    K = {k: np.concatenate(v) for k, v in keep.items()}
    res = dict(nll=tot / max(n, 1))
    obj = K["isobj"]
    res["fixed_auroc"] = auroc(~obj, K["pnever"])

    def group(m):
        r = {}
        mv = m & (K["kind"] == 0)
        if mv.sum() > 0:
            pred = np.log(np.where(np.isfinite(K["med"][mv]), K["med"][mv], 1e4))
            e = np.abs(pred - K["true_mid"][mv]) / np.log(2)
            r.update(n_pix=int(mv.sum()), med_err_doublings=float(np.median(e)), within_x2=float(np.mean(e <= 1)),
                     within_x1_5=float(np.mean(e <= np.log2(1.5))))
        pb = np.where(np.isfinite(K["med"][m]), np.searchsorted(LEVELS, np.minimum(K["med"][m], 200) - 1e-6), 9)
        r["bin_within1"] = float(np.mean(np.abs(pb - K["cls"][m]) <= 1))
        r["auroc@10N"] = auroc(K["cls"][m] <= 4, K["p10"][m])
        if head in heads.EXPERT_HEADS and (m & (K["kind"] != 2)).any():
            mf = m & (K["kind"] != 2)
            if head == "experts":                       # fixed ranges: does the top expert match the label's range?
                r["router_acc"] = float(np.mean(K["route"][mf] == K["true_route"][mf]))
            mm = m & (K["kind"] == 0)                   # what each expert ended up handling (top expert per pixel)
            r["expert_share"] = [float(np.mean(K["route"][mf] == k)) for k in range(heads.K_EXPERTS)]
            r["expert_true_median_N"] = [float(np.exp(np.median(K["true_mid"][mm & (K["route"] == k)])))
                                         if (mm & (K["route"] == k)).any() else None for k in range(heads.K_EXPERTS)]
        return r
    res["objects"] = group(obj)
    from force_net.data import ROLES, SOURCES
    hh = obj & (K["role"] == 0)
    res["household"] = group(hh)
    res["furniture"] = group(obj & (K["role"] > 0))
    for i, s_ in enumerate(SOURCES):
        if (hh & (K["src"] == i)).any():
            res[f"household_{s_}"] = group(hh & (K["src"] == i))
    res["heldout_assets"] = group(hh & K["held"])
    res["seen_assets"] = group(hh & ~K["held"])
    # appearance: photo-textured scans/models (ABO, YCB, ASOS) vs HILO (painted white when scanned; flat colour
    # assigned by us), for all household objects and for the held-out ones
    painted = K["src"] == SOURCES.index("hilo")
    textured = np.isin(K["src"], [SOURCES.index(s_) for s_ in ("abo", "ycb", "asos")])
    for name, m in (("textured", textured), ("painted", painted)):
        res[f"household_{name}"] = group(hh & m)
        res[f"heldout_{name}"] = group(hh & K["held"] & m)
    # motion (proxy, see motion_proxy): moved well below mu m g (must have tipped / rolled) vs near or above it
    if (K["mode"] >= 0).any():
        res["household_tiproll"] = group(hh & (K["mode"] == 0))
        res["household_slide"] = group(hh & (K["mode"] == 1))
        res["heldout_tiproll"] = group(hh & K["held"] & (K["mode"] == 0))
        res["heldout_slide"] = group(hh & K["held"] & (K["mode"] == 1))
    return res


TIP_BELOW, SLIDE_ABOVE = 0.5, 0.75


def motion_proxy(D):
    """Per object: 0 = tipped or rolled (proxy), 1 = slid (proxy), 2 = in between, -1 = unknown (no friction in the
    cache, or not moved inside 0.02-200 N). Sliding needs at least mu m g, so an object whose label force is below
    TIP_BELOW x mu m g must have tipped or rolled; one at or above SLIDE_ABOVE x mu m g most likely slid (or tipped at
    about the same force). The gap allows for the label interval and for soft-contact creep, which lowers some
    sliding labels. The simulator does not record the motion itself (planned for the next data generation)."""
    n = len(D["obj_kind"])
    if "obj_motion" in D:                                # true motion (force_data.tag_motion): slide vs tip/roll/fall
        m = np.asarray(D["obj_motion"])
        return np.where(m < 0, -1, np.where(m == 0, 1, 0)).astype(np.int8)
    if "obj_friction" not in D:
        return np.full(n, -1, np.int8)
    lo, hi = np.asarray(D["obj_log_lo"]), np.asarray(D["obj_log_hi"])
    with np.errstate(invalid="ignore"):
        r = np.exp((lo + hi) / 2) / (np.asarray(D["obj_friction"]) * np.asarray(D["obj_mass"]) * 9.81)
    mode = np.where(r < TIP_BELOW, 0, np.where(r >= SLIDE_ABOVE, 1, 2)).astype(np.int8)
    return np.where((np.asarray(D["obj_kind"]) == 0) & np.isfinite(lo) & np.isfinite(r), mode, -1).astype(np.int8)


def save_viz(model, data, D, idx, path, n=6, head="lognormal"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    model.eval()
    b = idx[np.linspace(0, len(idx) - 1, n).astype(int)]
    x, t = data.batch(b)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x).float()
    med = heads.quantile_force(out, 0.5, head)
    pn = torch.sigmoid(heads.never_logit(out, head)).cpu().numpy()
    true = torch.where(t["kind"] == 0, torch.exp(torch.where(torch.isfinite(t["lo"]), (t["lo"] + t["hi"]) / 2, t["hi"])),
                       torch.full_like(t["lo"], float("nan"))).cpu().numpy()
    sky = (t["inst"] < 0).cpu().numpy()
    cm = matplotlib.colormaps["viridis"].copy(); cm.set_bad("0.25")
    fig, ax = plt.subplots(n, 4, figsize=(14, 3.4 * n), squeeze=False)
    for r in range(n):
        ax[r, 0].imshow(np.asarray(D["rgb"][b[r]])); ax[r, 0].set_title(f"room {D['seed'][b[r]]} view {D['view'][b[r]]}")
        for j, (img, ttl) in enumerate(((true[r], "true force (N)"), (med[r], "predicted median force (N)")), 1):
            ax[r, j].imshow(np.ma.masked_where(sky[r], np.ma.masked_invalid(img)), cmap=cm, norm=LogNorm(0.02, 200))
            ax[r, j].set_title(ttl)
        ax[r, 3].imshow(np.ma.masked_where(sky[r], pn[r]), cmap="gray_r", vmin=0, vmax=1); ax[r, 3].set_title("p_never")
        for a_ in ax[r]:
            a_.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=65); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/room_v3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--w-static", type=float, default=0.5,
                    help="pixel weighting: weight of a floor/wall pixel; object weighting: weight of all floor+walls")
    ap.add_argument("--weighting", choices=("object", "pixel"), default="object",
                    help="object: each visible object counts equally (default); pixel: every pixel counts equally")
    ap.add_argument("--household-weight", type=float, default=2.0, help="extra weight on household objects")
    ap.add_argument("--select", choices=("household_err", "nll"), default="household_err",
                    help="checkpoint selection: household median error (default) or validation NLL")
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--init", default="imagenet",
                    help="imagenet (= the backbone's pretrained weights, ImageNet for resnet34, DINOv2 for dinov2_*), "
                         "or a checkpoint (.pt) to start from")
    ap.add_argument("--backbone", default="dinov2_vits14",
                    choices=("resnet34", "dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "resnet50", "convnext_tiny",
                             "siglip2_b16"),
                    help="dinov2_vits14 (default since run 06); resnet34: ResNet-34 U-Net (runs 01-05); dinov2_*: DINOv2 ViT encoder + DPT decoder + full-res conv branch; resnet50 / convnext_tiny / siglip2_b16: the same decoder on that encoder (model.EncDPT, backbone ablation)")
    ap.add_argument("--vit-res", type=int, default=448, help="dinov2: RGB is resized to this (multiple of 14)")
    ap.add_argument("--freeze-backbone", action="store_true", help="dinov2: keep the ViT fixed, train the decoder only")
    ap.add_argument("--backbone-lr", type=float, default=2e-5, help="dinov2: learning rate of the ViT when fine-tuned")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--input", choices=("depth", "xyz"), default="depth",
                    help="depth: RGB + depth (4 ch); xyz: RGB + per-pixel 3D position from depth and the camera "
                         "intrinsics (6 ch; needs cache_v2/K.npy, see data_v2 --add-k)")
    ap.add_argument("--head", choices=("lognormal", "experts", "experts_free"), default="lognormal",
                    help="lognormal: one log-normal per pixel; experts: learned router (mixture) over experts confined "
                         "to <1 N, 1-10 N, >10 N; experts_free: same mixture, experts unconstrained (see heads.py)")
    ap.add_argument("--ignore-creep", action="store_true",
                    help="leave objects flagged as soft-contact creep (obj_creep.npy) out of the loss and the metrics")
    ap.add_argument("--target", choices=("force", "mass", "both"), default="force",
                    help="force: the force-to-move label (default); mass: predict each object's mass in kg instead "
                         "(same model / head / loss; metrics then in kg; baselines.force.ours_mass); both: one "
                         "network, a force head and a mass head, loss = force + --mass-weight x mass (model.TwoTask; "
                         "metrics and checkpoint selection on force)")
    ap.add_argument("--mass-weight", type=float, default=1.0, help="--target both: weight of the mass loss")
    ap.add_argument("--color-jitter", action="store_true",
                    help="mild appearance augmentation (room_v4 runs): per-object hue rotation (textured objects, "
                         "+-36 deg), saturation x0.8-1.2, sometimes light blur and pixel noise; see color_jitter")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop early")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    dev = torch.device("cuda")
    t0 = time.time()
    D = load(a.data)
    tr, va, te = split(D["seed"])
    print(f"{len(D['seed'])} samples ({len(np.unique(D['seed']))} rooms); split {len(tr)}/{len(va)}/{len(te)}", flush=True)
    data = GPUDataV2(D, dev, use_depth=not a.no_depth, input_mode=a.input, ignore_creep=a.ignore_creep,
                     jitter=a.color_jitter, target=a.target)
    print(f"on GPU in {time.time() - t0:.0f}s", flush=True)
    in_ch = 3 if a.no_depth else (6 if a.input == "xyz" else 4)
    both = a.target == "both"
    model = build_model_for(vars(a), in_ch, heads.n_out(a.head), pretrained=(a.init == "imagenet"))
    if a.init != "imagenet":
        print("init from", a.init, load_partial(model, torch.load(a.init, map_location="cpu")), flush=True)
    else:
        heads.init_head(model, a.head)
        if both:
            heads.init_head(model, a.head, offset=heads.n_out(a.head))
    model = model.to(dev).to(memory_format=torch.channels_last)
    if hasattr(model, "vit_params"):                # pretrained encoder at a small learning rate (or frozen), decoder at --lr
        vit = {id(q) for q in model.vit_params()}
        groups = [dict(params=[q for q in model.parameters() if id(q) not in vit], lr=a.lr)]
        if not a.freeze_backbone:
            groups.append(dict(params=model.vit_params(), lr=a.backbone_lr))
    else:
        groups = [dict(params=list(model.parameters()), lr=a.lr)]
    n_train = sum(q.numel() for g in groups for q in g["params"])
    print(f"model {a.backbone}: {sum(q.numel() for q in model.parameters()) / 1e6:.1f}M parameters, "
          f"{n_train / 1e6:.1f}M trained", flush=True)
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd)
    spe = math.ceil(len(tr) / a.bs)
    total = spe * a.epochs if not a.max_steps else a.max_steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    best, step, log = float("inf"), 0, open(out / "log.jsonl", "w")
    va_sub = va[np.random.default_rng(1).permutation(len(va))[:600]]       # fixed subset for per-epoch validation
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(tr)
        tl, nb = 0.0, 0
        for i in range(0, len(perm), a.bs):
            x, t = data.batch(perm[i:i + a.bs], augment=True, w_static=a.w_static, weighting=a.weighting,
                              hh_weight=a.household_weight)
            xc = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o, om = model.forward_both(xc) if both else (model(xc), None)
            loss = heads.interval_loss(o.float(), t["lo"], t["hi"], t["kind"], t["w"], a.head)
            if both:
                loss = loss + a.mass_weight * heads.interval_loss(om.float(), t["mlo"], t["mhi"], t["mkind"], t["w"], a.head)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step(); step += 1
            tl += loss.item(); nb += 1
            if a.max_steps and step >= a.max_steps:
                break
        rec = dict(epoch=ep, step=step, train_loss=tl / max(nb, 1), time=time.time() - t0)
        if (ep + 1) % a.val_every == 0 or ep == a.epochs - 1 or a.max_steps:
            vr = evaluate(model, data, D, va_sub, a.w_static, head=a.head)
            rec.update(val_nll=vr["nll"], val_med_err=vr["objects"].get("med_err_doublings"),
                       val_within_x2=vr["objects"].get("within_x2"), val_fixed_auroc=vr["fixed_auroc"],
                       val_hh_err=vr["household"].get("med_err_doublings"), val_hh_within_x2=vr["household"].get("within_x2"),
                       val_hh_router_acc=vr["household"].get("router_acc"),
                       val_furn_err=vr["furniture"].get("med_err_doublings"))
            score = vr["household"].get("med_err_doublings", float("inf")) if a.select == "household_err" else vr["nll"]
            if score < best:
                best = score
                torch.save(model.state_dict(), out / "best.pt")
                rec["saved"] = True
            torch.save(model.state_dict(), out / "last.pt")
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    for name, idx in (("val", va), ("test", te)):
        res = evaluate(model, data, D, idx, a.w_static, head=a.head)
        (out / f"metrics_{name}.json").write_text(json.dumps(res, indent=1))
        print(name, json.dumps(res), flush=True)
    save_viz(model, data, D, te, out / "test_viz.png", head=a.head)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

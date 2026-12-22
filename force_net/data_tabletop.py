"""Pack scene npz files into one cached array file for training (view 0 only).

Per pixel:
  cls  int8: index k of the smallest force level that moves the pixel's object (0..8, levels 0.5..200 N),
             9 = never (static, anchored, or >200 N), -1 = sky/ignore
  isobj bool: pixel on a clutter object (inst > 0)
Per probe (32x32 grid at stride 8):
  probe_uv (P,2) and probe_lab (P,2) int8: moved at [5 N, 20 N] in any of the 5 directions
  (COM displacement > 2 cm or rotation > 15 deg), -1 = sky/ignore
Per object (flattened across scenes, with scene index): fmin_h, material, shape, hollow, anchored, mass, n_pix
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np

LEVELS = np.array([0.5, 1, 2, 5, 10, 20, 50, 100, 200], dtype=np.float32)


def pixel_class(inst, fmin_h, is_free):
    lut = np.full(len(fmin_h) + 2, 9, np.int8)          # index inst+1
    lut[0] = -1                                          # sky
    for k, (f, free) in enumerate(zip(fmin_h, is_free)):
        if free and np.isfinite(f):
            lut[k + 2] = int(np.searchsorted(LEVELS, f))  # exact level match
    return lut[inst.astype(int) + 1]


def build_cache(data_dir: str, cache_path: str):
    files = sorted(glob.glob(f"{data_dir}/scene_*.npz"))
    z0 = np.load(files[0])
    lc = json.loads(str(z0["label_cfg_json"]))
    assert np.allclose(lc["obj_levels"], LEVELS), lc["obj_levels"]
    dthr, rthr = lc["disp_thresh"], lc["rot_thresh"]
    S, (H, W) = len(files), z0["inst"].shape[1:]
    P = z0["probe_uv"].shape[1]
    rgb = np.zeros((S, H, W, 3), np.uint8)
    depth = np.zeros((S, H, W), np.float16)
    inst = np.zeros((S, H, W), np.int16)
    cls = np.zeros((S, H, W), np.int8)
    puv = np.zeros((S, P, 2), np.int16)
    plab = np.zeros((S, P, 2), np.int8)
    pisobj = np.zeros((S, P), bool)
    seeds = np.zeros(S, np.int64)
    objs = {k: [] for k in ("scene", "fmin_h", "material", "shape", "hollow", "anchored", "mass", "n_pix")}
    for i, f in enumerate(files):
        z = np.load(f)
        seeds[i] = int(Path(f).stem.split("_")[1])
        rgb[i], inst[i] = z["rgb"][0], z["inst"][0]
        d = z["depth"][0].copy()
        d[z["inst"][0] < 0] = 0.0
        depth[i] = np.clip(d, 0, 6)
        free = z["obj_is_free"]
        fh = z["obj_fmin"][:, :4].min(1)
        cls[i] = pixel_class(z["inst"][0], fh, free)
        puv[i] = z["probe_uv"][0]
        pi = z["probe_inst"][0]
        moved = (z["probe_disp"][0] > dthr) | (z["probe_rot"][0] > rthr)          # (P, D, L)
        lab = np.nanmax(np.where(np.isnan(z["probe_disp"][0]), 0, moved), axis=1)  # any direction
        lab = lab.astype(np.int8)
        lab[pi < 0] = -1
        plab[i] = lab
        pisobj[i] = pi > 0
        npix = np.bincount(z["inst"][0].ravel().astype(int) + 1, minlength=len(free) + 2)[2:]
        n = len(free)
        objs["scene"].append(np.full(n, i)); objs["fmin_h"].append(np.where(free, fh, np.inf))
        objs["material"].append(z["obj_material"]); objs["shape"].append(z["obj_shape"])
        objs["hollow"].append(z["obj_hollow"]); objs["anchored"].append(~free)
        objs["mass"].append(z["obj_mass"]); objs["n_pix"].append(npix)
    objs = {f"obj_{k}": np.concatenate(v) for k, v in objs.items()}
    tmp = cache_path + ".tmp.npz"
    np.savez(tmp, rgb=rgb, depth=depth, inst=inst, cls=cls, probe_uv=puv, probe_lab=plab,
             probe_isobj=pisobj, seeds=seeds, **objs)
    os.replace(tmp, cache_path)


def load_cache(data_dir: str):
    n = len(glob.glob(f"{data_dir}/scene_*.npz"))
    cache = str(Path(data_dir) / f"train_cache_n{n}.npz")      # rebuilt whenever the scene count changes
    if not os.path.exists(cache):
        print("building cache", cache, flush=True)
        build_cache(data_dir, cache)
    z = np.load(cache)
    return {k: z[k] for k in z.files}


VAL_SEEDS, TEST_SEEDS = (1600, 1800), (1800, 2000)   # fixed so results stay comparable as data grows


def split_indices(seeds, max_train=0):
    """val = seeds 1600-1799, test = 1800-1999, train = every other seed (optionally the first max_train)."""
    va = np.nonzero((seeds >= VAL_SEEDS[0]) & (seeds < VAL_SEEDS[1]))[0]
    te = np.nonzero((seeds >= TEST_SEEDS[0]) & (seeds < TEST_SEEDS[1]))[0]
    tr = np.nonzero((seeds < VAL_SEEDS[0]) | (seeds >= TEST_SEEDS[1]))[0]
    tr = tr[np.argsort(seeds[tr])]
    if max_train:
        tr = tr[:max_train]
    return tr, va, te

"""Unpack the reach_v1 scenes into one training cache, used by both the force retraining and the access network.

    python -m reach_data.cache            # all 3,000 scenes -> data/reach_v1/cache (about 11 GB)
    python -m reach_data.cache --smoke    # 30 scenes -> data/reach_v1/cache_smoke

Per view: rgb, depth (0 = nothing there), inst (k+1 = object k, 0 = floor / walls, -1 = sky, or an object that was knocked over
while the scene settled), K, T_wc (camera pose), scene (row in the scene table), off (first object of the scene in the object table),
usable (at least 1 % object pixels, as for the old rooms). Per scene: level, seed, split. Per object: the force labels of data_rooms."""
import argparse, json, shutil, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
M = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(M)); sys.dont_write_bytecode = True
OUT = M / "data/reach_v1"; LEVELS = ("low", "medium", "high"); SPLITS = ("train", "val", "test")
split_of = lambda s: 0 if s < 800 else 1 if s < 900 else 2
SMOKE = [(lv, s) for lv in LEVELS for s in [*range(8), 800, 900]]
OBJ = ("log_lo", "log_hi", "kind", "cls", "source", "heldout", "mass", "role", "friction", "motion", "creep")


class Files(dict):
    files = property(lambda self: list(self))


def scenes(smoke):
    return SMOKE if smoke else [(lv, s) for lv in LEVELS for s in range(1000)]


def one(a):
    (lv, s), row, n0, out = a
    from force_net.data import _object_labels
    z = Files(np.load(OUT / lv / f"scene_{s:07d}.npz")); z.update(np.load(OUT / lv / f"force_{s:07d}.npz")); sp = json.loads(str(z["spec_json"])); n = len(z["rgb"])
    I = z["inst"].copy(); d = np.where(I < 0, 0, np.clip(z["depth"].astype(np.float32), 0, 6)); gone = np.flatnonzero(z["obj_moved"]) + 1; I[np.isin(I, gone)] = -1
    for k, v in dict(rgb=z["rgb"], depth=d.astype(np.float16), inst=I, K=z["K"], T_wc=z["T_wc"]).items():
        m = np.load(f"{out}/{k}.npy", mmap_mode="r+"); m[n0:n0 + n] = v; m.flush()
    L = _object_labels(z, sp); L.update(friction=np.array([o.get("friction", np.nan) for o in sp["objects"]], np.float32), motion=z["obj_motion"], creep=z["obj_creep"])
    return row, L, (I > 0).reshape(n, -1).mean(1) >= .01


def build(smoke=False, workers=12):
    out = OUT / ("cache_smoke" if smoke else "cache")
    if (out / "done.json").exists():
        return out
    S = scenes(smoke); miss = [x for x in S if not all((OUT / x[0] / f"{k}_{x[1]:07d}.npz").exists() for k in ("scene", "force"))]
    if miss: raise SystemExit(f"{len(miss)} scenes have no images or forces, e.g. {miss[:3]}")
    n = [8 if split_of(s) < 2 else 6 for _, s in S]; N = sum(n); first = np.cumsum([0, *n])[:-1]; need = N * 460e3
    if shutil.disk_usage(OUT).free < need + 5e9: raise SystemExit(f"not enough disk space: the cache needs {need / 1e9:.0f} GB")
    out.mkdir(exist_ok=True); t0 = time.time(); print(f"cache: {len(S)} scenes, {N} views, {need / 1e9:.1f} GB", flush=True)
    for k, sh, dt in (("rgb", (256, 256, 3), np.uint8), ("depth", (256, 256), np.float16), ("inst", (256, 256), np.int16), ("K", (3, 3), np.float32), ("T_wc", (4, 4), np.float32)):
        np.lib.format.open_memmap(out / f"{k}.npy", "w+", dt, (N, *sh)).flush()
    R = [None] * len(S)
    with get_context("spawn").Pool(workers) as p:
        for k, (row, L, us) in enumerate(p.imap_unordered(one, [(s, i, int(first[i]), str(out)) for i, s in enumerate(S)], chunksize=4)):
            R[row] = (L, us)
            if (k + 1) % 500 == 0: print(f"  {k + 1}/{len(S)} scenes, {time.time() - t0:.0f} s", flush=True)
    off = np.cumsum([0, *(len(r[0]["mass"]) for r in R)])
    np.savez(out / "table.npz", level=np.array([LEVELS.index(lv) for lv, _ in S]), seed=np.array([s for _, s in S]), split=np.array([split_of(s) for _, s in S]), scene_off=off[:-1],
             scene=np.repeat(np.arange(len(S)), n), view=np.concatenate([np.arange(k) for k in n]), usable=np.concatenate([r[1] for r in R]), **{f"obj_{k}": np.concatenate([r[0][k] for r in R]) for k in OBJ})
    (out / "done.json").write_text(json.dumps(dict(scenes=len(S), views=N, objects=int(off[-1])))); print(f"cache ready in {time.time() - t0:.0f} s", flush=True); return out


def load(smoke=False):
    out = build(smoke); D = {k: np.load(out / f"{k}.npy", mmap_mode="r") for k in ("rgb", "depth", "inst")}; D.update(K=np.load(out / "K.npy"), T_wc=np.load(out / "T_wc.npy")); D.update(np.load(out / "table.npz")); return D


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); build(ap.parse_args().smoke)

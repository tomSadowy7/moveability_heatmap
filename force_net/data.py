"""Training cache for room_v2: every usable view of every room, with interval force labels.

    python -m force_net.data data/room_v2          # -> data/room_v2/cache_v2/*.npy (memory-mapped)

Samples are (room, view) pairs; views where less than MIN_OBJ_FRAC of the pixels are objects are skipped.
Per sample (N = samples): rgb (N,H,W,3) u8, depth (N,H,W) f16 (sky 0, clipped to 6 m), inst (N,H,W) i16
(-1 sky, 0 static, k+1 object k), seed (N), view (N), obj_off (N) = offset of the room's objects in the object table.
Per object (M = objects over all rooms), the label for the easiest horizontal push:
  log_lo, log_hi (f32)  the force interval (lo, hi] in log N. Bisect labels: lo = min over directions of the lower
                        bounds, hi = min of the upper bounds. "Moved at the lowest force tried" has lo = 0 (-inf).
  kind (i8)             0 = moved inside the interval, 1 = heavy (free but did not move at the largest force),
                        2 = fixed (anchored); static furniture pixels are always "fixed".
  cls (i8)              9-level bin of hi (as in the tabletop cache) for metrics shared with the old models.
  source (i8)           index into SOURCES (abo, ycb, asos, hilo, gso); len(SOURCES) = primitive
  role (i8)             index into ROLES (household, small_furniture, furniture)
  heldout (bool)        asset is in the test split (never appears in training rooms)
  mass (f32)
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from force_net.data_tabletop import LEVELS

MIN_OBJ_FRAC = 0.01
CACHE = "cache_v2"
FIELDS_SAMPLE = ("rgb", "depth", "inst", "seed", "view", "obj_off")
FIELDS_OBJ = ("log_lo", "log_hi", "kind", "cls", "source", "heldout", "mass", "role")
SOURCES = ("abo", "ycb", "asos", "hilo", "gso")      # obj_source codes; len(SOURCES) = primitive / other
ROLES = ("household", "small_furniture", "furniture")
MOTION_FIELDS = ("motion", "creep", "support_tilt")     # per object, when the rooms record them (room_v4)


def _object_labels(z, spec):
    hi4 = z["obj_fmin"][:, :4]
    lo4 = z["obj_fmin_lo"][:, :4] if "obj_fmin_lo" in z.files else None
    free = z["obj_is_free"]
    hi = hi4.min(1)
    if lo4 is None:                                     # 9-level labels: the interval is (previous level, level]
        k = np.searchsorted(LEVELS, np.minimum(hi, LEVELS[-1]))
        lo = np.where(k > 0, LEVELS[np.maximum(k - 1, 0)], 0.0)
    else:
        lo = lo4.min(1)
    kind = np.where(~free, 2, np.where(np.isinf(hi), 1, 0)).astype(np.int8)
    with np.errstate(divide="ignore"):
        log_lo = np.where(lo > 0, np.log(np.maximum(lo, 1e-30)), -np.inf).astype(np.float32)
    log_hi = np.where(np.isfinite(hi), np.log(np.where(np.isfinite(hi), hi, 1.0)), np.inf).astype(np.float32)
    cls = np.where(kind == 0, np.searchsorted(LEVELS, np.minimum(hi, LEVELS[-1]) - 1e-6), 9).astype(np.int8)
    src, held, role = [], [], []
    from asset_curation.library import _by_name
    for o in spec["objects"]:
        a = _by_name().get(o.get("asset", "")) if o.get("shape") == "mesh" else None
        src.append(SOURCES.index(a["source"]) if a is not None and a.get("source") in SOURCES else len(SOURCES))
        held.append(bool(a is not None and a.get("split") == "test"))
        role.append(ROLES.index(o["role"]) if o.get("role") in ROLES else 0)
    return dict(log_lo=log_lo, log_hi=log_hi, kind=kind, cls=cls, source=np.array(src, np.int8),
                heldout=np.array(held, bool), mass=z["obj_mass"].astype(np.float32), role=np.array(role, np.int8))


def build(data_dir: str):
    files = sorted(glob.glob(f"{data_dir}/scene_*.npz"))
    out = Path(data_dir) / CACHE
    out.mkdir(exist_ok=True)
    # pass 1: which views to keep
    keep, n_obj, H = [], 0, None
    for f in files:
        z = np.load(f)
        if "inst" not in z.files:
            raise RuntimeError(f"{f} has no images (trimmed by force_data.trim_rooms after its cache was built): "
                               f"re-render it, or use the existing cache")
        inst = z["inst"]
        H = inst.shape[1:]
        frac = (inst > 0).reshape(len(inst), -1).mean(1)
        keep.append(np.nonzero(frac >= MIN_OBJ_FRAC)[0])
        n_obj += len(z["obj_mass"])
    N = int(sum(len(k) for k in keep))
    print(f"{len(files)} rooms, {N} usable views (of {sum(np.load(f)['inst'].shape[0] for f in files[:1]) * len(files)} "
          f"nominal), {n_obj} objects", flush=True)
    mm = lambda name, shape, dt: np.lib.format.open_memmap(out / f"{name}.npy", "w+", dt, shape)
    rgb, depth, inst_a = mm("rgb", (N, *H, 3), np.uint8), mm("depth", (N, *H), np.float16), mm("inst", (N, *H), np.int16)
    seed, view, off = np.zeros(N, np.int64), np.zeros(N, np.int16), np.zeros(N, np.int64)
    K = np.zeros((N, 3, 3), np.float32)
    objs = {k: [] for k in FIELDS_OBJ}
    extra = {k: [] for k in ("friction",) + MOTION_FIELDS}
    i = o = 0
    for f, kv in zip(files, keep):
        z = np.load(f)
        spec = json.loads(str(z["spec_json"]))
        s = int(Path(f).stem.split("_")[1])
        lab = _object_labels(z, spec)
        for k in FIELDS_OBJ:
            objs[k].append(lab[k])
        extra["friction"].append(np.array([ob.get("friction", np.nan) for ob in spec["objects"]], np.float32))
        for k in MOTION_FIELDS:                         # room_v4 stores them per room (generate.py)
            extra[k].append(z[f"obj_{k}"] if f"obj_{k}" in z.files else None)
        R, D, I = z["rgb"], z["depth"], z["inst"]
        for v in kv:
            rgb[i], inst_a[i] = R[v], I[v]
            d = D[v].copy()
            d[I[v] < 0] = 0.0
            depth[i] = np.clip(d, 0, 6)
            seed[i], view[i], off[i] = s, v, o
            K[i] = z["K"][v]
            i += 1
        o += len(lab["mass"])
    for name, arr in (("seed", seed), ("view", view), ("obj_off", off)):
        np.save(out / f"{name}.npy", arr)
    for k in FIELDS_OBJ:
        np.save(out / f"obj_{k}.npy", np.concatenate(objs[k]))
    np.save(out / "K.npy", K)
    np.save(out / "obj_friction.npy", np.concatenate(extra["friction"]))
    for k in MOTION_FIELDS:
        if all(a is not None for a in extra[k]):
            np.save(out / f"obj_{k}.npy", np.concatenate(extra[k]))
    rgb.flush(); depth.flush(); inst_a.flush()
    (out / "meta.json").write_text(json.dumps(dict(n_rooms=len(files), n_samples=N, n_objects=o)))
    print(f"wrote {out}: {N} samples, {o} objects", flush=True)


def load(data_dir: str):
    """Memory-mapped cache (built on first use, or rebuilt when the room count changes)."""
    out = Path(data_dir) / CACHE
    n_rooms = len(glob.glob(f"{data_dir}/scene_*.npz"))
    meta = out / "meta.json"
    # build on first use, or rebuild when rooms were added; a cache shared on its own (no scene files) is used as is
    if not meta.exists() or (n_rooms and json.loads(meta.read_text())["n_rooms"] != n_rooms):
        build(data_dir)
    D = {k: np.load(out / f"{k}.npy", mmap_mode="r") for k in FIELDS_SAMPLE}
    if (out / "K.npy").exists():                        # camera intrinsics per sample (python -m ... add-k)
        D["K"] = np.load(out / "K.npy")
    if (out / "obj_friction.npy").exists():             # sliding friction per object (python -m ... --add-friction)
        D["obj_friction"] = np.load(out / "obj_friction.npy")
    for k in ("motion", "creep", "support_tilt"):         # true motion + creep flags (python -m force_data.tag_motion)
        if (out / f"obj_{k}.npy").exists():
            D[f"obj_{k}"] = np.load(out / f"obj_{k}.npy")
    D.update({f"obj_{k}": np.load(out / f"obj_{k}.npy") for k in FIELDS_OBJ})
    return D


def add_intrinsics(data_dir: str):
    """Add each cached sample's camera intrinsics K (3x3, pixels) to an existing cache as cache_v2/K.npy, reading
    only the small K array from each room file (no image rebuild). Rooms store K per view (generate.py)."""
    import time
    out = Path(data_dir) / CACHE
    seed, view = np.load(out / "seed.npy"), np.load(out / "view.npy")
    K = np.zeros((len(seed), 3, 3), np.float32)
    rooms = np.unique(seed)
    t0 = time.time()
    for n, s in enumerate(rooms):
        Ks = np.load(Path(data_dir) / f"scene_{int(s):07d}.npz")["K"]
        idx = np.nonzero(seed == s)[0]
        K[idx] = Ks[view[idx]]
        if n % 500 == 0 or n == len(rooms) - 1:
            print(f"  {n + 1}/{len(rooms)} rooms ({time.time() - t0:.0f}s)", flush=True)
    np.save(out / "K.npy", K)
    f = K[:, 0, 0]
    print(f"wrote {out / 'K.npy'}: {len(K)} samples; focal length {f.min():.0f}-{f.max():.0f} px "
          f"(field of view {np.degrees(2 * np.arctan(K[0, 1, 2] / f.max())):.0f}-"
          f"{np.degrees(2 * np.arctan(K[0, 1, 2] / f.min())):.0f} deg)")


def add_friction(data_dir: str):
    """Add each object's sliding friction coefficient (the room spec's per-object value) to an existing cache as
    cache_v2/obj_friction.npy, in the cache's object order (rooms by file name, objects in spec order). Reads only the
    small spec from each room file. Used for the tip/roll-vs-slide breakdown of the metrics (train_rooms.evaluate)."""
    out = Path(data_dir) / CACHE
    files = sorted(glob.glob(f"{data_dir}/scene_*.npz"))
    fr = np.concatenate([np.array([o.get("friction", np.nan) for o in json.loads(str(np.load(f)["spec_json"]))["objects"]],
                                  np.float32) for f in files])
    n = len(np.load(out / "obj_mass.npy", mmap_mode="r"))
    assert len(fr) == n, f"{len(fr)} spec objects but {n} cached objects: rebuild the cache"
    np.save(out / "obj_friction.npy", fr)
    print(f"wrote {out / 'obj_friction.npy'}: {n} objects, friction {np.nanmin(fr):.2f}-{np.nanmax(fr):.2f}, "
          f"{int(np.isnan(fr).sum())} missing")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--add-k", action="store_true", help="only add camera intrinsics to an existing cache")
    ap.add_argument("--add-friction", action="store_true", help="only add per-object friction to an existing cache")
    a = ap.parse_args()
    add_intrinsics(a.data) if a.add_k else add_friction(a.data) if a.add_friction else build(a.data)

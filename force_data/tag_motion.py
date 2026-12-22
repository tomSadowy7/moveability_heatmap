"""Tag how every object moves at its label force (slide / tip / roll / fall) and flag soft-contact creep.

    python -m force_data.tag_motion --labels data/room_v3_mu04 --workers 24          # after force_data.relabel
    python -m force_data.tag_motion --labels data/room_v3_mu04 --cache               # then write cache arrays
    python -m force_data.tag_motion --out data/room_v3_tags --workers 24             # original room_v3 labels

Per room: rebuild the scene from <src>/scene_*.npz, settle with the original friction (exactly as the labels were made,
see relabel.py), set each object's friction to the one its labels used (the --labels spec, or the original), then push
every free object once at its label force (upper end of the interval, easiest horizontal direction, centre of mass,
LabelConfig.obj_T) and record its motion:
  max tilt of its up axis (deg), max rise and max drop of its centre of mass (m), final displacement (m), and the tilt
  of the surface it rests on (deg, from the strongest support contact normal at rest).
Class (obj_motion): 3 fall (centre of mass drops > 1 cm), else 0 slide (tilt <= 5 deg), else 1 tip (centre of mass
rises > 1 mm: it is tipping over, possibly not yet past 15 deg; tall objects move 2 cm sideways while leaning), else
2 roll; -1 not tagged (fixed, or did not move inside 0.02-200 N).
Creep (obj_creep): slid (no tilt, no drop) at a force below CREEP_RATIO x the least force static friction allows on
its support, m g (mu cos(theta) - sin(theta)) with theta the support tilt (pushing straight downhill, the easiest
case). Static friction cannot let go below that, so such a label comes from MuJoCo's soft contacts letting the object
creep: the label is too low and not predictable from the image.

Writes <out>/tags_NNNNNNN.npz per room (resumable). --cache writes obj_motion.npy, obj_creep.npy, obj_support_tilt.npy
into <cache-dir> (default <labels or src>/cache_v2) in the cache's object order. Train with --ignore-creep to drop
flagged objects from the loss and the metrics.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import glob
import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np

from force_data.physics import LabelConfig, free_object_bodies, object_motion, settle
from force_data.rooms import build_room3_mjcf

# the classification rules (CREEP_RATIO, FLAT_DEG, RISE_M, DROP_M) live in force_data.physics.object_motion,
# shared with room_v4 generation (LabelConfig.motion_tags)


def _labels_for(seed, src, labels):
    """(spec used for the labels, obj_fmin (N,5)) from the relabel output if given, else from the original room."""
    if labels:
        z = np.load(Path(labels) / f"labels_{seed:07d}.npz")
    else:
        z = np.load(Path(src) / f"scene_{seed:07d}.npz")
    return json.loads(str(z["spec_json"])), z["obj_fmin"]


def tag_one(seed: int, src: str, labels: str | None, out_dir: str):
    path = Path(out_dir) / f"tags_{seed:07d}.npz"
    if path.exists():
        return dict(seed=seed, skipped=True)
    try:
        t0 = time.time()
        z = np.load(Path(src) / f"scene_{seed:07d}.npz")
        spec = json.loads(str(z["spec_json"]))
        cfg = LabelConfig(**{k: tuple(v) if isinstance(v, list) else v
                             for k, v in json.loads(str(z["label_cfg_json"])).items()})
        lab_spec, fmin = _labels_for(seed, src, labels)
        model = mujoco.MjModel.from_xml_string(build_room3_mjcf(spec))
        d0 = mujoco.MjData(model)
        bids, is_free = free_object_bodies(model, len(spec["objects"]))
        settle(model, d0, cfg, bids[is_free])                       # original friction: same rest poses as the images
        mu = np.array([o["friction"] for o in lab_spec["objects"]], float)
        for k, b in enumerate(bids):                                # friction the labels were made with
            model.geom_friction[model.geom_bodyid == b, 0] = mu[k]
        mujoco.mj_forward(model, d0)
        r = object_motion(model, d0, bids, is_free, fmin, mu, cfg)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **r)
        os.replace(tmp, path)
        return dict(seed=seed, n_obj=len(bids), n_creep=int(r["creep"].sum()), total=time.time() - t0)
    except Exception:
        return dict(seed=seed, error=traceback.format_exc())


def _worker(args):
    return tag_one(*args)


def write_cache(src: str, out: str, cache_dir: str):
    from force_net.data import CACHE
    cache = Path(cache_dir)
    rooms = sorted(glob.glob(f"{src}/scene_*.npz"))
    arr = {k: [] for k in ("motion", "creep", "support_tilt_deg")}
    for f in rooms:
        s = Path(f).stem.split("_")[1]
        p = Path(out) / f"tags_{s}.npz"
        assert p.exists(), f"room {s} not tagged yet"
        z = np.load(p)
        for k in arr:
            arr[k].append(z[k])
    n_cache = len(np.load(cache / "obj_mass.npy", mmap_mode="r"))
    names = {"motion": "obj_motion", "creep": "obj_creep", "support_tilt_deg": "obj_support_tilt"}
    for k, v in arr.items():
        a = np.concatenate(v)
        assert len(a) == n_cache, f"{len(a)} tagged objects but {n_cache} in {cache}"
        np.save(cache / f"{names[k]}.npy", a)
    m, c = np.concatenate(arr["motion"]), np.concatenate(arr["creep"])
    role = np.load(cache / "obj_role.npy")
    print(f"wrote {cache}/obj_motion.npy, obj_creep.npy, obj_support_tilt.npy ({n_cache} objects)")
    for name, sel in (("household", role == 0), ("furniture", role > 0)):
        t = sel & (m >= 0)
        print(f"  {name}: tagged {t.sum()}  slide {np.mean(m[t] == 0):.0%}  tip {np.mean(m[t] == 1):.0%}  "
              f"roll {np.mean(m[t] == 2):.0%}  fall {np.mean(m[t] == 3):.0%}  | creep {c[t].sum()} ({np.mean(c[t]):.1%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/room_v3", help="original rooms (spec, label config)")
    ap.add_argument("--labels", default=None, help="relabel output (labels_*.npz); default: the original labels")
    ap.add_argument("--out", default=None, help="where tags_*.npz go (default: --labels, else data/room_v3_tags)")
    ap.add_argument("--cache", action="store_true", help="only write the cache arrays from finished tags")
    ap.add_argument("--cache-dir", default=None, help="default: <labels>/cache_v2, else <src>/cache_v2")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seeds", default=None, help="a:b range or comma list (default: all rooms)")
    a = ap.parse_args()
    out = a.out or a.labels or "data/room_v3_tags"
    if a.cache:
        from force_net.data import CACHE
        return write_cache(a.src, out, a.cache_dir or str(Path(a.labels or a.src) / CACHE))
    seeds = [int(Path(f).stem.split("_")[1]) for f in sorted(glob.glob(f"{a.src}/scene_*.npz"))]
    if a.seeds:
        if ":" in a.seeds:
            lo, hi = map(int, a.seeds.split(":")); seeds = [s for s in seeds if lo <= s < hi]
        else:
            want = set(map(int, a.seeds.split(","))); seeds = [s for s in seeds if s in want]
    if a.labels:
        missing = [s for s in seeds if not (Path(a.labels) / f"labels_{s:07d}.npz").exists()]
        assert not missing, f"{len(missing)} rooms have no relabelled labels yet (e.g. {missing[0]}): wait for relabel"
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(s, a.src, a.labels, out) for s in seeds]
    log = open(Path(out) / "tag_log.jsonl", "a")
    t0, n_ok, n_err, n_creep = time.time(), 0, 0, 0
    pool = mp.get_context("spawn").Pool(a.workers, maxtasksperchild=50)
    for res in pool.imap_unordered(_worker, jobs):
        log.write(json.dumps(res) + "\n"); log.flush()
        if "error" in res:
            n_err += 1
            print(f"[seed {res['seed']}] ERROR\n{res['error']}", flush=True)
        else:
            n_ok += 1
            n_creep += res.get("n_creep", 0)
            if not res.get("skipped") and (n_ok % 50 == 0 or len(jobs) < 100):
                print(f"[seed {res['seed']}] {res['total']:.0f}s creep {res['n_creep']}/{res['n_obj']} "
                      f"| {n_ok + n_err}/{len(jobs)} in {time.time() - t0:.0f}s", flush=True)
    print(f"done: ok={n_ok} err={n_err}, creep flags {n_creep}, in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

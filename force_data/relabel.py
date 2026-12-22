"""Relabel existing rooms with every object's friction set to one value (labels only: no rendering, no image copies).

    python -m force_data.relabel --src data/room_v3 --out data/room_v3_mu04 --friction 0.4 --workers 24
    python -m force_data.relabel --src data/room_v3 --out data/room_v3_mu04 --cache     # then build the cache

Per room it reads the stored spec (scene_*.npz), sets each object's "friction" to --friction, rebuilds the MuJoCo scene,
settles it and runs the same bisection labelling (LabelConfig from the room's label_cfg_json), and writes
<out>/labels_NNNNNNN.npz: obj_fmin, obj_fmin_lo, obj_mass, obj_is_free, qpos (settled), drift_m / drift_rad (how far each
object's settled pose is from the original settled pose, i.e. from what the images show), timing_json, spec_json.
Friction does not change appearance, so the images stay valid unless an object settled somewhere else (see drift).

--cache builds <out>/cache_v2 for training: the image arrays (rgb, depth, inst, seed, view, obj_off, K) are symlinks to
<src>/cache_v2, the per-object label arrays are rebuilt from the new labels in the same order, plus obj_friction (the
constant) and obj_drift_m / obj_drift_rad. Train with --data <out>.
Resumable (existing label files are skipped). Files are named labels_* so data_rooms.load uses the cache as is.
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

from force_data.physics import LabelConfig, free_object_bodies, object_force_bisect, quat_angle, settle
from force_data.rooms import build_room3_mjcf


def relabel_one(src_file: str, out_dir: str, friction: float):
    seed = int(Path(src_file).stem.split("_")[1])
    path = Path(out_dir) / f"labels_{seed:07d}.npz"
    if path.exists():
        return dict(seed=seed, skipped=True)
    try:
        t0 = time.time()
        z = np.load(src_file)
        spec = json.loads(str(z["spec_json"]))
        cfg = LabelConfig(**{k: tuple(v) if isinstance(v, list) else v
                             for k, v in json.loads(str(z["label_cfg_json"])).items()})
        # settle with the ORIGINAL friction, so every object rests exactly where the images show it (settling is
        # chaotic: changing friction first moves ~13 % of household objects), then switch friction for the pushes
        model = mujoco.MjModel.from_xml_string(build_room3_mjcf(spec))
        data = mujoco.MjData(model)
        bids, is_free = free_object_bodies(model, len(spec["objects"]))
        st = settle(model, data, cfg, bids[is_free])
        if friction >= 0:                               # < 0: keep the original friction (determinism check)
            on_obj = np.isin(model.geom_bodyid, bids)
            model.geom_friction[on_obj, 0] = friction   # sliding friction of every object geom (floor/walls keep 0.3)
            for o in spec["objects"]:
                o["friction"] = float(friction)
        t_settle = time.time()
        # settled pose vs the original (what the images show), per object
        q_old, q_new = z["qpos"].astype(np.float64), data.qpos.copy()
        drift_m = np.zeros(len(bids), np.float32); drift_rad = np.zeros(len(bids), np.float32)
        for k, b in enumerate(bids):
            j = model.body_jntadr[b]
            if j < 0 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            a = model.jnt_qposadr[j]
            drift_m[k] = np.linalg.norm(q_new[a:a + 3] - q_old[a:a + 3])
            drift_rad[k] = quat_angle(q_old[a + 3:a + 7], q_new[a + 3:a + 7])
        fmin, fmin_lo, n_sims = object_force_bisect(model, data, bids, is_free, cfg)
        mass = np.array([model.body_mass[b] for b in bids], np.float32)
        timing = dict(settle=t_settle - t0, obj=time.time() - t_settle, total=time.time() - t0, n_obj_sims=n_sims,
                      settled=bool(st["settled"]))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, obj_fmin=fmin, obj_fmin_lo=fmin_lo, obj_mass=mass, obj_is_free=is_free,
                            qpos=q_new.astype(np.float32), drift_m=drift_m, drift_rad=drift_rad,
                            spec_json=np.array(json.dumps(spec)), timing_json=np.array(json.dumps(timing)))
        os.replace(tmp, path)
        return dict(seed=seed, n_obj=len(bids), max_drift_m=float(drift_m.max(initial=0)), **timing)
    except Exception:
        return dict(seed=seed, error=traceback.format_exc())


def _worker(args):
    return relabel_one(*args)


def build_cache(src: str, out: str, friction: float):
    from force_net.data import CACHE, FIELDS_OBJ, FIELDS_SAMPLE, _object_labels
    s_cache, o_cache = Path(src) / CACHE, Path(out) / CACHE
    o_cache.mkdir(parents=True, exist_ok=True)
    rooms = sorted(glob.glob(f"{src}/scene_*.npz"))                 # the source cache's room order
    missing = [f for f in rooms if not (Path(out) / f"labels_{Path(f).stem.split('_')[1]}.npz").exists()]
    assert not missing, f"{len(missing)} rooms not relabelled yet (e.g. {missing[0]})"
    for name in list(FIELDS_SAMPLE) + ["K"]:
        dst = o_cache / f"{name}.npy"
        if (s_cache / f"{name}.npy").exists() and not dst.exists():
            dst.symlink_to((s_cache / f"{name}.npy").resolve())
    objs = {k: [] for k in FIELDS_OBJ}
    drift_m, drift_rad = [], []
    for f in rooms:
        z = np.load(Path(out) / f"labels_{Path(f).stem.split('_')[1]}.npz")
        lab = _object_labels(z, json.loads(str(z["spec_json"])))
        for k in FIELDS_OBJ:
            objs[k].append(lab[k])
        drift_m.append(z["drift_m"]); drift_rad.append(z["drift_rad"])
    n_src = len(np.load(s_cache / "obj_mass.npy", mmap_mode="r"))
    for k in FIELDS_OBJ:
        arr = np.concatenate(objs[k])
        assert len(arr) == n_src, f"object count {len(arr)} != source cache {n_src}"
        np.save(o_cache / f"obj_{k}.npy", arr)
    np.save(o_cache / "obj_friction.npy", np.full(n_src, friction, np.float32))
    dm, dr = np.concatenate(drift_m), np.concatenate(drift_rad)
    np.save(o_cache / "obj_drift_m.npy", dm); np.save(o_cache / "obj_drift_rad.npy", dr)
    meta = json.loads((s_cache / "meta.json").read_text())
    (o_cache / "meta.json").write_text(json.dumps({**meta, "relabel_of": src, "friction": friction}))
    print(f"wrote {o_cache}: {n_src} objects; settled pose moved > 1 cm or > 5 deg for "
          f"{int(((dm > 0.01) | (dr > np.radians(5))).sum())} objects")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/room_v3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--friction", type=float, default=0.4)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seeds", default=None, help="comma list or a:b range of room seeds (default: all)")
    ap.add_argument("--cache", action="store_true", help="only build <out>/cache_v2 from finished labels")
    a = ap.parse_args()
    if a.cache:
        return build_cache(a.src, a.out, a.friction)
    files = sorted(glob.glob(f"{a.src}/scene_*.npz"))
    if a.seeds:
        if ":" in a.seeds:
            lo, hi = map(int, a.seeds.split(":")); want = set(range(lo, hi))
        else:
            want = set(map(int, a.seeds.split(",")))
        files = [f for f in files if int(Path(f).stem.split("_")[1]) in want]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "relabel.json").write_text(json.dumps(dict(src=a.src, friction=a.friction), indent=1))
    jobs = [(f, str(out), a.friction) for f in files]
    log = open(out / "log.jsonl", "a")
    t0, n_ok, n_err = time.time(), 0, 0
    pool = mp.get_context("spawn").Pool(a.workers, maxtasksperchild=50)
    for res in pool.imap_unordered(_worker, jobs):
        log.write(json.dumps(res) + "\n"); log.flush()
        if "error" in res:
            n_err += 1
            print(f"[seed {res['seed']}] ERROR\n{res['error']}", flush=True)
        else:
            n_ok += 1
            if not res.get("skipped"):
                print(f"[seed {res['seed']}] {res['total']:.0f}s max drift {100 * res['max_drift_m']:.1f} cm "
                      f"| {n_ok + n_err}/{len(jobs)} in {time.time() - t0:.0f}s", flush=True)
    print(f"done: ok={n_ok} err={n_err} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

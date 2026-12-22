"""True motion class (slide / tip / roll) of every labelled object in the VLM-baseline views, by replaying its label.

    MUJOCO_GL=egl python -m baselines.force.motion_labels          # ~200 rooms, a few minutes

Labelling only recorded THAT an object moved (2 cm or 15 deg tilt after a 0.5 s push), not HOW. This replays the label
exactly: the room's saved model and settled state (data/room_v3/scene_<seed>.npz), the object's label force (hi, the
smallest force that moved it) in its easiest horizontal direction, at its centre of mass, held 0.5 s as in labelling.
Class, from the push:
  slide   moved without tilting past 15 deg
  tip     tilted past 15 deg and its centre of mass rose (pivots on an edge)
  roll    tilted past 15 deg with the centre of mass not rising (> 2 mm): balls, cans and rolls on their side
  none    did not move in the replay (should not happen; reported)
Also kept: max tilt (deg), displacement (m), COM rise (m), force / (mu m g).

room_v4 and later: labelling tagged the motion itself (physics.object_motion -> cache_v2/obj_motion.npy: slide / tip /
roll / fall), and those tags are used instead of the replay. The replay's 15 deg limit calls a round object a slide when
it has rolled 2 cm without turning 15 deg; on room_v4 ~20 % of its "slide" objects moved below 0.75 mu m g, too little
force to slide. room_v3 has no tags and keeps the replay.
Output: data/vlm_baseline/motion.json  {"<seed>/<inst>": {...}}; read by baselines.force.compare_all.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from force_data.physics import HORIZ_DIRS, LabelConfig, free_object_bodies, quat_angle
from force_data.replay import load_room, tilt

CFG = LabelConfig()
TILT, RISE = 15.0, 0.002


def push(model, d0, b, force, chunk=10):
    """The labelling push (force at the COM for obj_T), sampled every `chunk` steps: max tilt (deg), max COM rise,
    end displacement and end rotation angle (rad; labelling's 'moved' test uses these two)."""
    d = mujoco.MjData(model)
    mujoco.mj_copyData(d, model, d0)
    p0, R0 = d0.xipos[b].copy(), d0.xmat[b].reshape(3, 3).copy()
    n = int(CFG.obj_T / model.opt.timestep)
    d.xfrc_applied[b, :3] = force
    tl = rise = 0.0
    done = 0
    while done < n:
        k = min(chunk, n - done)
        mujoco.mj_step(model, d, nstep=k)
        done += k
        tl = max(tl, tilt(R0, d.xmat[b].reshape(3, 3)))
        rise = max(rise, float(d.xipos[b][2] - p0[2]))
    disp = float(np.linalg.norm(d.xipos[b] - p0))
    return tl, rise, disp, quat_angle(d0.xquat[b], d.xquat[b])


def room(args):
    seed, path, insts = args
    z, model, d0, spec = load_room(path)
    bids, _ = free_object_bodies(model, len(spec["objects"]))
    hi = z["obj_fmin"][:, :4]
    out = {}
    for inst in insts:
        k = inst - 1
        o = spec["objects"][k]
        if not np.isfinite(hi[k].min()):
            continue
        j = int(hi[k].argmin())
        f = float(hi[k, j])
        tl, rise, disp, rot = push(model, d0, bids[k], f * HORIZ_DIRS[j])
        moved = disp > CFG.disp_thresh or rot > CFG.rot_thresh
        cls = "none" if not moved else "slide" if tl <= TILT else "tip" if rise > RISE else "roll"
        m = float(model.body_subtreemass[bids[k]])
        out[f"{seed}/{inst}"] = dict(
            cls=cls, tilt_deg=round(tl, 2), rise_m=round(rise, 4), disp_m=round(disp, 4), force_N=f,
            ratio_to_mu_m_g=f / (o["friction"] * m * 9.81))
    return out


def from_tags(gt, tags):
    """{"<seed>/<inst>": {cls}} from the simulator's own motion tags (o["g"] = the object's row in the cache)."""
    names = {0: "slide", 1: "tip", 2: "roll", 3: "fall"}
    return {f"{v['seed']}/{o['inst']}": dict(cls=names.get(int(tags[o["g"]]), "none"))
            for v in map(json.loads, open(gt)) for o in v["objects"] if o["true_N"] is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/vlm_baseline/gt.jsonl")
    ap.add_argument("--data", default="data/room_v3")
    ap.add_argument("--out", default="data/vlm_baseline/motion.json")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    tags = Path(a.data) / "cache_v2/obj_motion.npy"
    if tags.exists():
        res = from_tags(a.gt, np.load(tags, mmap_mode="r"))
        cls = [v["cls"] for v in res.values()]
        print("from", tags, {c: cls.count(c) for c in ("slide", "tip", "roll", "fall", "none")})
        Path(a.out).write_text(json.dumps(res, indent=0))
        print("wrote", a.out)
        return
    per_room = {}
    for line in open(a.gt):
        v = json.loads(line)
        for o in v["objects"]:
            if o["true_N"] is not None:
                per_room.setdefault(int(v["seed"]), set()).add(int(o["inst"]))
    jobs = [(s, f"{a.data}/scene_{s:07d}.npz", sorted(i)) for s, i in sorted(per_room.items())]
    print(f"{sum(len(j[2]) for j in jobs)} objects in {len(jobs)} rooms", flush=True)
    res = {}
    with Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap(room, jobs)):
            res.update(r)
            if n % 20 == 0:
                print(f"  {n + 1}/{len(jobs)} rooms", flush=True)
    cls = [v["cls"] for v in res.values()]
    print({c: cls.count(c) for c in ("slide", "tip", "roll", "none")})
    Path(a.out).write_text(json.dumps(res, indent=0))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

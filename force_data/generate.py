"""Generate labelled scenes: one compressed .npz per scene seed.

    python -m force_data.generate --out data/pilot --start 0 --n 200 --workers 8

Resumable (existing files are skipped). Arrays per file (V = views, P = probes,
N = objects, D = 5 probe directions, L = probe force levels):
  rgb (V,H,W,3) u8 | depth (V,H,W) f32 metres along the optical axis
  inst (V,H,W) i16: -1 sky, 0 static, k+1 = object k
  K (V,3,3) | T_wc (V,4,4) OpenCV world_from_camera
  obj_fmin (N,5) N, dirs +x,-x,+y,-y,+z; inf = not moved at max level
  obj_mass, obj_is_free (False = anchored), obj_rest_pos, obj_shape, obj_material,
  obj_hollow (density x0.1, looks like its material), obj_color_random, obj_surface (table/shelf/floor)
  probe_uv (V,P,2) | probe_inst (V,P) | probe_point/normal (V,P,3) | probe_dirs (V,P,D,3)
  probe_disp / probe_rot / probe_coll (V,P,D,L)
  spec_json, xml, qpos (settled), label_cfg_json, timing_json
Rooms (--scene room_v3, force_data/rooms.py): same arrays; mesh objects have obj_shape 4 ("mesh"),
obj_material -1, obj_asset (N,) = asset name, plus obj_role / obj_source / obj_scale; with --obj-mode bisect,
obj_fmin_lo (N,5) holds the lower end of each label interval. room_v3 was generated with
    python -m force_data.generate --out data/room_v3 --scene room_v3 --start 0 --n 5000 --workers 28 \
        --obj-mode bisect --probe-stride 0
room_v4 (Room3Config.v4(): library v4 with GSO, textured 2:1 sampling, friction 0.4) labels "moved" relative to a
zero-force run (LabelConfig.baseline_relative), records how each object moves at its label force
(LabelConfig.motion_tags; physics.object_motion), and re-measures creep-flagged objects with MuJoCo's noslip solver
(LabelConfig.creep_noslip). Extra arrays: obj_motion (N,) i8 0 slide / 1 tip / 2 roll / 3 fall / -1 none, obj_creep (N,)
bool (after the re-measure), obj_creep_first (before it), obj_remeasured (N,) bool, obj_support_tilt (N,) f32 deg,
obj_motion_tilt / _rise / _drop / _disp (N,) f32.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path

import numpy as np

from force_data.rooms import Room3Config, build_room3_mjcf, sample_room3
from force_data.tabletop import SceneConfig, sample_scene, build_mjcf, SHAPES, MATERIAL_NAMES

SHAPES_ALL = SHAPES + ["mesh"]
from force_data.physics import LabelConfig, simulate_scene


def make_one(seed, out_dir, scfg: SceneConfig, lcfg: LabelConfig):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"scene_{seed:07d}.npz"
    if path.exists():
        return dict(seed=seed, skipped=True)
    try:
        if isinstance(scfg, Room3Config):
            spec = sample_room3(seed, scfg)
            if spec is None:
                return dict(seed=seed, error="sample_room3 failed (no valid layout in 20 attempts)")
            xml = build_room3_mjcf(spec)
        else:
            spec = sample_scene(seed, scfg)
            xml = build_mjcf(spec)
        r = simulate_scene(spec, xml, lcfg)
        V = r["views"]
        Pr = r["probes"]
        arrs = dict(
            rgb=np.stack([v["rgb"] for v in V]), depth=np.stack([v["depth"] for v in V]),
            inst=np.stack([v["inst"] for v in V]), K=np.stack([v["K"] for v in V]).astype(np.float32),
            T_wc=np.stack([v["T_wc"] for v in V]).astype(np.float32),
            obj_fmin=r["fmin"], obj_mass=r["mass"], obj_is_free=r["is_free"], obj_rest_pos=r["rest_pos"],
            obj_shape=np.array([SHAPES_ALL.index(o["shape"]) for o in spec["objects"]], np.int8),
            obj_material=np.array([MATERIAL_NAMES.index(o["material"]) if o["material"] in MATERIAL_NAMES else -1
                                   for o in spec["objects"]], np.int8),
            obj_asset=np.array([o.get("asset", "") for o in spec["objects"]]),
            obj_hollow=np.array([o.get("hollow", False) for o in spec["objects"]], bool),
            obj_color_random=np.array([o.get("color_random", False) for o in spec["objects"]], bool),
            obj_surface=np.array([("table", "shelf", "floor").index(o["surface"]) for o in spec["objects"]], np.int8),
            obj_role=np.array([o.get("role", "") for o in spec["objects"]]),
            obj_source=np.array([o.get("source", "") for o in spec["objects"]]),
            obj_scale=np.array([o.get("scale", 1.0) for o in spec["objects"]], np.float32),
            qpos=r["qpos"].astype(np.float32),
            spec_json=np.array(json.dumps(spec)), xml=np.array(xml),
            label_cfg_json=np.array(json.dumps(lcfg.to_dict())),
            timing_json=np.array(json.dumps({**r["timing"], **r["settle"]})),
        )
        if r.get("motion") is not None:                 # room_v4: how each object moves at its label force
            m = r["motion"]
            arrs.update(obj_motion=m["motion"], obj_creep=m["creep"], obj_support_tilt=m["support_tilt_deg"],
                        obj_creep_first=m["creep_first"], obj_remeasured=m["remeasured"],
                        obj_motion_tilt=m["tilt_deg"], obj_motion_rise=m["rise_m"], obj_motion_drop=m["drop_m"],
                        obj_motion_disp=m["disp_m"])
        if r["fmin_lo"] is not None:
            arrs["obj_fmin_lo"] = r["fmin_lo"]          # bisect mode: force interval (obj_fmin_lo, obj_fmin]
        if Pr:                                          # probes are skipped when --probe-stride 0
            for k in ("uv", "inst", "point", "normal", "dirs", "disp", "rot", "coll"):
                arrs[f"probe_{k}"] = np.stack([p[k] for p in Pr])
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrs)
        os.replace(tmp, path)
        return dict(seed=seed, n_obj=len(spec["objects"]), **r["timing"], settled=r["settle"]["settled"])
    except Exception:
        return dict(seed=seed, error=traceback.format_exc())


def room_label_config(scene: str, probe_stride: int = 0, obj_mode: str = "bisect", room_v3_rule: bool = False):
    """Label settings of the room datasets (also used by sim/check_v4.py, so checks and generation agree)."""
    v4 = scene == "room_v4" and not room_v3_rule
    c = LabelConfig(probe_stride=probe_stride, obj_mode=obj_mode, motion_tags=scene == "room_v4",
                    baseline_relative=v4, creep_noslip=10 if v4 else 0)
    if scene in ("room_v3", "room_v4"):         # heavy furniture + stacked objects: settle longer
        c.settle_s, c.settle_max_extra = 3.0, 8
    return c


def _worker(args):
    return make_one(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--views", type=int, default=1)
    ap.add_argument("--probe-stride", type=int, default=8)
    ap.add_argument("--scene", choices=("table", "room_v3", "room_v4"), default="table",
                    help="table: procedural tabletop (pilot_v1); room_v3 / room_v4: furnished rooms of real dataset objects")
    ap.add_argument("--cone", default=None, help="room_v4 override: pyramidal / elliptic (physics test)")
    ap.add_argument("--impratio", type=float, default=None, help="room_v4 override (physics test)")
    ap.add_argument("--noslip", type=int, default=None, help="room_v4 override: noslip_iterations (physics test)")
    ap.add_argument("--room-v3-rule", action="store_true",
                    help="room_v4 physics test: label as room_v3 did (no zero-force baseline, no creep re-measure)")
    ap.add_argument("--asset-split", default="auto", help="rooms: GSO assets train / test / all / auto (all for val+test seeds)")
    ap.add_argument("--obj-mode", choices=("levels", "bisect"), default="levels",
                    help="object force labels: 9 fixed levels (original) or continuous log-space bisection")
    a = ap.parse_args()

    if a.scene == "room_v3":
        scfg = Room3Config(width=a.size, height=a.size, asset_split=a.asset_split)
    elif a.scene == "room_v4":
        over = {k: v for k, v in (("cone", a.cone), ("impratio", a.impratio), ("noslip_iterations", a.noslip))
                if v is not None}
        scfg = Room3Config.v4(width=a.size, height=a.size, asset_split=a.asset_split, **over)
    else:
        scfg = SceneConfig(width=a.size, height=a.size, n_views=a.views)
    if a.scene in ("room_v3", "room_v4"):
        lcfg = room_label_config(a.scene, a.probe_stride, a.obj_mode, a.room_v3_rule)
    else:
        lcfg = LabelConfig(probe_stride=a.probe_stride, obj_mode=a.obj_mode)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(scene=scfg.to_dict(), label=lcfg.to_dict()), indent=1))
    jobs = [(s, str(out), scfg, lcfg) for s in range(a.start, a.start + a.n)]
    t0 = time.time()
    log = open(out / f"log_{a.start}.jsonl", "a")
    n_ok = n_err = 0
    if a.workers <= 1:
        it = map(_worker, jobs)
    else:
        pool = mp.get_context("spawn").Pool(a.workers, maxtasksperchild=50)
        it = pool.imap_unordered(_worker, jobs)
    for res in it:
        log.write(json.dumps(res) + "\n")
        log.flush()
        if "error" in res:
            n_err += 1
            print(f"[seed {res['seed']}] ERROR\n{res['error']}", flush=True)
        else:
            n_ok += 1
            if not res.get("skipped"):
                print(f"[seed {res['seed']}] n_obj={res['n_obj']} total={res['total']:.1f}s "
                      f"(obj {res['obj']:.1f}, motion {res.get('motion', 0):.1f}, probe {res['probe']:.1f}) "
                      f"settled={res['settled']} "
                      f"| {n_ok + n_err}/{len(jobs)} in {time.time() - t0:.0f}s", flush=True)
    print(f"done: ok={n_ok} err={n_err} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

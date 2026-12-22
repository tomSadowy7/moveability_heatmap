"""Inputs for the SiPhy baseline (Le et al., ECCV 2026; third_party/siphy) from the VLM-baseline test views.

    python -m baselines.force.siphy_prepare                  # -> data/siphy_rooms/
    python -m baselines.force.siphy_prepare --limit 3        # first 3 objects (smoke test)
    python -m baselines.force.siphy_prepare --sample 40 --out data/siphy_rooms_sample40   # random 40

SiPhy takes one object-centred RGBA image per object (alpha = object mask; the rest is replaced by white), the camera
(transforms.json) and a metric depth map, which only sets the pixel -> metre scale. For every object of
data/vlm_baseline/gt.jsonl (household objects with a scored label, by default) this re-renders the SAME camera
position, turned towards the object and zoomed so the object's box (x --margin) fills a --res x --res image: the
viewpoint and occlusions are those of the test view, there are just enough pixels for SiPhy's 56-px CLIP patches
(our test views are 256 px and many objects are small). Alpha = the object's visible pixels in that render.
Depth = the simulator's true depth (SiPhy's paper uses a monocular depth estimate: this is generous to SiPhy).

Writes, in SiPhy's (NeRF2Physics) layout:
  scenes/<name>/images/<name>_00.png      RGBA, <name> = <view key>_<object id, 2 digits>
  scenes/<name>/transforms.json           fl_x, fl_y, cx, cy, w, h, frames[0].transform_matrix (camera-to-world,
                                          OpenGL convention: x right, y up, z backward)
  scenes/<name>/depth_pred/<name>_00.pt   (H, W) float32 depth in metres (z along the optical axis)
  splits.json                             {"train": [], "val": [], "test": [names]}
  objects.jsonl                           one line per object: name, key, id, n_px (visible px in the zoomed render)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image

from force_data.physics import camera_matrices, free_object_bodies, render_view
from force_data.replay import look_at_quat
from force_data.replay import load_room

SRC_RES = 256


def zoom_render(model, data, rnd, cam, box, res, margin, geom2inst):
    """Turn camera `cam` towards the centre of `box` (x0, y0, x1, y1 in the 256-px view) and set the field of view so
    the box x margin fills the image. Returns rgb, depth, inst, K, c2w (OpenGL)."""
    name = f"cam{cam}"
    K0, T0 = camera_matrices(model, data, name, SRC_RES, SRC_RES)
    u, v = (box[0] + box[2] + 1) / 2, (box[1] + box[3] + 1) / 2
    ray = T0[:3, :3] @ (np.linalg.inv(K0) @ np.array([u, v, 1.0]))
    half_px = margin * max(box[2] - box[0] + 1, box[3] - box[1] + 1) / 2
    fovy = float(np.clip(2 * np.degrees(np.arctan(half_px / K0[1, 1])), 2.0, 90.0))
    pos = data.cam_xpos[cam].copy()
    model.cam_quat[cam] = look_at_quat(pos, pos + ray / np.linalg.norm(ray))
    model.cam_fovy[cam] = fovy
    mujoco.mj_forward(model, data)
    rgb, depth, inst = render_view(rnd, model, data, name, geom2inst)
    K, T_cv = camera_matrices(model, data, name, res, res)
    c2w = T_cv.copy()
    c2w[:3, :3] = T_cv[:3, :3] @ np.diag([1.0, -1.0, -1.0])        # OpenCV -> OpenGL / nerfstudio axes
    return rgb, depth, inst, K, c2w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/room_v3")
    ap.add_argument("--gt", default="data/vlm_baseline/gt.jsonl")
    ap.add_argument("--out", default="data/siphy_rooms")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--margin", type=float, default=1.3, help="box size x this fills the image")
    ap.add_argument("--all", action="store_true", help="every object, not only household objects with a label")
    ap.add_argument("--limit", type=int, default=0, help="only the first N objects (smoke test)")
    ap.add_argument("--sample", type=int, default=0, help="a random N objects (quick preliminary numbers)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    views = [json.loads(l) for l in open(a.gt)]
    todo = [(v, o) for v in views for o in v["objects"]
            if a.all or (o["role"] == "household" and o["true_N"] is not None)]
    if a.sample:
        pick = np.random.default_rng(a.seed).choice(len(todo), min(a.sample, len(todo)), replace=False)
        todo = [todo[i] for i in sorted(pick)]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} objects from {len(views)} views -> {out}", flush=True)

    names, rows = [], []
    by_seed = {}
    for v, o in todo:
        by_seed.setdefault(v["seed"], []).append((v, o))
    done = 0
    for seed, items in by_seed.items():
        _, model, data, spec = load_room(Path(a.data) / f"scene_{seed:07d}.npz")
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, a.res)
        model.vis.global_.offheight = max(model.vis.global_.offheight, a.res)
        bids, _ = free_object_bodies(model, len(spec["objects"]))
        geom2inst = np.zeros(model.ngeom, np.int16)
        b2i = {int(b): k + 1 for k, b in enumerate(bids)}
        for g in range(model.ngeom):
            geom2inst[g] = b2i.get(int(model.geom_bodyid[g]), 0)
        rnd = mujoco.Renderer(model, a.res, a.res)
        quat0, fovy0 = model.cam_quat.copy(), model.cam_fovy.copy()
        for v, o in items:
            model.cam_quat[:], model.cam_fovy[:] = quat0, fovy0
            mujoco.mj_forward(model, data)
            rgb, depth, inst, K, c2w = zoom_render(model, data, rnd, v["view"], o["box"], a.res, a.margin, geom2inst)
            mask = inst == o["inst"]
            name = f"{v['key']}_{o['id']:02d}"
            sd = out / "scenes" / name
            (sd / "images").mkdir(parents=True, exist_ok=True)
            (sd / "depth_pred").mkdir(exist_ok=True)
            rgba = np.concatenate([rgb, (mask * 255).astype(np.uint8)[..., None]], -1)
            Image.fromarray(rgba).save(sd / "images" / f"{name}_00.png")
            torch.save(torch.from_numpy(depth.astype(np.float32)), sd / "depth_pred" / f"{name}_00.pt")
            (sd / "transforms.json").write_text(json.dumps(dict(
                fl_x=K[0, 0], fl_y=K[1, 1], cx=K[0, 2], cy=K[1, 2], w=a.res, h=a.res,
                frames=[dict(file_path=f"images/{name}_00.png", transform_matrix=c2w.tolist())]), indent=1))
            names.append(name)
            rows.append(dict(name=name, key=v["key"], id=o["id"], n_px=int(mask.sum())))
            done += 1
        rnd.close()
        print(f"  {done}/{len(todo)}", flush=True)
    (out / "splits.json").write_text(json.dumps(dict(train=[], val=[], test=names)))
    with open(out / "objects.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(names)} objects; {sum(r['n_px'] == 0 for r in rows)} with no visible pixels")


if __name__ == "__main__":
    main()

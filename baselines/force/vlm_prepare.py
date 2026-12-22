"""Step 1 of the VLM baseline: pick test views and write images + ground-truth objects.

    python -m baselines.force.vlm_prepare                     # 2 views per test room -> data/vlm_baseline/

For each chosen view writes
  images/<seed>_<view>.png    the camera image, upscaled 256 -> 768 (nearest), for the open prompt
  marked/<seed>_<view>.png    the same with every object (>= 20 visible px) outlined and numbered 1..n (set of marks)
and one line per view in gt.jsonl:
  {key, seed, view, v (index in the cache), te_pos (index in the test split), objects: [
     {id, inst, g, box [x0, y0, x1, y1] in 256-px coordinates, n_px, role, name, asset, source, heldout,
      kind (0 moved / 1 never at 200 N / 2 fixed), true_N (log-middle of the label interval, kind 0 only), mass_kg,
      friction (the object's sliding friction coefficient in the simulator), scale (size augmentation: the asset is
      scaled by this in every axis, so its mass is the asset's mass x scale^3),
      size_m [x, y, z] (world-axis extent as it rests, from the visual mesh), com_height_m (centre of mass above its
      lowest point)}], fovy_deg (the camera's vertical field of view)}
Boxes ignore stray specks (< 2 % of the object's largest connected part), e.g. glass seen through gaps.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.ndimage import label as ndi_label

from asset_curation.library import _by_name
from force_net.data import load
from force_net.train import split
from force_data.physics import free_object_bodies
from force_data.replay import load_room

UP = 3                     # 256 -> 768
MIN_PX = 20
COLORS = [(230, 25, 25), (25, 150, 255), (255, 200, 0), (50, 220, 80), (255, 80, 230), (0, 225, 225), (255, 128, 0),
          (150, 90, 255)]


def body_dims(model, data, b):
    """World-axis size (x, y, z extent in m) of body b as it rests, from its visual geoms (group 2; all geoms if none),
    and the height of its centre of mass above its lowest point."""
    gs = np.nonzero(model.geom_bodyid == b)[0]
    vis = gs[model.geom_group[gs] == 2]
    gs = vis if len(vis) else gs
    pts = []
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    for g in gs:
        c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        local = c + corners * h
        pts.append(data.geom_xpos[g] + local @ data.geom_xmat[g].reshape(3, 3).T)
    pts = np.concatenate(pts)
    lo, hi = pts.min(0), pts.max(0)
    return (hi - lo).tolist(), float(data.xipos[b][2] - lo[2])


def objects_in_view(D, v, spec, lib, phys=None):
    inst = np.asarray(D["inst"][v]).astype(int)
    off = int(D["obj_off"][v])
    objs = []
    for k in np.unique(inst[inst > 0]):
        m = inst == k
        if m.sum() < MIN_PX:
            continue
        lab, _ = ndi_label(m)
        sizes = np.bincount(lab.ravel())[1:]
        keep = np.isin(lab, 1 + np.nonzero(sizes >= min(sizes.max(), max(5, 0.02 * sizes.max())))[0])
        ys, xs = np.nonzero(keep)
        g = off + int(k) - 1
        o = spec["objects"][int(k) - 1]
        kind = int(D["obj_kind"][g])
        objs.append(dict(
            id=len(objs) + 1, inst=int(k), g=g, box=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            n_px=int(m.sum()), role=o["role"], name=(lib.get(o["asset"], {}).get("title") or o["asset"]),
            asset=o["asset"], source=o["asset"].split("_")[0], heldout=bool(D["obj_heldout"][g]), kind=kind,
            true_N=(float(np.exp((D["obj_log_lo"][g] + D["obj_log_hi"][g]) / 2))
                    if kind == 0 and np.isfinite(D["obj_log_lo"][g]) else None),   # None: never, fixed, or < 0.02 N
            mass_kg=float(D["obj_mass"][g]), friction=float(o.get("friction", 0.4)), scale=float(o.get("scale", 1.0)),
            size_m=phys[int(k) - 1][0] if phys else None, com_height_m=phys[int(k) - 1][1] if phys else None))
    return inst, objs


def marked_image(rgb, inst, objs):
    big = lambda a: np.repeat(np.repeat(a, UP, 0), UP, 1)
    img = big(rgb).copy()
    for o in objs:
        m = big(inst == o["inst"])
        img[m & ~binary_erosion(m, iterations=2)] = COLORS[o["id"] % len(COLORS)]
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=18)
    for o in objs:
        m = inst == o["inst"]
        dt = distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(dt.argmax(), dt.shape)
        d.text((UP * x - 6, UP * y - 10), str(o["id"]), fill="white", font=font, stroke_width=3, stroke_fill="black")
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/room_v3")
    ap.add_argument("--out", default="data/vlm_baseline")
    ap.add_argument("--per-room", type=int, default=2)
    ap.add_argument("--min-household", type=int, default=3, help="only views showing at least this many household objects")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "marked").mkdir(exist_ok=True)
    D = load(a.data)
    _, _, te = split(D["seed"])
    lib = _by_name()
    rng = np.random.default_rng(a.seed)
    seeds = np.asarray(D["seed"])
    n_views, n_obj = 0, 0
    with open(out / "gt.jsonl", "w") as f:
        for s in np.unique(seeds[te]):
            _, model, d0, spec = load_room(Path(a.data) / f"scene_{int(s):07d}.npz")
            bids, _ = free_object_bodies(model, len(spec["objects"]))
            phys = [body_dims(model, d0, b) for b in bids]
            cand = []
            for p in np.nonzero(seeds[te] == s)[0]:
                inst, objs = objects_in_view(D, int(te[p]), spec, lib, phys)
                if sum(o["role"] == "household" for o in objs) >= a.min_household:
                    cand.append((int(p), inst, objs))
            for i in rng.permutation(len(cand))[:a.per_room]:
                p, inst, objs = cand[i]
                v = int(te[p])
                key = f"{int(s):07d}_{int(D['view'][v]):02d}"
                rgb = np.asarray(D["rgb"][v])
                Image.fromarray(rgb).resize((256 * UP, 256 * UP), Image.NEAREST).save(out / "images" / f"{key}.png")
                marked_image(rgb, inst, objs).save(out / "marked" / f"{key}.png")
                fovy = float(spec["cameras"][int(D["view"][v])]["fovy"])
                f.write(json.dumps(dict(key=key, seed=int(s), view=int(D["view"][v]), v=v, te_pos=p, fovy_deg=fovy,
                                        objects=objs)) + "\n")
                n_views += 1; n_obj += len(objs)
    print(f"wrote {n_views} views, {n_obj} objects to {out}")


if __name__ == "__main__":
    main()

"""Drop the images from room files once the training cache holds them (saves ~20 GB per 5,000 rooms).

    python -m force_data.trim_rooms data/room_v4            # dry run: what would be removed, and the saving
    python -m force_data.trim_rooms data/room_v4 --apply

Training reads only <data>/cache_v2 (rgb / depth / inst of every usable view), so the per-room copies in
scene_*.npz are a backup. This rewrites each training room's file without rgb, depth and inst, keeping everything
else: spec_json, xml, qpos, K, T_wc, labels, motion tags (all a relabel, re-tag or re-render needs). Validation and
test rooms (seeds 1600-1999) keep their images, so test-room figures work without re-rendering.
Refuses to run unless the cache exists and was built from exactly these rooms. Afterwards the cache cannot be rebuilt
from the trimmed rooms (data_rooms.build says so); re-render them from their spec / xml if ever needed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

IMAGES = ("rgb", "depth", "inst")
KEEP_SEEDS = range(1600, 2000)          # val + test rooms keep their images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    from force_net.data import CACHE
    files = sorted(glob.glob(f"{a.data}/scene_*.npz"))
    cache = Path(a.data) / CACHE
    meta = cache / "meta.json"
    assert meta.exists(), f"no cache at {cache}: build it first (python -m force_net.data {a.data})"
    m = json.loads(meta.read_text())
    assert m["n_rooms"] == len(files), f"cache has {m['n_rooms']} rooms, folder has {len(files)}: rebuild the cache first"
    cached = set(np.unique(np.load(cache / "seed.npy")).tolist())
    todo, before, n_keep, n_done = [], 0, 0, 0
    for f in files:
        s = int(Path(f).stem.split("_")[1])
        if s in KEEP_SEEDS:
            n_keep += 1
            continue
        z = np.load(f)
        if not any(k in z.files for k in IMAGES):
            n_done += 1
            continue
        if s not in cached:                      # no usable view was cached: keep its images
            n_keep += 1
            continue
        todo.append(f)
        before += os.path.getsize(f)
    print(f"{len(files)} rooms: {len(todo)} to trim, {n_keep} kept whole (val/test, or not in the cache), "
          f"{n_done} already trimmed; "
          f"their files total {before / 1e9:.1f} GB now")
    if not a.apply:
        print("dry run; add --apply to trim")
        return
    after = 0
    for k, f in enumerate(todo):
        z = np.load(f)
        arrs = {n: z[n] for n in z.files if n not in IMAGES}
        tmp = Path(f).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrs)
        os.replace(tmp, f)
        after += os.path.getsize(f)
        if k % 500 == 0:
            print(f"  {k + 1}/{len(todo)}", flush=True)
    print(f"trimmed {len(todo)} rooms: {before / 1e9:.1f} GB -> {after / 1e9:.1f} GB")


if __name__ == "__main__":
    main()

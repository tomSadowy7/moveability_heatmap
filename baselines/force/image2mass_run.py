"""Image2Mass baseline (Standley et al., ICCV 2017; third_party/image2mass) on our object close-ups.

Runs in the Python 3.5 env (the released models store Python 3.5 bytecode in their Lambda layers):

    python baselines/force/image2mass_run.py \
        --scenes data/siphy_rooms_sample40/scenes --out data/siphy_rooms_sample40/results/image2mass_mass.json

Inputs per object: the close-up SiPhy uses (baselines.force.siphy_prepare: the test camera turned and zoomed onto
the object, everything but the object replaced by white, as in Image2Mass's product photos) and the object's TRUE size
as it rests (gt.jsonl size_m, world-axis extent), in inches, largest first (product-listing order; Image2Mass uses
the dimensions both as given and sorted). Model: the released shape-aware model (predict_mass.py's default).
Output: {object name: mass in kg} (the model predicts pounds). Score with
python -m baselines.force.vlm_score --masses <this file>.
Plain Python 3.5: no f-strings, no project imports.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LB = 0.45359237
INCH = 0.0254


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True, help="siphy_prepare output: <scenes>/<name>/images/<name>_00.png")
    ap.add_argument("--gt", default=os.path.join(REPO, "data/vlm_baseline/gt.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--image2mass", default=os.path.join(REPO, "third_party/image2mass"))
    a = ap.parse_args()
    scenes, out, gt = os.path.abspath(a.scenes), os.path.abspath(a.out), os.path.abspath(a.gt)
    objs = {}
    for line in open(gt):
        v = json.loads(line)
        for o in v["objects"]:
            objs["%s_%02d" % (v["key"], o["id"])] = o
    names = sorted(n for n in os.listdir(scenes) if n in objs)
    print("%d objects in %s" % (len(names), scenes))

    os.chdir(a.image2mass)                       # the released code loads models/ and pklzs/ relative to its folder
    sys.path.insert(0, a.image2mass)
    from model_wrapper import ComplexModel
    model = ComplexModel()

    res, failed, t0 = {}, [], time.time()
    for i, n in enumerate(names):
        rgba = np.array(Image.open(os.path.join(scenes, n, "images", n + "_00.png")))
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
        img = (rgba[..., :3] * alpha + 255.0 * (1 - alpha)).round().astype(np.uint8)      # white background
        dims = sorted([max(d, 1e-3) / INCH for d in objs[n]["size_m"]], reverse=True)
        try:                    # a degenerate input can make the model's density lookup fail: skip that object
            lb = float(model.predict((img, tuple(dims))))
        except Exception as e:
            lb = float("nan")
            print("  %s: model failed (%s), skipped" % (n, type(e).__name__))
        if not np.isfinite(lb):
            failed.append(n)
            continue
        res[n] = lb * LB
        if i % 10 == 0 or i == len(names) - 1:
            print("  %d/%d  %s: %.3f kg (true %.3f)  %.1f s/object" % (i + 1, len(names), n, res[n],
                                                                      objs[n]["mass_kg"], (time.time() - t0) / (i + 1)))
            sys.stdout.flush()
    if not os.path.isdir(os.path.dirname(out)):
        os.makedirs(os.path.dirname(out))
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote %s: %d objects, %d skipped (no usable prediction): %s" % (out, len(res), len(failed),
                                                                           ", ".join(failed) or "-"))


if __name__ == "__main__":
    main()

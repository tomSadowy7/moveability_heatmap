"""Our model as a mass estimator: per-object mass from a run trained with `train_rooms --target mass` (or the mass
head of a `--target both` run).

    python -m baselines.force.ours_mass --run runs/room_v4/mass_j \
        --dir data/vlm_baseline_v4 --data data/room_v4 --out data/siphy_rooms_v4/results/ours_mass.json

Same read-out as our force predictions in the baseline table (vlm_score.ours_per_object): the median over the object's
pixels of the predicted median, here in kg. Written like the other mass baselines ({<key>_<id:02d>: kg}), so
compare_all scores it both ways:
  mass vs mass      against the true mass, next to SiPhy / Image2Mass / VoMP (the mass table)
  mass -> force     through the same slide/tip conversion the mass baselines get (true friction, true size), next to
                    our force model: learning the force directly vs learning mass and applying physics
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a train_rooms run trained with --target mass or both")
    ap.add_argument("--dir", default="data/vlm_baseline_v4", help="the VLM-baseline views (gt.jsonl)")
    ap.add_argument("--data", default="data/room_v4")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    args = json.loads((Path(a.run) / "args.json").read_text())
    assert args.get("target") in ("mass", "both"), f"{a.run} was not trained with --target mass / both"

    import torch

    import baselines.force.vlm_score as vs
    from force_net.data import load
    from force_net.evaluate import QS
    vs.QI = QS.index(0.5)
    views = [json.loads(l) for l in open(Path(a.dir) / "gt.jsonl")]
    which = "mass" if args["target"] == "both" else "force"      # a both-run: read its mass head
    P = vs.ours_per_object(Path(a.run), views, load(a.data), torch.device("cuda"), which=which)
    out = {f"{k.split('/')[0]}_{int(k.split('/')[1]):02d}": m for k, m in P.items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out}: {len(out)} objects")


if __name__ == "__main__":
    main()

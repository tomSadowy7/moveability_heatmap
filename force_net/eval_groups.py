"""Re-score finished room runs on the test split with the current evaluation groups (train_rooms.evaluate), e.g. the
textured-vs-painted and tip/roll-vs-slide breakdowns added after those runs trained. New runs get them automatically.

    python -m force_net.eval_groups runs/room_v3/06_dinov2s_rgb runs/room_v3/07_experts_ranges_dino \
        runs/room_v3/08_experts_free_dino

Writes <run>/metrics_test.json (overwrites it: same metrics as before, plus the new groups) and prints a table of the
median error factor and the fraction within x2 per group. Needs data/room_v3/cache_v2/obj_friction.npy for the motion
groups (python -m force_net.data data/room_v3 --add-friction).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from force_net.data import load
from force_net.train import evaluate, split
from force_net.evaluate import build

GROUPS = ("household", "seen_assets", "heldout_assets", "household_textured", "household_painted",
          "heldout_textured", "heldout_painted", "household_slide", "household_tiproll", "heldout_slide",
          "heldout_tiproll")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data/room_v3")
    a = ap.parse_args()
    D = load(a.data)
    _, _, te = split(D["seed"])
    dev = torch.device("cuda")
    table = {}
    for r in map(Path, a.runs):
        model, data, args, sub = build(r, D, te, dev)
        res = evaluate(model, data, sub, np.arange(len(te)), args.get("w_static", 0.2),
                       head=args.get("head", "lognormal"))
        (r / "metrics_test.json").write_text(json.dumps(res, indent=1))
        table[r.name] = res
        del model, data
        torch.cuda.empty_cache()
        print(f"scored {r.name}", flush=True)
    names = list(table)
    print(f"\n{'group':22s} {'pixels':>9s} " + " ".join(f"{n[:22]:>22s}" for n in names))
    print(f"{'':22s} {'':>9s} " + " ".join(f"{'median err  within x2':>22s}" for _ in names))
    for g in GROUPS:
        first = table[names[0]].get(g, {})
        if "med_err_doublings" not in first:
            continue
        cells = []
        for n in names:
            x = table[n].get(g, {})
            cells.append(f"x{2 ** x['med_err_doublings']:.2f}  {x['within_x2']:6.0%}" if "med_err_doublings" in x
                         else "-")
        print(f"{g:22s} {first['n_pix']:9d} " + " ".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main()

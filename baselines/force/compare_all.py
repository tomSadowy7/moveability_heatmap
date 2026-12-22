"""One table: our best model vs the VLM baselines vs the mass-literature baselines, by motion and by appearance.

    python -m baselines.force.compare_all                                    # all test views
    python -m baselines.force.compare_all --objects data/siphy_rooms_sample40/objects.jsonl \
        --masses-dir data/siphy_rooms_sample40/results                                    # the 40-object sample

Methods (each included if its answers / predictions exist):
  ours                    --run (default 08_experts_free_dino): median over the object's pixels of the median force
  Qwen3-VL-8B  x6         open / marked x no info / mass+fric / privileged (+ size, CoM height) (vlm_run.py;
                          <dir>/responses_*.jsonl)
  InternVL3-8B, GLM-4.1V  open and marked, no info  (the same prompt; vlm_run.py --model ...)
  SiPhy, Image2Mass, VoMP predicted mass -> 0.4 m g, and -> min(0.4 m g, m g b/h) with the true b, h ("slide/tip")
Objects: household objects that move within 0.02-200 N (furniture is left out: no mass baseline covers it).
Groups:
  seen / held-out         asset in training rooms or not
  slide / tip / roll      TRUE motion at the label force: the simulator's tags, or a replay for room_v3 (baselines.force.motion_labels;
                          data/vlm_baseline/motion.json); objects whose replay did not move are left out of these three
  HILO / not HILO         HILO objects are untextured scans painted one flat colour we chose from their material;
                          the rest (ABO, YCB, ASOS) carry their real textures
Cell: median |error| factor (2^median|log2 pred/true|) over the objects the method answered, and % within x2.
found: % of objects answered (open-mode VLMs must locate the object; a miss is not scored).
Writes runs/baselines/compare_all[_<sample>].{json,md}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from baselines.force.vlm_score import G, MU, force_of, match_open, num, parse

VLMS = [("Qwen3-VL-8B-Instruct", "open", "none"), ("Qwen3-VL-8B-Instruct", "open", "given"),
        ("Qwen3-VL-8B-Instruct", "marked", "none"), ("Qwen3-VL-8B-Instruct", "marked", "given"),
        ("Qwen3-VL-8B-Instruct", "open", "privileged"), ("Qwen3-VL-8B-Instruct", "marked", "privileged"),
        ("InternVL3-8B-hf", "open", "none"), ("InternVL3-8B-hf", "marked", "none"),
        ("GLM-4.1V-9B-Thinking", "open", "none"), ("GLM-4.1V-9B-Thinking", "marked", "none"),
        ("claude-opus-5-5", "open", "none"), ("gpt-6.2-sol", "open", "none"), ("claude-opus-5-5", "marked", "none")]
MASS_FILES = [("SiPhy", "siphy_mass_qwen.json"), ("SiPhy (GPT)", "siphy_mass_openai.json"),
              ("Image2Mass", "image2mass_mass.json"), ("VoMP", "vomp_mass.json"),
              ("ours, mass head", "ours_mass.json"),            # baselines.force.ours_mass (--target mass run)
              ("ours, force+mass (mass head)", "ours_mass_both.json")]   # the same, mass head of the --target both run
GROUPS = ["all", "seen", "held-out", "slide", "tip", "roll", "HILO", "not HILO"]


def vlm_preds(path, mode, views, iou_thr=0.3):
    A = {json.loads(l)["key"]: parse(json.loads(l)["response"]) for l in open(path)}
    P = {}
    for v in views:
        items = [x for x in A.get(v["key"], []) if isinstance(x, dict)]
        if mode == "open":
            got, _ = match_open(v, items, iou_thr)
        else:
            got = {}
            for x in items:
                i = num(x.get("id"))
                if i is not None and int(i) not in got:
                    got[int(i)] = x
        for o in v["objects"]:
            it = got.get(o["id"])
            P[f"{v['key']}/{o['id']}"] = None if it is None or v["key"] not in A else force_of(it)
    return P, len(set(A) & {v["key"] for v in views})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/vlm_baseline")
    ap.add_argument("--run", default="runs/room_v3/08_experts_free_dino")
    ap.add_argument("--masses-dir", default="data/siphy_rooms/results")
    ap.add_argument("--objects", default=None, help="score only these objects (objects.jsonl from siphy_prepare)")
    ap.add_argument("--data", default="data/room_v3", help="only needed if our predictions are not cached yet")
    ap.add_argument("--tag", default=None, help="output name suffix (default: the --objects sample's folder name)")
    a = ap.parse_args()
    root = Path(a.dir)
    views = [json.loads(l) for l in open(root / "gt.jsonl")]
    only = None if a.objects is None else {(r["key"], r["id"]) for r in map(json.loads, open(a.objects))}
    motion_path = root / "motion.json"
    motion = json.loads(motion_path.read_text()) if motion_path.exists() else None
    if motion is None:
        print(f"no {motion_path}: run python -m baselines.force.motion_labels for the slide/tip/roll groups")

    objs = []                                   # (key, object, groups)
    for v in views:
        for o in v["objects"]:
            if o["true_N"] is None or o["role"] != "household" or (only and (v["key"], o["id"]) not in only):
                continue
            g = ["all", "held-out" if o["heldout"] else "seen", "HILO" if o["source"] == "hilo" else "not HILO"]
            cls = (motion or {}).get(f"{v['seed']}/{o['inst']}", {}).get("cls")
            if cls in ("slide", "tip", "roll"):
                g.append(cls)
            objs.append((f"{v['key']}/{o['id']}", o, g))

    pred, masses = {}, {}
    cache = root / f"ours_{Path(a.run).name}.json"
    if not cache.exists():
        import torch

        import baselines.force.vlm_score as vs
        from force_net.data import load
        from force_net.evaluate import QS
        vs.QI = QS.index(0.5)
        cache.write_text(json.dumps(vs.ours_per_object(Path(a.run), views, load(a.data), torch.device("cuda"))))
    pred[f"ours ({Path(a.run).name})"] = json.loads(cache.read_text())
    for model, mode, info in VLMS:
        p = root / f"responses_{model}_{mode}_{info}.jsonl"
        if not p.exists():
            print(f"skipping {model} {mode} {info}: no {p}")
            continue
        P, n = vlm_preds(p, mode, views)
        if n < len(views):
            print(f"note: {p.name} answers {n} of {len(views)} views (run unfinished?)")
        pred[f"{model.split('-hf')[0]}, {mode}, " + {"none": "no info", "given": "mass+fric",
                                                              "privileged": "mass+fric+size+CoM"}[info]] = P
    tip_per_kg = lambda o: G * (min(o["size_m"][:2]) / 2) / max(o["com_height_m"], 1e-3)
    for name, fn in MASS_FILES:
        p = Path(a.masses_dir) / fn
        if not p.exists():
            print(f"skipping {name}: no {p}")
            continue
        M = json.loads(p.read_text())
        masses[name] = M
        m_of = {k: (None if M.get(f"{k.split('/')[0]}_{int(k.split('/')[1]):02d}") is None
                    else float(np.mean(M[f"{k.split('/')[0]}_{int(k.split('/')[1]):02d}"]))) for k, _, _ in objs}
        pred[f"{name} mass -> 0.4 m g"] = {k: None if m_of[k] is None else MU * m_of[k] * G for k, _, _ in objs}
        pred[f"{name} mass -> slide/tip"] = {k: None if m_of[k] is None else m_of[k] * min(MU * G, tip_per_kg(o))
                                             for k, o, _ in objs}

    lf = lambda p, t: abs(np.log2(np.clip(p, 0.02, FCAP) / t))
    n_in = {g: sum(g in gs for _, _, gs in objs) for g in GROUPS}
    table = {}
    for name, P in pred.items():
        row = {"found": float(np.mean([P.get(k) is not None for k, _, _ in objs]))}
        for g in GROUPS:
            e = np.array([lf(P[k], o["true_N"]) for k, o, gs in objs if g in gs and P.get(k) is not None])
            row[g] = None if not len(e) else dict(n=len(e), err=float(2 ** np.median(e)), within2=float(np.mean(e <= 1)))
        table[name] = row

    tag = f"_{a.tag}" if a.tag else ("" if a.objects is None else f"_{Path(a.objects).parent.name}")
    out = Path("runs/baselines") / f"compare_all{tag}"
    cell = lambda r: "-" if r is None else f"x{r['err']:.2f} ({100 * r['within2']:.0f}%)"
    lines = [f"Household objects that move (n = {n_in['all']}"
             + ("" if a.objects is None else f", sample {a.objects}") + "). Cell: median error factor (% within x2).",
             "", "| method | found | " + " | ".join(f"{g} (n={n_in[g]})" for g in GROUPS) + " |",
             "|---" * (len(GROUPS) + 2) + "|"]
    for name, row in table.items():
        lines.append(f"| {name} | {100 * row['found']:.0f}% | " + " | ".join(cell(row[g]) for g in GROUPS) + " |")
    # mass vs mass: every mass method against the true mass, on the same objects (their own task)
    ln2 = lambda m, t: abs(np.log2(max(m, 1e-4) / t))
    mgroups = ["all", "seen", "held-out", "HILO", "not HILO"]
    lines += ["", "Mass (kg) vs true mass, same objects. Cell: median error factor (% within x2); MnRE = mean of "
              "min(pred/true, true/pred), higher is better.", "",
              "| method | found | " + " | ".join(mgroups) + " | MnRE | ALDE |", "|---" * (len(mgroups) + 4) + "|"]
    for name, M in masses.items():
        get = lambda k: M.get(f"{k.split('/')[0]}_{int(k.split('/')[1]):02d}")
        cells, mn, al = [], [], []
        for g in mgroups:
            S = [(max(float(np.mean(get(k))), 1e-4), o["mass_kg"]) for k, o, gs in objs if g in gs and get(k) is not None]
            e = np.array([ln2(m, t) for m, t in S])
            cells.append("-" if not len(e) else f"x{2 ** np.median(e):.2f} ({100 * np.mean(e <= 1):.0f}%)")
            if g == "all" and S:
                mn = [min(m / t, t / m) for m, t in S]; al = [abs(np.log(m / t)) for m, t in S]
        found = np.mean([get(k) is not None for k, _, _ in objs])
        lines.append(f"| {name} | {100 * found:.0f}% | " + " | ".join(cells)
                     + f" | {np.mean(mn):.2f} | {np.mean(al):.2f} |")
    md = "\n".join(lines)
    print("\n" + md)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out}.md").write_text(md + "\n")
    Path(f"{out}.json").write_text(json.dumps(dict(objects=a.objects, n=n_in, methods=table), indent=1))
    print(f"\nwrote {out}.md / .json")


FCAP = 400.0

if __name__ == "__main__":
    main()

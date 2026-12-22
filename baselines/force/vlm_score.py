"""Step 3 of the VLM baseline: parse the answers, match them to the real objects, score against our models.

    python -m baselines.force.vlm_score --vlm Qwen3-VL-8B-Instruct \
        --runs runs/room_v3/06_dinov2s_rgb runs/room_v3/08_experts_free_dino

Methods scored, each on the same views (data/vlm_baseline/gt.jsonl), from whichever answer files exist:
  VLM open,   no info      plain image; its boxes are matched to the real objects (Hungarian on box IoU >= --iou)
  VLM open,   mass+fric    + a list of the objects' names with their true mass and friction (no locations)
  VLM marked, no info      numbered outlines; answers matched by number
  VLM marked, mass+fric    + each numbered object's true mass and friction
  VLM ..., privileged      + true size and centre-of-mass height
  mu * m * g (true)        force = true friction * true mass * 9.81: sliding physics with perfect knowledge
  slide/tip physics (true) force = min(mu m g, m g b / h), b = half the narrower footprint, h = centre-of-mass height:
                           quasi-static sliding or tipping with perfect knowledge (no rolling)
  <X> mass -> 0.4 m g      a mass baseline (--masses: SiPhy, Image2Mass, VoMP; {object: kg} or {object: [lo, hi]},
                           range -> midpoint) as sliding with friction 0.4 (the middle of the simulator's range)
  <X> mass -> slide/tip    the same mass in min(0.4 m g, m g b / h) with the TRUE b and h (a tipping-aware use of it)
                           mass err = the baseline's median |error| factor on mass itself; ADE/ALDE/APE/MnRE = the
                           mass-literature metrics (mean |m-t| kg, mean |ln m/t|, mean |m-t|/t, mean min(m/t, t/m))
  ours: <run>              our model, median over the object's pixels of the predicted median force
--objects <objects.jsonl>  scores only those objects (e.g. the 40-object sample in data/siphy_rooms_sample40).
Per group (household seen / held-out / tip-roll / slide / furniture), on objects that move within 0.02-200 N (true_N
set); tip/roll = true force < 0.5 mu m g, slide = >= 0.75 mu m g (as train_rooms.motion_proxy):
  found     % of objects the method gave a force for (VLM open: matched a box; marked: answered the number)
  err       median |error| factor over found objects;  within2: fraction within x2
  err_all   median |error| factor over all objects, missed ones filled with the median training force of their group
  ours_same our model (first --runs) on exactly the objects this method found, for a like-for-like comparison
"null" (won't move) answers count as 400 N. Writes runs/baselines/vlm_<model>/summary.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

G, FNEVER, MU = 9.81, 400.0, 0.4


def parse(text):
    """The JSON list in a VLM answer (tolerates code fences, prose, and a truncated last entry). Reasoning models
    (GLM-4.1V-Thinking): only the text after </think> counts; a reply cut off while still thinking has no answer."""
    if "<think>" in text:
        if "</think>" not in text:
            return []
        text = text.split("</think>", 1)[1]
    text = text.replace("<answer>", "").replace("</answer>", "")
    t = re.sub(r"```(?:json)?", "", text)
    i, j = t.find("["), t.rfind("]")
    if i >= 0 and j > i:
        try:
            return json.loads(t[i:j + 1])
        except json.JSONDecodeError:
            pass
    items = []
    for m in re.finditer(r"\{[^{}]*\}", t[i if i >= 0 else 0:]):
        try:
            items.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            pass
    return items


def num(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    ar = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)
    return inter / (ar(a) + ar(b) - inter)


def force_of(item, use_mass=False):
    if "force_N" in item and item["force_N"] is None:
        return FNEVER
    f = num(item.get("force_N"))
    return None if f is None else max(f, 0.01)


def match_open(view, items, thr):
    """{object id: answer item} via Hungarian matching on box IoU (VLM boxes are 0-1000 relative -> 256 px)."""
    boxes = []
    for it in items:
        b = it.get("bbox_2d") if isinstance(it, dict) else None
        if isinstance(b, list) and len(b) == 4 and all(num(x) is not None for x in b):
            boxes.append(([float(x) * 256 / 1000 for x in b], it))
    objs = view["objects"]
    if not boxes or not objs:
        return {}, len(boxes)
    M = np.array([[iou(p, o["box"]) for o in objs] for p, _ in boxes])
    r, c = linear_sum_assignment(-M)
    got = {objs[j]["id"]: boxes[i][1] for i, j in zip(r, c) if M[i, j] >= thr}
    return got, len(boxes)


def ours_per_object(run, views, D, dev, which="force"):
    """Our model's per-object prediction (median over the object's pixels of the median force) on these views.
    which="mass": the mass head of a --target both run (kg)."""
    import torch

    from force_net import heads
    from force_net.train import split
    from force_net.evaluate import build, predict
    _, _, te = split(D["seed"])
    model, data, args, sub = build(run, D, te, dev)
    if which != "force":
        model.which = which
    head = args.get("head", "lognormal")
    res = {}
    pos = [v["te_pos"] for v in views]
    for i in range(0, len(pos), 32):
        q, _ = predict(model, data, head, pos[i:i + 32])
        for j, v in enumerate(views[i:i + 32]):
            inst = sub["inst"][v["te_pos"]]
            for o in v["objects"]:
                med = q[j][QI][inst == o["inst"]]
                res[f"{v['key']}/{o['id']}"] = float(np.exp(np.median(np.log(np.nan_to_num(med, nan=FNEVER)))))
    del model, data
    torch.cuda.empty_cache()
    return res


QI = 0


def main():
    global QI
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", default="Qwen3-VL-8B-Instruct")
    ap.add_argument("--dir", default="data/vlm_baseline")
    ap.add_argument("--data", default="data/room_v3")
    ap.add_argument("--runs", nargs="*", default=["runs/room_v3/08_experts_free_dino", "runs/room_v3/06_dinov2s_rgb"])
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--masses", nargs="*", default=None,
                    help="mass-baseline files (siphy_mass_<llm>.json, image2mass_mass.json, vomp_mass.json); "
                         "default: every *.json in data/siphy_rooms/results")
    ap.add_argument("--objects", default=None, help="score only these objects (objects.jsonl from siphy_prepare)")
    a = ap.parse_args()
    if a.masses is None:
        a.masses = sorted(str(p) for p in Path("data/siphy_rooms/results").glob("*.json"))
    only = None if a.objects is None else {(r["key"], r["id"]) for r in map(json.loads, open(a.objects))}
    root = Path(a.dir)
    views = {json.loads(l)["key"]: json.loads(l) for l in open(root / "gt.jsonl")}

    # answers
    answers = {}
    for mode in ("open", "marked"):
        for info in ("none", "given", "privileged"):
            p = root / f"responses_{a.vlm}_{mode}_{info}.jsonl"
            if p.exists():
                answers[(mode, info)] = {json.loads(l)["key"]: parse(json.loads(l)["response"]) for l in open(p)}
    keys = sorted(set(views) & set.intersection(*[set(v) for v in answers.values()])) if answers else sorted(views)
    vs = [views[k] for k in keys]
    print(f"{len(vs)} views answered by every variant ({', '.join(f'{m} {i}: {len(v)}' for (m, i), v in answers.items())})")

    # predictions per object: method -> {"key/id": force or None}
    pred = {}
    n_boxes = {}
    for (mode, info), A in answers.items():
        name = f"VLM {mode}, " + {"none": "no info", "given": "mass+fric", "privileged": "privileged"}[info]
        pred[name] = {}
        n_boxes[name] = 0
        for v in vs:
            items = [x for x in A[v["key"]] if isinstance(x, dict)]
            if mode == "open":
                got, nb = match_open(v, items, a.iou)
                n_boxes[name] += nb
            else:
                got = {}
                for x in items:
                    i = num(x.get("id"))
                    if i is not None and int(i) not in got:
                        got[int(i)] = x
            for o in v["objects"]:
                it = got.get(o["id"])
                pred[name][f"{v['key']}/{o['id']}"] = None if it is None else force_of(it, False)
    pred["mu * m * g (true)"] = {f"{v['key']}/{o['id']}": float(np.clip(o["friction"] * o["mass_kg"] * G, 0.02, 200))
                                 for v in vs for o in v["objects"]}
    tip_per_kg = lambda o: G * (min(o["size_m"][:2]) / 2) / max(o["com_height_m"], 1e-3)    # tipping force / mass
    tipf = lambda o: o["mass_kg"] * tip_per_kg(o)
    # mass baselines: mass (a range [low, high] -> its midpoint, as NeRF2Physics scores SiPhy) -> force, with mu = 0.4
    # (the middle of the simulator's friction range; none of them predicts friction)
    masses = {}
    for p in a.masses:
        P = json.loads(Path(p).read_text())
        stem = Path(p).stem
        base = (f"SiPhy ({stem.removeprefix('siphy_mass_')})" if stem.startswith("siphy_mass_") else
                {"image2mass_mass": "Image2Mass", "vomp_mass": "VoMP"}.get(stem, stem))
        m_of = {}
        for v in vs:
            for o in v["objects"]:
                r = P.get(f"{v['key']}_{o['id']:02d}")
                m_of[f"{v['key']}/{o['id']}"] = None if r is None else float(np.mean(r))
        for how, f in (("0.4 m g", lambda m, o: MU * m * G), ("slide/tip", lambda m, o: m * min(MU * G, tip_per_kg(o)))):
            name = f"{base} mass -> {how}"
            masses[name] = m_of
            pred[name] = {k: None if m_of[k] is None else float(np.clip(f(m_of[k], o), 0.02, 200))
                          for v in vs for o in v["objects"] for k in [f"{v['key']}/{o['id']}"]}
    pred["slide/tip physics (true)"] = {
        f"{v['key']}/{o['id']}": float(np.clip(min(o["friction"] * o["mass_kg"] * G, tipf(o)), 0.02, 200))
        for v in vs for o in v["objects"]}

    from force_net.data import load
    from force_net.train import split
    D = load(a.data)
    if a.runs:
        import torch
        from force_net.evaluate import QS
        QI = QS.index(0.5)
        dev = torch.device("cuda")
        for r in a.runs:
            cache = root / f"ours_{Path(r).name}.json"
            if cache.exists():
                ours = json.loads(cache.read_text())
            else:
                ours = ours_per_object(Path(r), [views[k] for k in sorted(views)], D, dev)
                cache.write_text(json.dumps(ours))
            pred[f"ours: {Path(r).name}"] = {k: ours[k] for k in pred["mu * m * g (true)"]}
    ref = f"ours: {Path(a.runs[0]).name}" if a.runs else None

    # default for missed objects: median training force of household / furniture
    tr, _, _ = split(D["seed"])
    kind, role = np.asarray(D["obj_kind"]), np.asarray(D["obj_role"])
    mid = np.exp((np.asarray(D["obj_log_lo"]) + np.asarray(D["obj_log_hi"])) / 2)
    seeds, offs = np.asarray(D["seed"]), np.asarray(D["obj_off"])
    room_off = np.unique(np.stack([offs, seeds], 1), axis=0)                 # (offset, seed) per room, by offset
    ends = np.append(room_off[1:, 0], len(kind))
    train_rooms = set(np.unique(seeds[tr]).tolist())
    tr_obj = np.zeros(len(kind), bool)
    for (o0, s), o1 in zip(room_off, ends):
        tr_obj[o0:o1] = int(s) in train_rooms
    default = {0: float(np.median(mid[tr_obj & (kind == 0) & (role == 0)])),
               1: float(np.median(mid[tr_obj & (kind == 0) & (role != 0)]))}

    objs = [(f"{v['key']}/{o['id']}", o) for v in vs for o in v["objects"]
            if o["true_N"] is not None and (only is None or (v["key"], o["id"]) in only)]
    ratio = lambda o: o["true_N"] / (o["friction"] * o["mass_kg"] * G)       # label / sliding force
    groups = {"household seen": lambda o: o["role"] == "household" and not o["heldout"],
              "household held-out": lambda o: o["role"] == "household" and o["heldout"],
              "household tip/roll": lambda o: o["role"] == "household" and ratio(o) < 0.5,
              "household slide": lambda o: o["role"] == "household" and ratio(o) >= 0.75,
              "household all": lambda o: o["role"] == "household",
              "furniture": lambda o: o["role"] != "household"}
    lf = lambda p, t: abs(np.log2(max(p, 0.01) / t))
    summary = {}
    for name, P in pred.items():
        summary[name] = {}
        for g, sel in groups.items():
            S = [(k, o) for k, o in objs if sel(o)]
            found = [(k, o) for k, o in S if P[k] is not None]
            e = np.array([lf(P[k], o["true_N"]) for k, o in found])
            e_all = np.array([lf(P[k] if P[k] is not None else default[0 if o["role"] == "household" else 1], o["true_N"])
                              for k, o in S])
            row = dict(n=len(S), found=len(found) / max(len(S), 1),
                       err=float(2 ** np.median(e)) if len(e) else None,
                       within2=float(np.mean(e <= 1)) if len(e) else None, err_all=float(2 ** np.median(e_all)))
            if ref and name != ref and len(found):
                row["ours_same"] = float(2 ** np.median([lf(pred[ref][k], o["true_N"]) for k, o in found]))
            if name in masses and len(found):
                m = np.array([max(masses[name][k], 1e-4) for k, _ in found])
                t = np.array([o["mass_kg"] for _, o in found])
                row.update(mass_err=float(2 ** np.median(np.abs(np.log2(m / t)))), ADE=float(np.mean(np.abs(m - t))),
                           ALDE=float(np.mean(np.abs(np.log(m / t)))), APE=float(np.mean(np.abs(m - t) / t)),
                           MnRE=float(np.mean(np.minimum(m / t, t / m))))
            summary[name][g] = row

    out = Path("runs/baselines") / (f"vlm_{a.vlm}" + ("" if a.objects is None else f"_{Path(a.objects).parent.name}"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(vlm=a.vlm, iou=a.iou, n_views=len(vs), objects=a.objects,
                                                      defaults_N=default, n_boxes_returned=n_boxes, methods=summary),
                                                 indent=1))
    if masses:
        g = "household all"
        print(f"\n== mass metrics, {g} (paper metrics; MnRE higher is better)")
        print(f"   {'method':24s} {'n':>4s} {'ADE kg':>7s} {'ALDE':>6s} {'APE':>6s} {'MnRE':>6s} {'mass err':>9s}")
        for name in masses:
            r = summary[name][g]
            if name.endswith("0.4 m g") and "ADE" in r:
                print(f"   {name.removesuffix(' mass -> 0.4 m g'):24s} {round(r['found'] * r['n']):4d} {r['ADE']:7.2f} "
                      f"{r['ALDE']:6.2f} {r['APE']:6.2f} {r['MnRE']:6.2f} {'x%.2f' % r['mass_err']:>9s}")
    for g in groups:
        if summary[next(iter(summary))][g]["n"] == 0:
            continue
        print(f"\n== {g} (n = {summary[next(iter(summary))][g]['n']} objects)")
        print(f"   {'method':38s} {'found':>6s} {'err':>7s} {'within2':>8s} {'err_all':>8s} {'ours on same':>13s} "
              f"{'mass err':>9s}")
        for name in pred:
            r = summary[name][g]
            fmt = lambda x, s="x{:.2f}": "-" if x is None else s.format(x)
            print(f"   {name:38s} {100 * r['found']:5.0f}% {fmt(r['err']):>7s} {fmt(r['within2'], '{:.0%}'):>8s} "
                  f"{fmt(r['err_all']):>8s} {fmt(r.get('ours_same')):>13s} {fmt(r.get('mass_err')):>9s}")
    print("\nwrote", out / "summary.json")


if __name__ == "__main__":
    main()

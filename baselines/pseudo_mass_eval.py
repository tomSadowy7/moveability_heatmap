"""Can Claude pseudo-label object masses? A blind test in a FRESH Claude session (no conversation, no project memory).

    python -m baselines.pseudo_mass_eval --seed 1                 # 30 HILO + 30 other, names shown
    python -m baselines.pseudo_mass_eval --seed 1 --hide-names    # same objects, image + size only
    python -m baselines.pseudo_mass_eval --score-only runs/baselines/pseudo_mass_eval/seed1_names

Steps:
  1 pack    a new temporary folder OUTSIDE the repo with only image sheets (close-up render, number, name unless
            --hide-names, true dimensions) and the question. Masses, materials and the number -> asset key are never
            written there; the key goes to the run folder in the repo.
  2 run     `claude -p` started in that folder: no conversation, no settings or memory (--setting-sources "",
            --strict-mcp-config, --no-session-persistence), the Read tool only, and reads under the home folder
            denied. Its full transcript (stream-json) is saved.
  3 audit   every tool call in the transcript is listed; the run is rejected if it read anything but the sheets.
  4 score   against the measured masses (HILO / ABO / YCB / ASOS): median error factor, % within x2, MnRE, bias,
            split HILO vs not HILO, plus a recall check: estimates within 3% of the truth (likely remembered, not
            estimated). The three mass baselines are scored on the same assets for reference.
Each run uses the caller's Claude account (about 60 images in one session).
Output: runs/baselines/pseudo_mass_eval/seed<N>_<names|nonames>/ {key.json, transcript.jsonl, estimates.json,
audit.txt, scores.txt, pack/}.
Needs the Claude Code CLI: `claude` on PATH, or set CLAUDE_BIN=/path/to/claude.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

PROMPT = """You are labelling the mass of household objects for a physics dataset.

The files sheet_1.png ... sheet_{n_sheets}.png in this folder show {n} numbered objects (#1 to #{n}). Each tile is a \
rendered close-up of a 3D scan of a real object{name_part}, and its true size (its three extents, largest first, in cm).

Open every sheet with the Read tool and estimate each object's real mass in kilograms, as the physical item would be \
weighed (packaging and contents as they appear; containers may be full, partly used or empty). Use only what you see \
and your own knowledge; there is nothing else to look up.

Answer with only one JSON object mapping every number to a mass in kg, for example:
{{"1": 0.25, "2": 1.1, ...}}
"""


def build_pack(seed, n_per, hide_names, pack, key_path):
    from PIL import Image, ImageDraw, ImageFont

    from asset_curation.library import _by_name
    L = _by_name()
    app = {}
    for line in open(REPO / "data/vlm_baseline/gt.jsonl"):
        v = json.loads(line)
        for o in v["objects"]:
            if o["true_N"] is not None and o["role"] == "household":
                app.setdefault(o["asset"], []).append(f"{v['key']}_{o['id']:02d}")
    rng = random.Random(seed)
    by = lambda s: sorted(a for a in app if L[a]["source"] == s)
    pick = rng.sample(by("hilo"), n_per) + [a for s in ("abo", "ycb", "asos") for a in rng.sample(by(s), n_per // 3)]
    rng.shuffle(pick)
    f = ImageFont.truetype("DejaVuSans.ttf", 13)
    fb = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    key, T, cols, rows = [], 300, 4, 3
    for i, a in enumerate(pick):
        dims = sorted([x * 100 for x in L[a]["extent"]], reverse=True)
        key.append(dict(idx=i + 1, asset=a, name=L[a].get("title") or a, dims_cm=[round(d, 1) for d in dims],
                        appearance=app[a][0]))
    for s in range(0, len(key), cols * rows):
        sheet = Image.new("RGB", (cols * T, rows * (T + 52)), "white")
        d = ImageDraw.Draw(sheet)
        for j, it in enumerate(key[s:s + cols * rows]):
            n = it["appearance"]
            im = Image.open(REPO / f"data/siphy_rooms/scenes/{n}/images/{n}_00.png").convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            bg.alpha_composite(im)
            x, y = (j % cols) * T, (j // cols) * (T + 52)
            sheet.paste(bg.convert("RGB").resize((T - 6, T - 6)), (x + 3, y + 3))
            title = f"#{it['idx']}" + ("" if hide_names else f"  {it['name'][:34]}")
            d.text((x + 6, y + T), title, fill="black", font=fb)
            d.text((x + 6, y + T + 22), " x ".join(f"{c}" for c in it["dims_cm"]) + " cm", fill="black", font=f)
            d.rectangle([x, y, x + T - 1, y + T + 51], outline=(200, 200, 200))
        sheet.save(pack / f"sheet_{s // (cols * rows) + 1}.png")
    n_sheets = len(glob.glob(str(pack / "sheet_*.png")))
    (pack / "PROMPT.txt").write_text(PROMPT.format(
        n=len(key), n_sheets=n_sheets,
        name_part="" if hide_names else ", its name (as listed by the dataset it comes from)"))
    key_path.write_text(json.dumps(key, indent=1))
    return key


def find_claude():
    exe = os.environ.get("CLAUDE_BIN") or shutil.which("claude")
    if not exe:
        raise SystemExit("claude CLI not found: put `claude` on PATH or set CLAUDE_BIN=/path/to/claude")
    return exe


def isolated_cmd(exe, text, model):
    """A fresh, read-only Claude session: no settings, memory, MCP servers or saved session; Read only; the home folder
    (repo, data, memory) unreadable. Run it with cwd = a temporary folder holding only the inputs."""
    home = str(Path.home())
    settings = {"permissions": {"allow": ["Read(./**)"],
                                "deny": [f"Read(/{home}/**)", f"Read({home}/**)", "Read(~/**)"]}}
    cmd = [exe, "-p", text, "--tools", "Read", "--allowedTools", "Read", "--setting-sources", "",
           "--settings", json.dumps(settings), "--strict-mcp-config", "--no-session-persistence",
           "--output-format", "stream-json", "--verbose"]
    return cmd + (["--model", model] if model else [])


def run_claude(pack, out, model):
    exe = find_claude()
    print(f"running a fresh Claude session in {pack} ({exe})", flush=True)
    with open(out / "transcript.jsonl", "w") as f:
        subprocess.run(isolated_cmd(exe, (pack / "PROMPT.txt").read_text(), model), cwd=pack, stdout=f,
                       stderr=subprocess.STDOUT, check=False, timeout=3600)


def audit(out, pack):
    """Every tool call in the transcript; the run is valid only if all were Reads of the sheet images."""
    calls, final, bad = [], None, []
    for line in open(out / "transcript.jsonl"):
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        if m.get("type") == "assistant":
            for c in m.get("message", {}).get("content", []):
                if c.get("type") == "tool_use":
                    calls.append((c["name"], c.get("input", {})))
        if m.get("type") == "result":
            final = m.get("result")
    for name, inp in calls:
        p = inp.get("file_path", "")
        ok = name == "Read" and Path(p).resolve().parent == pack.resolve() and Path(p).name.startswith("sheet_")
        if not ok:
            bad.append((name, inp))
    lines = [f"{len(calls)} tool calls:"] + [f"  {n} {json.dumps(i)}" for n, i in calls]
    lines.append("AUDIT PASSED: only the sheet images were read" if not bad else
                 f"AUDIT FAILED: {len(bad)} calls touched something else: {bad}")
    (out / "audit.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if bad:
        raise SystemExit("audit failed; not scoring")
    if final is None:
        raise SystemExit(f"no final answer in {out / 'transcript.jsonl'}")
    j = re.search(r"\{.*\}", final, re.S)
    est = {int(k): float(v) for k, v in json.loads(j.group(0)).items()}
    (out / "estimates.json").write_text(json.dumps(est, indent=1))
    return est


def score(out, key, est):
    from asset_curation.library import _by_name
    L = _by_name()
    gtm, app = {}, {}
    for line in open(REPO / "data/vlm_baseline/gt.jsonl"):
        v = json.loads(line)
        for o in v["objects"]:
            n = f"{v['key']}_{o['id']:02d}"
            gtm[n] = o["mass_kg"]
            app.setdefault(o["asset"], []).append(n)
    base = {}
    for k, fn in [("SiPhy", "siphy_mass_qwen.json"), ("Image2Mass", "image2mass_mass.json"), ("VoMP", "vomp_mass.json")]:
        p = REPO / "data/siphy_rooms/results" / fn
        if p.exists():
            base[k] = json.loads(p.read_text())
    rows = []
    for it in key:
        a, t = it["asset"], L[it["asset"]]["mass"]
        c = est.get(it["idx"])
        r = dict(idx=it["idx"], asset=a, name=it["name"][:34], src=L[a]["source"], true=t, claude=c,
                 Claude=np.log2(max(c, 1e-4) / t) if c else np.nan)
        for k, P in base.items():          # per appearance (scene masses are scaled), median over the asset's
            rr = [np.mean(P[n]) / gtm[n] for n in app[a] if n in P]
            r[k] = np.log2(np.median(rr)) if rr else np.nan
        rows.append(r)
    methods = ["Claude"] + list(base)
    lines = []

    def stats(sel, label):
        R = [r for r in rows if sel(r)]
        s = f"{label:10s} n={len(R):2d} |"
        for k in methods:
            e = np.array([r[k] for r in R], float)
            e = e[np.isfinite(e)]
            s += f" {k} x{2 ** np.median(np.abs(e)):.2f} ({np.mean(np.abs(e) <= 1):.0%}) MnRE {np.mean(2 ** -np.abs(e)):.2f} |"
        lines.append(s)
    stats(lambda r: True, "all")
    stats(lambda r: r["src"] == "hilo", "HILO")
    stats(lambda r: r["src"] != "hilo", "not HILO")
    for s in ("abo", "ycb", "asos"):
        stats(lambda r, s=s: r["src"] == s, s)
    e = np.array([r["Claude"] for r in rows if np.isfinite(r["Claude"])])
    near = [r for r in rows if np.isfinite(r["Claude"]) and abs(2 ** r["Claude"] - 1) <= 0.03]
    lines.append(f"answered {len(e)}/{len(rows)}; bias (median signed) x{2 ** np.median(e):.2f}; "
                 f"over-estimates {np.mean(e > 0):.0%}")
    lines.append(f"recall check: {len(near)} estimates within 3% of the truth: "
                 + (", ".join(f"#{r['idx']} {r['name']} ({r['src']})" for r in near) or "-"))
    lines.append("\n idx name                               src   true kg  Claude kg  factor")
    for r in sorted(rows, key=lambda r: -abs(r["Claude"]) if np.isfinite(r["Claude"]) else 0):
        f = f"x{2 ** r['Claude']:.2f}" if np.isfinite(r["Claude"]) else "-"
        lines.append(f" {r['idx']:3d} {r['name']:34s} {r['src']:5s} {r['true']:8.3f} {r['claude'] or 0:9.3f}  {f}")
    (out / "scores.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1, help="object sample (seed 0 = the sample scored in-session)")
    ap.add_argument("--per-group", type=int, default=30, help="HILO objects; the same number split over ABO/YCB/ASOS")
    ap.add_argument("--hide-names", action="store_true")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--score-only", default=None, help="re-audit and re-score an existing run folder")
    a = ap.parse_args()
    if a.score_only:
        out = Path(a.score_only)
        key = json.loads((out / "key.json").read_text())
        print((out / "audit.txt").read_text())
        est = {int(k): v for k, v in json.loads((out / "estimates.json").read_text()).items()}
        score(out, key, est)
        return
    out = REPO / "runs/baselines/pseudo_mass_eval" / f"seed{a.seed}_{'nonames' if a.hide_names else 'names'}"
    out.mkdir(parents=True, exist_ok=True)
    pack = Path(tempfile.mkdtemp(prefix="pseudo_mass_pack_"))      # outside the repo and the home folder
    key = build_pack(a.seed, a.per_group, a.hide_names, pack, out / "key.json")
    run_claude(pack, out, a.model)
    est = audit(out, pack)
    shutil.copytree(pack, out / "pack", dirs_exist_ok=True)
    score(out, key, est)
    print("\nwrote", out)


if __name__ == "__main__":
    main()

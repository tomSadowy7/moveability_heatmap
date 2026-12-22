"""Claude Opus 5.5 and GPT-6.2 Sol on the reachability question: same prompt and image as Qwen (baselines/reach/vlm.py), on a random part of the test questions.

    python -m baselines.reach.vlm_api claude        # 400 questions, on your Claude plan
    python -m baselines.reach.vlm_api gpt           # the same 400, on your ChatGPT plan (codex)
    python -m baselines.reach.vlm_api score         # table of all methods on these questions (also runs after each of the two)
    ... claude --open [--n 100]                             # no object positions: plain image, the model has to find the objects itself (boxes, matched
                                                            # like vlm_score.py: IoU >= 0.3); robot text and base dot as before -> results_open.txt, not in the slide table
    ... claude --depth [--n 100]                            # like --open, plus the depth image our network gets (second picture, meters printed on a grid) and
                                                            # the camera's direction and field of view -> results_depth.txt
    ... qwen --depth [--n 100]                              # Qwen3-VL-8B on our own GPU (--open or --depth only; its answers with positions are from reach_vlm.py)
    ... score --depth                                       # only the table again
Options: --n 400, --workers 4. Resumable: every answer is saved as it comes in; after Ctrl+C or a usage limit run the same command again. Half of the questions are open surfaces, half shelves, fixed
random order, so a part of them is a random sample too. One fresh session per question (claude_vlm_run / codex_vlm_run: only the image can be read,
no tools for GPT). Stops after 5 failures in a row.
-> runs/reach_v1/baselines/vlm/{answers_test_<model>.jsonl, results_api.txt}
Claude needs the Claude Code CLI: `claude` on PATH, or set CLAUDE_BIN=/path/to/claude.
GPT needs the Codex CLI: `codex` on PATH, or set CODEX_BIN=/path/to/codex."""
import argparse, json, os, shutil, subprocess, sys, tempfile, threading, time, types
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
M = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(M)]; sys.dont_write_bytecode = True
import numpy as np, baselines.reach.vlm as V
MODEL = dict(claude="claude-opus-5-5", gpt="gpt-6.2-sol"); ALL = dict(MODEL, qwen="Qwen3-VL-8B-Instruct"); OUT = V.OUT; OPEN = DEPTH = False; path = lambda m: OUT / f"answers_test_{'depth_' if OPEN and DEPTH else 'open_' if OPEN else ''}{ALL[m]}.jsonl"


def sample(n):
    Q = V.load(OUT / "test.jsonl"); rng = np.random.default_rng(0); G = [[q for q in Q if (q["lv"] == "high") == s] for s in (False, True)]; G = [[g[i] for i in rng.permutation(len(g))] for g in G]; return [q for p in zip(*G) for q in p][:n]



def open_version(Q):
    """The same questions without the list: plain image (base dot kept), no outlines, no positions. Adds the objects' true boxes for the matching."""
    import baselines.reach.classical as RB
    from PIL import Image, ImageDraw, ImageFont
    from baselines.force.vlm_prepare import UP
    out = []; (OUT / "images/test_open").mkdir(parents=True, exist_ok=True)
    for q in Q:
        z = np.load(RB.D.scene_path(q["lv"], q["seed"])); v = q["view"]; inst = z["inst"][v]; K, T = z["K"][v].astype(float), z["T_wc"][v].astype(float); f = OUT / f"images/test_open/{q['key']}.png"
        if not f.exists():
            im = Image.fromarray(z["rgb"][v]).resize((256 * UP, 256 * UP), Image.NEAREST); c = json.loads((RB.D.OUT / q["lv"] / f"label_{q['seed']:07d}_{q['spot']}.json").read_text())["robots"][q["r"]]["cfg"]; b = (np.array(c["base_pos"]) - T[:3, 3]) @ T[:3, :3]
            if "marked ROBOT BASE" in q["prompt"]: X, Y = UP * (K[0, 0] * b[0] / b[2] + K[0, 2]), UP * (K[1, 1] * b[1] / b[2] + K[1, 2]); d = ImageDraw.Draw(im); d.ellipse([X - 11, Y - 11, X + 11, Y + 11], fill=(255, 0, 255), outline="white", width=3); d.text((X, Y + 12), "ROBOT BASE", fill="white", anchor="mt", font=ImageFont.load_default(size=16), stroke_width=3, stroke_fill="black")
            im.save(f)
        a, x, b = q["prompt"], "For each numbered object, decide whether", "\n\nThe objects are outlined in colour"; assert a.count(x) == 1 and a.count(b) == 1
        text = a[:a.index(b)].replace(x, "Find every separate object you can see in the image, furniture included, and decide for each one whether") + """\n\nAnswer with only a JSON list, one entry per object:
[{"label": "short name", "bbox_2d": [x1, y1, x2, y2], "reachable": <true or false>}, ...]
bbox_2d is the object's bounding box, with coordinates from 0 to 1000 relative to the image width and height."""
        box = lambda i: (lambda y, x: [int(x.min()), int(y.min()), int(x.max()), int(y.max())])(*np.nonzero(inst == i + 1)); q2 = depth_version(q, z, text) if DEPTH else dict(q, prompt=text); out.append(dict(q2, objects=[dict(id=o["id"], box=box(o["i"])) for o in q["objs"]]))
    return out



def depth_version(q, z, text):
    """Adds the depth picture (next to the plain image) and what is needed to read it."""
    from PIL import Image, ImageDraw, ImageFont
    v = q["view"]; f = OUT / f"images/test_open/{q['key']}_depth.png"; D = z["depth"][v].astype(float); K, T = z["K"][v].astype(float), z["T_wc"][v].astype(float)
    if not f.exists():
        U = 4; N = 12; ok = D > 0; lo, hi = np.percentile(D[ok], (1, 99)); g = np.where(ok, 235 - 190 * np.clip((D - lo) / (hi - lo), 0, 1), 0).astype(np.uint8); im = Image.fromarray(g).resize((256 * U, 256 * U), Image.NEAREST).convert("RGB"); d = ImageDraw.Draw(im); ft = ImageFont.load_default(size=19)
        for a in range(N):
            for b in range(N):
                y, x = int((a + .5) * 256 / N), int((b + .5) * 256 / N)
                if ok[y, x]: d.ellipse([U * x - 3, U * y - 3, U * x + 3, U * y + 3], fill=(255, 0, 0)); d.text((U * x, U * y + 5), f"{D[y, x]:.2f}", fill="white", anchor="mt", font=ft, stroke_width=2, stroke_fill="black")
        im.save(f)
    import baselines.reach.classical as RB
    yaw = json.loads((RB.D.OUT / q["lv"] / f"label_{q['seed']:07d}_{q['spot']}.json").read_text())["robots"][q["r"]]["cfg"]["base_yaw"]; w = T[:3, 2]; c, s = np.cos(yaw), np.sin(yaw); w = (c * w[0] + s * w[1], -s * w[0] + c * w[1], w[2])
    say = ", ".join(f"{abs(a):.2f} {m if a >= 0 else n}" for a, (m, n) in zip(w, (("forward", "backward"), ("left", "right"), ("up", "down")))); cut = text.index("\n\nAnswer with only a JSON list"); fov = 2 * np.degrees(np.arctan(128 / K[1, 1]))
    return dict(q, depth=str(f), prompt=text[:cut] + f"""\nThe camera looks in this direction (unit vector in the robot's frame): {say}. Its field of view is {fov:.0f} degrees, horizontally and vertically.

You get two pictures of the same view: the colour image, and a depth image. In the depth image, brighter is closer. The number below each red dot is the depth at the dot in meters, measured along the camera's viewing direction.""" + text[cut:].replace("relative to the image width and height", "relative to the width and height of the colour image"))


def claude_two(q, a, exe):
    """claude_vlm_run.one_view with a second picture: fresh session, may only read the two pictures."""
    from baselines.pseudo_mass_eval import isolated_cmd
    with tempfile.TemporaryDirectory(prefix="claude_vlm_") as tmp:
        tmp = Path(tmp); shutil.copy(OUT / "images" / f"{q['key']}.png", tmp / "image.png"); shutil.copy(q["depth"], tmp / "depth.png"); calls, final, good = [], None, False
        p = subprocess.run(isolated_cmd(exe, q["prompt"] + "\n\nThe colour image is the file image.png in this folder and the depth image is depth.png; open both with the Read tool.", a.model), cwd=tmp, capture_output=True, text=True, timeout=1800)
        for l in p.stdout.splitlines():
            try: m = json.loads(l)
            except ValueError: continue
            if m.get("type") == "assistant": calls += [(c["name"], c.get("input", {})) for c in m["message"]["content"] if c.get("type") == "tool_use"]
            if m.get("type") == "result": final, good = m.get("result"), not m.get("is_error") and m.get("subtype") == "success"
        files = {Path(i.get("file_path", "")).resolve() for _, i in calls}; return q["key"], final, calls, good and all(n == "Read" for n, _ in calls) and files == {(tmp / f).resolve() for f in ("image.png", "depth.png")}


def codex_two(R):
    """codex_vlm_run.one_view with a second picture: adds depth.png to its folder and its command."""
    real, now = subprocess, threading.local()

    def run(cmd, **k): shutil.copy(now.depth, Path(k["cwd"]) / "depth.png"); i = cmd.index("--image"); return real.run(cmd[:i] + ["--image", "image.png", "--image", "depth.png", "-"], **k)
    R.subprocess = types.SimpleNamespace(run=run, TimeoutExpired=real.TimeoutExpired, check_output=real.check_output); view = R.one_view

    def one(q, a, exe): now.depth = q["depth"]; return view(dict(q, prompt=q["prompt"] + "\n\nThe first picture is the colour image, the second is the depth image."), a, exe)
    return one


def ask(who, n, workers):
    if who == "claude": import baselines.claude_vlm_run as R; from baselines.pseudo_mass_eval import find_claude; exe = find_claude()
    else:
        import baselines.codex_vlm_run as R; exe = R.find_codex()
    R.prompt = lambda v, mode, info: v["prompt"]; a = argparse.Namespace(dir=str(OUT.relative_to(M)), mode="open", info="none", model=MODEL[who]); done = {r["key"] for r in V.load(path(who))} if path(who).exists() else set(); todo = [q for q in sample(n) if q["key"] not in done]; todo = open_version(todo) if OPEN else todo; print(f"{MODEL[who]}: {len(todo)} questions to do, {len(done)} done before", flush=True)

    if DEPTH: R.one_view = claude_two if who == "claude" else codex_two(R)

    def one(q):
        t = time.time()
        try:
            r = R.one_view(dict(q, key=("test_open/" if OPEN else "test/") + q["key"]), a, exe); text, ok, why = (r[1], r[3], "") if who == "claude" else (r[0], r[1]["ok"], r[1]["errors"])
        except Exception as e: text, ok, why = None, False, f"{type(e).__name__}: {str(e)[:200]}"
        return q["key"], text, bool(ok and text), why or ("" if ok else str(text)[:200]), time.time() - t
    t0, k, bad, row = time.time(), 0, 0, 0
    def collect(F):
        nonlocal k, bad, row
        for u in as_completed(F):
            if u.cancelled(): continue
            key, text, ok, why, s = u.result(); k += 1
            if ok: row = 0; f.write(json.dumps(dict(key=key, response=text, seconds=round(s, 2))) + "\n"); f.flush()
            else: bad += 1; row += 1; print(f"  failed {key}: {why}", flush=True)
            if row == 5: print("5 failures in a row, stopping (usage limit?). Run the same command again later.", flush=True); [x.cancel() for x in F]
            if k % 10 == 0 or k == len(todo): print(f"  [{time.strftime('%H:%M')}] {k}/{len(todo)}, {bad} failed, about {(time.time() - t0) / k * (len(todo) - k) / 60:.0f} min left", flush=True)

    with open(path(who), "a") as f, ThreadPoolExecutor(workers) as ex:
        F = [ex.submit(one, q) for q in todo]
        try: collect(F)
        except KeyboardInterrupt: [x.cancel() for x in F]; print(f"\nStopped. {sum(1 for _ in open(path(who)))} answers are saved; run the same command again to continue.", flush=True); os._exit(130)      # don't start the waiting questions



def ask_qwen(n):
    done = {r["key"] for r in V.load(path("qwen"))} if path("qwen").exists() else set(); todo = open_version([q for q in sample(n) if q["key"] not in done]); print(f"{ALL['qwen']}: {len(todo)} questions to do, {len(done)} done before", flush=True)
    if not todo: return
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "q.jsonl"; src.write_text("".join(json.dumps(q) + "\n" for q in todo)); subprocess.run([os.environ.get("VLM_PYTHON", sys.executable), "-W", "ignore", str(M / "baselines/reach/vlm_qwen.py"), str(src), str(path("qwen")), str(OUT / "images/test_open")], check=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))


def score(n):
    import baselines.reach.classical as RB
    B = V.B; Q = sample(n); t = json.loads((B / "tuned.json").read_text()); s = tuple(t["setting"]); cut = json.loads((M / "runs/reach_v1/access/results.json").read_text())["cut_net"]; rows = [r for l in open(B / "rows.jsonl") for r in json.loads(l)["rows"]]; net = np.load(B / "ours.npy"); assert len(net) == len(rows); at = {(r["lv"], r["seed"], r["spot"], r["r"], r["i"]): (r, p) for r, p in zip(rows, net)}; L, done, sec = [], {}, {}
    for w in MODEL:
        if path(w).exists(): A = V.load(path(w)); done[w] = {r["key"] for r in A}; sec[w] = [r["seconds"] for r in A]
    for w in done:                                                                     # each model on the questions it got so far, next to the others on the same ones
        O = [(q["key"], o, *at[q["lv"], q["seed"], q["spot"], q["r"], o["i"]]) for q in Q if q["key"] in done[w] for o in q["objs"]]
        if not O: continue
        R = [o[2] for o in O]; y = np.array([r["y"] for r in R]); C = []; note = ""
        for m in [w] + [x for x in MODEL if x != w and done.get(x, set()) >= done[w]] + ["Qwen3-VL-8B-Instruct"]:
            A = V.answers("test", MODEL.get(m, m)); has = np.array([(k, o["id"]) in A for k, o, *_ in O]); C.append((MODEL.get(m, m), np.array([A.get((k, o["id"]), not o["y"]) for k, o, *_ in O]))); note = note or f"answered {100 * has.mean():.1f}% of {len(O)} objects (no answer counts as wrong); {np.mean(sec[w]):.1f} s per question"
        C += [("distance", np.array([r["ratio"] for r in R]) < t["cut"]), ("distance + IK", np.array([r["ik"] for r in R])), ("planner", np.array([r[f"mp_{s[0]}_{s[1]}"] for r in R])), ("ours", np.array([o[3] for o in O]) > cut)]; L.append(f"### {MODEL[w]}: {len(done[w])} questions, {note}\n{RB.table(R, C)}")
    T = "\n\n".join(L); (OUT / "results_api.txt").write_text(T + "\n"); print("\n" + T); J = json.loads((B / "latency.json").read_text()); J.update({w: dict(mean_s=float(np.mean(v)), median_s=float(np.median(v))) for w, v in sec.items() if v}); (B / "latency.json").write_text(json.dumps(J, indent=1))



def score_open(n):
    """Found = objects (in range, the same ones as in the other version) that one of the model's boxes matches; accuracy on those, next to the others on the same ones."""
    import baselines.reach.classical as RB
    from baselines.force.vlm_score import match_open, parse
    global OPEN
    B = V.B; t = json.loads((B / "tuned.json").read_text()); cut = json.loads((M / "runs/reach_v1/access/results.json").read_text())["cut_net"]; rows = [r for l in open(B / "rows.jsonl") for r in json.loads(l)["rows"]]; net = np.load(B / "ours.npy"); at = {(r["lv"], r["seed"], r["spot"], r["r"], r["i"]): (r, p) for r, p in zip(rows, net)}; L = []
    for w in ALL:
        OPEN = True
        if not path(w).exists(): continue
        A = {r["key"]: r for r in V.load(path(w))}; O = []
        for q in open_version([q for q in sample(n) if q["key"] in A]):
            got, _ = match_open(q, [e for e in parse(A[q["key"]]["response"]) if isinstance(e, dict)], .3)
            for o in q["objs"]: e = got.get(o["id"], {}).get("reachable"); e = e if isinstance(e, bool) else {"true": True, "false": False}.get(str(e).lower()); O.append((q["key"], o, e, *at[q["lv"], q["seed"], q["spot"], q["r"], o["i"]]))
        if not O: continue
        OPEN = False; F = [o for o in O if o[2] is not None]; sh = np.array([o[3]["lv"] == "high" for o in O]); has = np.array([o[2] is not None for o in O]); C = [(ALL[w] + (" (RGB + depth)" if DEPTH else " (open)"), np.array([o[2] for o in F]))]
        if path(w).exists() and {o[0] for o in F} <= {r["key"] for r in V.load(path(w))}: P = V.answers("test", ALL[w]); C.append((ALL[w] + " (with positions)", np.array([P.get((k, o["id"]), not o["y"]) for k, o, *_ in F])))
        C += [("distance", np.array([o[3]["ratio"] for o in F]) < t["cut"]), ("distance + IK", np.array([o[3]["ik"] for o in F])), ("ours", np.array([o[4] for o in F]) > cut)]
        L.append(f"### {ALL[w]}, {"RGB + depth image" if DEPTH else "open (no positions)"}: {len({o[0] for o in O})} questions, found open {100 * has[~sh].mean():.0f}%, shelves {100 * has[sh].mean():.0f}% of {len(O)} objects; {np.mean([r['seconds'] for r in A.values()]):.1f} s per question. Accuracy on the found ones:\n" + RB.table([o[3] for o in F], C))
    T = "\n\n".join(L); (OUT / f"results_{'depth' if DEPTH else 'open'}.txt").write_text(T + "\n"); print("\n" + T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("claude", "gpt", "qwen", "score")); ap.add_argument("--n", type=int, default=400); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--open", action="store_true"); ap.add_argument("--depth", action="store_true"); a = ap.parse_args(); DEPTH = a.depth; OPEN = a.open = a.open or a.depth
    if a.what == "qwen" and not a.open: ap.error("qwen needs --open or --depth")
    if a.what == "qwen": ask_qwen(a.n)
    elif a.what != "score": ask(a.what, a.n, a.workers)
    (score_open if a.open else score)(a.n)

"""VLM baselines for reachability: "can this arm put its hand beside object k?", same test objects / robots / views as baselines/reach/classical.py.

  prepare [--split val]   (project env) one question per robot and view -> runs/reach_v1/baselines/vlm/<split>.jsonl + images/<split>/
  run --model M           (VLM env)    answers_<split>_<model>.jsonl, raw text, resumable
  score                   (project env) table next to the other baselines -> runs/reach_v1/baselines/vlm/results.txt

The VLM sees the image (256 -> 768 px) with the asked objects outlined and numbered and the robot's base marked if it is in view. The depth camera and
robot pose our network gets are given as text: each object's position in the robot's frame, its distance from the shoulder, the arm's longest stretch.
The arm itself is not in the picture (it isn't for our network either)."""
import argparse, json, re, sys, time
from pathlib import Path
M = Path(__file__).resolve().parents[2]; B = M / "runs/reach_v1/baselines"; OUT = B / "vlm"
MODELS = ("Qwen/Qwen3-VL-8B-Instruct",)      # InternVL3-8B and GLM-4.1V-9B were tried and dropped (GLM: too slow, 96 of 4,496 questions done); their answer files are kept
PROMPT = """This is a rendered image of a room from a physics simulator. A robot arm will be placed in this room; the arm is NOT drawn in the image.

For each numbered object, decide whether the arm can put its hand right beside the object, as if to push it sideways. "Reachable" means all of:
- the hand (a two-finger gripper) fits next to at least one SIDE of the object, about 1.5 cm away. Touching only its top does not count;
- the arm can hold that pose within its joint limits;
- the arm can move there from its starting pose without hitting the furniture, the shelves, the walls, any other object, or itself.
An object can be close enough and still not be reachable, because something is in the way.

The robot: {arm}, {joints} joints. It is bolted down by its base{mark}. Its shoulder is {sh:.2f} m above its base. The farthest its hand can get from \
the shoulder is {far:.2f} m. The gripper opens {op:.0f} cm wide.
The camera is at {cam} from the robot's base.

The objects are outlined in colour and labelled with a number. Their measured positions from the robot's base (center of the visible part), and the \
distance from the robot's shoulder to the closest visible point:
{listing}

Answer with only a JSON list, one entry per number:
[{{"id": 1, "reachable": <true or false>}}, ...]"""
NAMES = dict(panda="Franka Panda", ur5e="Universal Robots UR5e", ur10e="Universal Robots UR10e", gen3="Kinova Gen3", sawyer="Rethink Sawyer", rizon4="Flexiv Rizon 4", crx5ia="FANUC CRX-5iA", wx250s="Trossen WidowX 250 S", vx300s="Trossen ViperX 300 S",
             lite6="UFACTORY Lite 6", z1="Unitree Z1", piper="AgileX PiPER", l5="ARX L5", xarm7="UFACTORY xArm7", iiwa14="KUKA LBR iiwa 14", yam="I2RT YAM")
short = lambda m: m.split("/")[-1]
load = lambda p: [json.loads(l) for l in open(p)]


def questions(a):
    """One robot spot: the same random view and the same objects as reach_baselines.job."""
    import io, numpy as np, baselines.reach.classical as RB
    from PIL import ImageDraw, ImageFont
    from baselines.force.vlm_prepare import UP, marked_image
    D = RB.D; lv, seed, spot = a; z = dict(np.load(D.scene_path(lv, seed))); q = json.loads((D.OUT / lv / f"label_{seed:07d}_{spot}.json").read_text()); rng = np.random.default_rng([seed, D.LEVELS.index(lv), spot, 77]); v = int(rng.integers(len(z["rgb"]))); P, I, _ = RB.cloud(z, v)
    I = np.where(np.isin(I, np.flatnonzero(z["obj_moved"]) + 1), -1, I); inst = z["inst"][v]; px = np.bincount(inst[inst > 0].ravel(), minlength=len(z["obj_role"]) + 1); K, T = z["K"][v].astype(float), z["T_wc"][v].astype(float); out = []
    for ri, r in enumerate(q["robots"]):
        if "skip" in r or r["cfg"]["family"] in RB.DROP: continue
        rows = [x for x in r["rows"] if px[x["i"] + 1] >= RB.MIN_PX and x["st"] != "far" and (I == x["i"] + 1).sum() >= 5]
        if not rows: continue
        c = r["cfg"]; sh, base, yaw = np.array(r["shoulder"]), np.array(c["base_pos"]), c["base_yaw"]; R = np.array([[np.cos(yaw), np.sin(yaw), 0], [-np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        say = lambda p: "{:.2f} m {}, {:.2f} m {}, {:.2f} m {}".format(*[u for s, (f, g) in zip(R @ (p - base), (("in front", "behind"), ("to the left", "to the right"), ("up", "down"))) for u in (abs(s), f if s >= 0 else g)])
        L, objs = [], []
        for k, x in enumerate(rows, 1):
            V = P[I == x["i"] + 1]; objs.append(dict(id=k, inst=x["i"] + 1)); L.append(f"- object {k}: {say((V.min(0) + V.max(0)) / 2)}; {np.linalg.norm(V - sh, axis=1).min():.2f} m from the shoulder")
        im = marked_image(z["rgb"][v], inst, objs); b = (base - T[:3, 3]) @ T[:3, :3]; mark = " (outside the picture)"
        if b[2] > .05:
            X, Y = UP * (K[0, 0] * b[0] / b[2] + K[0, 2]), UP * (K[1, 1] * b[1] / b[2] + K[1, 2])
            if 0 <= X < 256 * UP and 0 <= Y < 256 * UP:
                d = ImageDraw.Draw(im); d.ellipse([X - 11, Y - 11, X + 11, Y + 11], fill=(255, 0, 255), outline="white", width=3); d.text((X, Y + 12), "ROBOT BASE", fill="white", anchor="mt", font=ImageFont.load_default(size=16), stroke_width=3, stroke_fill="black"); mark = " at the pink dot marked ROBOT BASE"
        key = f"{lv}_{seed:07d}_{spot}_{ri}"; buf = io.BytesIO(); im.save(buf, "PNG")
        out.append((dict(key=key, lv=lv, seed=seed, spot=spot, r=ri, fam=c["family"], real=r["real"], view=v, objs=[dict(id=k, i=x["i"], y=x["st"] == "yes") for k, x in enumerate(rows, 1)],
                         prompt=PROMPT.format(arm=NAMES[c["family"]] if r["real"] else "a robot arm", joints=len(c["lim"]), mark=mark, sh=sh[2] - base[2], far=r["far"], op=100 * c["opening"], cam=say(T[:3, 3]), listing="\n".join(L))), buf.getvalue()))
    return out


def prepare(a):
    from multiprocessing import get_context
    import baselines.reach.classical as RB
    D = RB.D; J = [(lv, s, k) for s in (range(900, 1000) if a.split == "test" else range(800, 830)) for lv in D.LEVELS for k in range(2) if (D.OUT / lv / f"label_{s:07d}_{k}.json").exists()]; (OUT / "images" / a.split).mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(6) as p: Q = [q for r in p.imap(questions, J, chunksize=4) for q in r]
    for q, png in Q: (OUT / "images" / a.split / f"{q['key']}.png").write_bytes(png)
    (OUT / f"{a.split}.jsonl").write_text("".join(json.dumps(q) + "\n" for q, _ in Q)); n = [len(q["objs"]) for q, _ in Q]; print(f"{len(Q)} questions, {sum(n)} objects (most in one: {max(n)})")


def run(a):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    Q = load(OUT / f"{a.split}.jsonl"); Q = Q[::max(1, len(Q) // a.limit)][:a.limit] if a.limit else Q; path = OUT / f"answers_{a.split}_{short(a.model)}.jsonl"; done = {r["key"] for r in load(path)} if path.exists() else set(); Q = [q for q in Q if q["key"] not in done]; print(f"{short(a.model)}: {len(Q)} questions to do, {len(done)} done before", flush=True)
    if not Q: return
    think = "Thinking" in a.model; model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval(); proc = AutoProcessor.from_pretrained(a.model); proc.tokenizer.padding_side = "left"; t0 = last = time.time()
    with open(path, "a") as f:
        for i in range(0, len(Q), a.bs):
            b = Q[i:i + a.bs]; x = proc.apply_chat_template([[{"role": "user", "content": [{"type": "image", "image": Image.open(OUT / "images" / a.split / f"{q['key']}.png").convert("RGB")}, {"type": "text", "text": q["prompt"]}]}] for q in b], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", padding=True).to(model.device)
            if "pixel_values" in x: x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
            with torch.no_grad(): g = model.generate(**x, max_new_tokens=a.max_new_tokens or (4096 if think else 512), do_sample=False)
            for q, t in zip(b, proc.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)): f.write(json.dumps(dict(key=q["key"], response=t)) + "\n")
            f.flush(); n = i + len(b)
            if time.time() - last > 60 or n == len(Q): last = time.time(); print(f"  [{time.strftime('%H:%M')}] {n}/{len(Q)}, {(last - t0) / n:.1f} s each, about {(last - t0) / n * (len(Q) - n) / 60:.0f} min left", flush=True)


def answers(split, model):
    """{(question, object number): True / False}"""
    from baselines.force.vlm_score import parse
    A = {}
    for r in load(OUT / f"answers_{split}_{short(model)}.jsonl"):
        for e in parse(r["response"]):
            if isinstance(e, dict) and "reachable" in e:
                v = e["reachable"]; v = v if isinstance(v, bool) else {"true": True, "yes": True, "false": False, "no": False}.get(str(v).strip().lower()); m = re.search(r"\d+", str(e.get("id")))
                if v is not None and m: A[r["key"], int(m[0])] = v
    return A


def score(a):
    import numpy as np, baselines.reach.classical as RB
    Q = load(OUT / f"{a.split}.jsonl"); O = [dict(lv=q["lv"], seed=q["seed"], spot=q["spot"], r=q["r"], fam=q["fam"], i=o["i"], y=o["y"], k=(q["key"], o["id"])) for q in Q for o in q["objs"]]; y = np.array([o["y"] for o in O]); L = []
    for m in MODELS:
        if not (OUT / f"answers_{a.split}_{short(m)}.jsonl").exists(): continue
        asked = {r["key"] for r in load(OUT / f"answers_{a.split}_{short(m)}.jsonl")}; g = np.array([o["k"][0] in asked for o in O]); A = answers(a.split, m); R = [o for o, u in zip(O, g) if u]; has = np.array([o["k"] in A for o in R]); p = np.array([A.get(o["k"], not o["y"]) for o in R])    # no answer = wrong
        L.append(RB.table(R, [(short(m), p)]) + f"\n  answered {100 * has.mean():.1f}% of {len(R)} objects (no answer counts as wrong), said reachable {100 * np.mean([A[o['k']] for o in R if o['k'] in A]):.0f}% of the time (truth {100 * np.mean([o['y'] for o in R]):.0f}%)")
    T = "\n\n".join(L)
    if a.split == "test" and (B / "results.txt").exists(): T += "\n\nthe other baselines:\n" + (B / "results.txt").read_text()
    (OUT / ("results.txt" if a.split == "test" else "results_val.txt")).write_text(T + "\n"); print(T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("prepare", "run", "score")); ap.add_argument("--split", default="test", choices=("test", "val")); ap.add_argument("--model", choices=MODELS); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max-new-tokens", type=int, default=0); a = ap.parse_args()
    if a.what != "run": sys.path[:0] = [str(M)]
    dict(prepare=prepare, run=run, score=score)[a.what](a)

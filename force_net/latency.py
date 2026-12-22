"""Seconds per image, one image at a time, on this GPU: from the image in memory to the finished answer. Model loading and a warm-up are not counted.
   python -m force_net.latency ours                                                       # our force network
   python force_net/latency.py Qwen/Qwen3-VL-8B-Instruct             # a local VLM (same prompt and settings as vlm_run.py)
   python -m force_net.latency claude-opus-5-5                                            # Claude, on your plan: one fresh session per image, includes the internet
   ... Qwen/Qwen3-VL-8B-Instruct:given (or :privileged)                                          # told mass, friction (+ size, center of mass)
   ... NAME 2      only 2 images, nothing saved (test)
Adds to runs/baselines/latency.json.
Claude models need the Claude Code CLI: `claude` on PATH, or set CLAUDE_BIN=/path/to/claude."""
import json, subprocess, sys, time; from pathlib import Path
M = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(M)); sys.dont_write_bytecode = True
import numpy as np, torch
from PIL import Image
name, TEST = sys.argv[1], len(sys.argv) > 2; API = name.startswith("claude"); hf, _, info = name.partition(":"); info = info or "none"; N = int(sys.argv[2]) if TEST else 20; V = M / "data/vlm_baseline_v4"; views = [json.loads(l) for l in open(V / "gt.jsonl")][::len(open(V / "gt.jsonl").readlines()) // N][:N]; imgs = [Image.open(V / "images" / f"{v['key']}.png").convert("RGB") for v in views]
busy = ["0", "0"] if API else subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(",")
if int(busy[0]) > 10 or int(busy[1]) > 5000: raise SystemExit("the GPU is in use: timings would be wrong. Try again when it is free.")
sync = (lambda: None) if API else torch.cuda.synchronize; api = []
if API:                                                  # the same isolated session as claude_vlm_run.py
    import shutil, tempfile
    from baselines.claude_vlm_run import find_claude, isolated_cmd, prompt
    exe, warm, data = find_claude(), 0, []
    for v in views: d = Path(tempfile.mkdtemp(prefix="claude_latency_")); shutil.copy(V / "images" / f"{v['key']}.png", d / "image.png"); data.append((d, v))

    def run(x):
        p = subprocess.run(isolated_cmd(exe, prompt(x[1], "open", "none") + "\n\nThe image is the file image.png in this folder; open it with the Read tool.", name), cwd=x[0], capture_output=True, text=True, timeout=900); m = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]; m = [q for q in m if q.get("type") == "result"]
        if not m or m[0].get("is_error") or m[0].get("subtype") != "success": raise SystemExit(f"Claude gave no answer (usage limit?): {(p.stdout + p.stderr)[-400:]}")
        api.append(m[0].get("duration_api_ms", 0) / 1000); shutil.rmtree(x[0], ignore_errors=True)
elif name == "ours":
    from force_net import heads
    from force_net.model import build_model
    from force_net.train_tabletop import MEAN, STD
    C = M / "data/room_v4/cache_v2"; rgb = np.load(C / "rgb.npy", mmap_mode="r"); data = [np.array(rgb[v["v"]]) for v in views]; mean, std = MEAN.cuda(), STD.cuda()
    net = build_model("dinov2_vits14", in_ch=3, n_out=heads.n_out("experts"), pretrained=False, vit_res=448); net.load_state_dict(torch.load(M / "runs/room_v4/head_fixed_j/best.pt", map_location="cpu")); net = net.cuda().eval()

    def run(x):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): o = net((torch.from_numpy(x).cuda().permute(2, 0, 1)[None].float() / 255 - mean) / std).float()
        return heads.quantile_force(o, .5, "experts"), torch.sigmoid(heads.never_logit(o, "experts")).cpu().numpy()
    warm = 10
else:
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from baselines.force.vlm_run import prompt
    net = AutoModelForImageTextToText.from_pretrained(hf, dtype=torch.bfloat16, device_map="cuda").eval(); proc = AutoProcessor.from_pretrained(hf); data = list(zip(imgs, views))

    def run(x):
        q = proc.apply_chat_template([[{"role": "user", "content": [{"type": "image", "image": x[0]}, {"type": "text", "text": prompt(x[1], "open", info)}]}]], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(net.device)
        with torch.no_grad(): g = net.generate(**q, max_new_tokens=8192 if "GLM" in name else 2048, do_sample=False)
        return proc.batch_decode(g[:, q["input_ids"].shape[1]:], skip_special_tokens=True)
    warm = 1
for _ in range(warm): run(data[0])
T = []
for x in data: sync(); t = time.perf_counter(); run(x); sync(); T.append(time.perf_counter() - t)
f = M / "runs/baselines/latency.json"; R = json.loads(f.read_text()) if f.exists() else {}; R[name] = dict(median_s=float(np.median(T)), min_s=min(T), max_s=max(T), images=len(T), where="Anthropic servers, through Claude Code" if API else torch.cuda.get_device_name(), **(dict(api_only_median_s=float(np.median(api))) if API else {}))
if not TEST: f.write_text(json.dumps(R, indent=1))
print(f"{name}: median {np.median(T):.4f} s per image (from {min(T):.4f} to {max(T):.4f}), {len(T)} images, {R[name]['where']}" + (f"; waiting for the model only: {np.median(api):.1f} s" if API else ""))

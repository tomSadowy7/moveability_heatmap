"""Seconds per question (one image, one robot, all its objects) for Qwen3-VL-8B on the reachability test, one at a time on the GPU -> adds "qwen" to runs/reach_v1/baselines/latency.json
   HF_HUB_OFFLINE=1 python baselines/reach/vlm_latency.py      Same prompt and settings as reach_vlm.py; loading and warm-up not counted."""
import json, random, time; from pathlib import Path
import torch; from PIL import Image; from transformers import AutoModelForImageTextToText, AutoProcessor
B = Path(__file__).resolve().parents[2] / "runs/reach_v1/baselines"; m = "Qwen/Qwen3-VL-8B-Instruct"; Q = random.Random(0).sample([json.loads(l) for l in open(B / "vlm/test.jsonl")], 100); X = [(Image.open(B / "vlm/images/test" / f"{q['key']}.png").convert("RGB"), q["prompt"]) for q in Q]
net = AutoModelForImageTextToText.from_pretrained(m, dtype=torch.bfloat16, device_map="cuda").eval(); proc = AutoProcessor.from_pretrained(m)


def run(x):
    q = proc.apply_chat_template([[{"role": "user", "content": [{"type": "image", "image": x[0]}, {"type": "text", "text": x[1]}]}]], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(net.device)
    with torch.no_grad(): g = net.generate(**q, max_new_tokens=512, do_sample=False)
    return proc.batch_decode(g[:, q["input_ids"].shape[1]:], skip_special_tokens=True)[0]


for _ in range(2): run(X[0])
T = []
for x in X: t = time.perf_counter(); a = run(x); T.append(time.perf_counter() - t)
T.sort(); S = json.loads((B / "latency.json").read_text()); S["qwen"] = dict(median_s=T[50], mean_s=sum(T) / 100, p95_s=T[95]); (B / "latency.json").write_text(json.dumps(S, indent=1)); print(S["qwen"], sum(len(q["objs"]) for q in Q) / 100, "objects per question |", a)

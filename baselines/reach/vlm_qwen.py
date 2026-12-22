"""Qwen3-VL-8B on the open / depth version of the reachability questions, one question at a time (so the time is per question). Started by baselines/reach/vlm_api.py qwen."""
import json, sys, time; from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
src, out, imgs = map(Path, sys.argv[1:4]); Q = [json.loads(l) for l in open(src)]; NAME = "Qwen/Qwen3-VL-8B-Instruct"
model = AutoModelForImageTextToText.from_pretrained(NAME, dtype=torch.bfloat16, device_map="cuda").eval(); proc = AutoProcessor.from_pretrained(NAME); t0 = time.time()
with open(out, "a") as f:
    for k, q in enumerate(Q, 1):
        t = time.time(); pics = [imgs / f"{q['key']}.png"] + ([Path(q["depth"])] if "depth" in q else []); text = q["prompt"] + ("\n\nThe first picture is the colour image, the second is the depth image." if "depth" in q else "")
        x = proc.apply_chat_template([{"role": "user", "content": [*({"type": "image", "image": Image.open(p).convert("RGB")} for p in pics), {"type": "text", "text": text}]}], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device); x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
        with torch.no_grad(): g = model.generate(**x, max_new_tokens=2048, do_sample=False)
        f.write(json.dumps(dict(key=q["key"], response=proc.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0], seconds=round(time.time() - t, 2))) + "\n"); f.flush()
        if k % 10 == 0 or k == len(Q): print(f"  [{time.strftime('%H:%M')}] {k}/{len(Q)}, about {(time.time() - t0) / k * (len(Q) - k) / 60:.0f} min left", flush=True)

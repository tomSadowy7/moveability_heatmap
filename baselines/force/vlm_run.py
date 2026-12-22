"""Step 2 of the VLM baseline: ask a VLM for each object's force to move. Standalone (no project imports), so it
runs in any env with transformers >= 4.57:

    python baselines/force/vlm_run.py --mode open   --info none
    python baselines/force/vlm_run.py --mode open   --info given
    python baselines/force/vlm_run.py --mode marked --info none
    python baselines/force/vlm_run.py --mode marked --info given

  --mode open     plain image; the VLM must find the objects and give a box for each (matched to the real objects
                  by box overlap when scoring)
  --mode marked   every object outlined and numbered; the VLM answers per number
  --info none     nothing beyond the image and the task definition
  --info given    each object's true mass and friction coefficient are given. In open mode they come as a list of
                  object names (no locations): the VLM still has to find and box them.
  --info privileged   as given, plus each object's true size as it rests and its centre-of-mass height:
                  everything needed for the physics; tests reasoning, not perception.
  --model         any Hugging Face image-text-to-text chat model (same prompts, greedy decoding), e.g.
                  Qwen/Qwen3-VL-8B-Instruct (default), OpenGVLab/InternVL3-8B-hf, zai-org/GLM-4.1V-9B-Thinking
                  (a reasoning model: give it --max-new-tokens 8192). Open mode asks for boxes in 0-1000
                  coordinates, the native grounding format of all three.
Answers: data/vlm_baseline/responses_<model>_<mode>_<info>.jsonl (raw text, one line per view). Resumable.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image

TASK = """This is a rendered image of a room from a physics simulator. The objects are real products with realistic \
masses and sizes. A robot wants to know how hard it can push each object before the object moves, falls over or \
rolls away.

For each object, estimate force_N: the smallest horizontal push, in newtons, applied at the object's centre of mass \
and held for 0.5 seconds, that makes it move, in whichever horizontal direction is easiest. "Moves" means any of:
- it slides or rolls at least 2 cm;
- it tips or falls over, tilting more than 15 degrees.
A push can make an object tip over or roll before it would slide; the answer is the force for whichever happens \
first. Answers range from 0.02 N to 200 N. Use null if a 200 N push would not move it or it is fixed in place."""

OPEN_NONE = TASK + """

Find every object and piece of furniture in the image (ignore walls, floor, ceiling, windows and doors). Answer with \
only a JSON list, one entry per object:
[{"label": "short name", "bbox_2d": [x1, y1, x2, y2], "force_N": 1.2}, ...]
bbox_2d is the object's bounding box, with coordinates from 0 to 1000 relative to the image width and height."""

OPEN_GIVEN = TASK + """

These objects are in the image, with their true mass and the friction coefficient between each object and the \
surface it rests on:
{listing}

Find each listed object in the image. Answer with only a JSON list, one entry per object you find:
[{{"label": "name from the list", "bbox_2d": [x1, y1, x2, y2], "force_N": 1.2}}, ...]
bbox_2d is the object's bounding box, with coordinates from 0 to 1000 relative to the image width and height."""

MARKED_NONE = TASK + """

Every object is outlined in colour and labelled with a number. The objects are: {ids}. Answer with only a JSON list, \
one entry per number:
[{{"id": 1, "label": "short name", "force_N": 1.2}}, ...]"""

MARKED_GIVEN = TASK + """

Every object is outlined in colour and labelled with a number. Each object's true mass and the friction coefficient \
between it and the surface it rests on:
{listing}

Answer with only a JSON list, one entry per number:
[{{"id": 1, "label": "short name", "force_N": 1.2}}, ...]"""


def short_name(name):
    """Product titles are long ('Amazon Brand – Stone & Beam Rustic ... , 20"W, Wood Grain'): keep the gist."""
    n = re.sub(r"^(Amazon Brand\s*[–-]\s*|AmazonBasics\s*|Amazon Basics\s*)", "", name)
    n = n.split(",")[0]
    return n[:60].strip()


def props(o, info):
    s = f"mass {o['mass_kg']:.3g} kg, friction {o['friction']:.2f}"
    if info == "privileged":
        x, y, z = o["size_m"]
        s += (f", size as it rests {x:.2f} x {y:.2f} m footprint and {z:.2f} m tall, "
              f"centre of mass {o['com_height_m']:.2f} m above its lowest point")
    return s


def prompt(v, mode, info):
    objs = v["objects"]
    if mode == "open" and info == "none":
        return OPEN_NONE
    if info == "none":
        return MARKED_NONE.format(ids=", ".join(str(o["id"]) for o in objs))
    if mode == "open":
        listing = "\n".join(f"- {short_name(o['name'])}: {props(o, info)}" for o in objs)
    else:
        listing = "\n".join(f"- object {o['id']}: {props(o, info)}" for o in objs)
    return (OPEN_GIVEN if mode == "open" else MARKED_GIVEN).format(listing=listing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("open", "marked"), required=True)
    ap.add_argument("--info", choices=("none", "given", "privileged"), required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--dir", default="data/vlm_baseline")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N views (testing)")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    a = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor

    root = Path(a.dir)
    views = [json.loads(l) for l in open(root / "gt.jsonl")]
    if a.limit:
        views = views[:a.limit]
    out_path = root / f"responses_{a.model.split('/')[-1]}_{a.mode}_{a.info}.jsonl"
    done = {json.loads(l)["key"] for l in open(out_path)} if out_path.exists() else set()
    todo = [v for v in views if v["key"] not in done]
    print(f"{len(views)} views, {len(done)} done, {len(todo)} to do -> {out_path}", flush=True)
    if not todo:
        return

    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"

    def message(v):
        img = root / ("images" if a.mode == "open" else "marked") / f"{v['key']}.png"
        return [{"role": "user", "content": [{"type": "image", "image": Image.open(img).convert("RGB")},
                                             {"type": "text", "text": prompt(v, a.mode, a.info)}]}]

    t0 = time.time()
    with open(out_path, "a") as f:
        for i in range(0, len(todo), a.bs):
            batch = todo[i:i + a.bs]
            inputs = proc.apply_chat_template([message(v) for v in batch], tokenize=True, add_generation_prompt=True,
                                              return_dict=True, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
            texts = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for v, t in zip(batch, texts):
                f.write(json.dumps(dict(key=v["key"], model=a.model, mode=a.mode, info=a.info, response=t)) + "\n")
            f.flush()
            n = i + len(batch)
            print(f"  {n}/{len(todo)}  {(time.time() - t0) / n:.1f} s/view", flush=True)
    print("done", out_path)


if __name__ == "__main__":
    main()

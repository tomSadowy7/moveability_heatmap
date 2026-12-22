"""Claude as a VLM baseline: the same views and the same prompts as vlm_run.py (Qwen / InternVL / GLM), one FRESH Claude
session per view (no conversation, no project memory, Read tool only, home folder unreadable), audited.

    python -m baselines.claude_vlm_run --mode open --info none --limit 3     # try 3 views
    python -m baselines.claude_vlm_run --mode open --info none --workers 4   # all 400 views

Per view: a new temporary folder outside the repo holds only that view's image (images/ for --mode open, marked/ for
--mode marked) as image.png; the prompt is vlm_run.prompt(view, mode, info) word for word, plus one line saying the image
is image.png. Answers go to data/vlm_baseline/responses_<model>_<mode>_<info>.jsonl in vlm_run's format, so
vlm_score.py and compare_all.py score them like the other VLMs. Resumable (views already answered are skipped).
Audit: each view's tool calls are logged to runs/baselines/claude_vlm/<model>_<mode>_<info>_audit.jsonl; a view whose
session read anything but its image is not saved (reported). Uses the caller's Claude account: one session per view.
Needs the Claude Code CLI: `claude` on PATH, or set CLAUDE_BIN=/path/to/claude.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from baselines.pseudo_mass_eval import REPO, find_claude, isolated_cmd
from baselines.force.vlm_run import prompt


def one_view(v, a, exe):
    pack = Path(tempfile.mkdtemp(prefix="claude_vlm_"))
    try:
        src = REPO / a.dir / ("images" if a.mode == "open" else "marked") / f"{v['key']}.png"
        shutil.copy(src, pack / "image.png")
        text = prompt(v, a.mode, a.info) + "\n\nThe image is the file image.png in this folder; open it with the Read tool."
        calls, final, result_msg = [], None, None
        import subprocess
        p = subprocess.run(isolated_cmd(exe, text, a.model), cwd=pack, capture_output=True, text=True, timeout=1800)
        for line in p.stdout.splitlines():
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if m.get("type") == "assistant":
                calls += [(c["name"], c.get("input", {})) for c in m["message"]["content"] if c.get("type") == "tool_use"]
            if m.get("type") == "result":
                final, result_msg = m.get("result"), m
        # valid only if it opened its image, read nothing else, and the session ended normally (a usage-limit or
        # error message is not an answer)
        ok = len(calls) > 0 and all(n == "Read" and Path(i.get("file_path", "")).resolve() ==
                                    (pack / "image.png").resolve() for n, i in calls)
        if result_msg is not None and (result_msg.get("is_error") or result_msg.get("subtype") != "success"):
            ok = False
        return v["key"], final, calls, ok
    finally:
        shutil.rmtree(pack, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("open", "marked"), required=True)
    ap.add_argument("--info", choices=("none", "given", "privileged"), default="none")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--dir", default="data/vlm_baseline")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="sessions in parallel")
    a = ap.parse_args()
    exe = find_claude()
    root = REPO / a.dir
    views = [json.loads(l) for l in open(root / "gt.jsonl")]
    if a.limit:
        views = views[:a.limit]
    out = root / f"responses_{a.model}_{a.mode}_{a.info}.jsonl"
    aud = REPO / "runs/baselines/claude_vlm" / f"{a.model}_{a.mode}_{a.info}_audit.jsonl"
    aud.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["key"] for l in open(out)} if out.exists() else set()
    todo = [v for v in views if v["key"] not in done]
    print(f"{len(views)} views, {len(done)} done, {len(todo)} to do -> {out}", flush=True)
    lock, t0, n, rejected = threading.Lock(), time.time(), 0, []
    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as f, open(aud, "a") as fa:
        for key, final, calls, ok in ex.map(lambda v: one_view(v, a, exe), todo):
            with lock:
                n += 1
                fa.write(json.dumps(dict(key=key, ok=ok, tool_calls=calls)) + "\n")
                fa.flush()
                if not ok or final is None:
                    rejected.append(key)
                else:
                    f.write(json.dumps(dict(key=key, model=a.model, mode=a.mode, info=a.info, response=final)) + "\n")
                    f.flush()
                print(f"  {n}/{len(todo)}  {(time.time() - t0) / n:.1f} s/view (wall)"
                      + ("" if ok and final else f"  REJECTED {key}"), flush=True)
    print(f"done {out}; rejected (audit or no answer): {len(rejected)} {rejected[:10]}")


if __name__ == "__main__":
    main()

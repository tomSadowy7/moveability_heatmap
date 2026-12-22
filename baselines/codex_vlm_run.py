"""Isolated Codex image-only baseline. Rerun to retry technical failures.
Needs the Codex CLI: `codex` on PATH, or set CODEX_BIN=/path/to/codex."""
import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from baselines.force.vlm_run import prompt

REPO = Path(__file__).resolve().parents[1]


def find_codex():
    exe = os.environ.get("CODEX_BIN") or shutil.which("codex")
    if not exe:
        raise SystemExit("codex CLI not found: put `codex` on PATH or set CODEX_BIN=/path/to/codex")
    return exe


def audit(stream, status, model):
    calls, errors, final, usage, observed = [], [], None, None, set()
    for line in stream.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            errors.append("invalid event")
            continue
        kind = event.get("type")
        item = event.get("item", {})
        for obj in (event, item):
            if isinstance(obj.get("model"), str):
                observed.add(obj["model"])
        if kind == "turn.completed":
            usage = event.get("usage", {})
        elif kind in ("thread.started", "turn.started"):
            continue
        elif item.get("type") == "error":
            errors.append("limit" if re.search("limit|quota|429", str(item), re.I) else "CLI error event")
        elif kind in ("error", "turn.failed"):
            msg = str(event).lower()
            errors.append("limit" if "limit" in msg or "quota" in msg or "429" in msg else kind)
        elif kind in ("item.started", "item.completed", "item.updated") and item.get("type") in (
                "agent_message", "reasoning"):
            if kind == "item.completed" and item["type"] == "agent_message":
                final = item.get("text")
        else:
            # Fail closed on unknown events. Never store tool payloads or credentials.
            calls.append(dict(event=kind, type=item.get("type"), id=item.get("id")))
    if calls:
        errors.append("tool or unknown event")
    if observed - {model}:
        errors.append("wrong model")
    if status or usage is None:
        errors.append(f"incomplete (exit {status})")
    if not final or not final.strip():
        errors.append("no answer")
    elif re.match(r"(?i)^\s*(?:error:|you.ve hit your usage limit|usage limit reached|rate limit exceeded)", final):
        errors.append("limit" if "limit" in final.lower() else "service error")
    return final, dict(ok=not errors, tool_calls=calls, errors=errors, usage=usage, models=sorted(observed))


def one_view(v, a, exe):
    start = time.monotonic()
    auth = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        home = Path(tmp)
        pack = home / "work"
        pack.mkdir()
        shutil.copyfile(REPO / a.dir / "images" / (v["key"] + ".png"), pack / "image.png")
        (home / "auth.json").symlink_to(auth.resolve(strict=True))
        env = dict(PATH=os.environ["PATH"], HOME=tmp, CODEX_HOME=tmp, LANG="C.UTF-8")
        cmd = [exe, "exec", "--model", a.model, "--sandbox", "read-only", "--ephemeral",
               "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules", "--json",
               "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0",
               "-c", "suppress_unstable_features_warning=true", "--enable", "skip_host_skill_discovery"]
        for feature in ("memories", "apps", "plugins", "hooks", "shell_tool", "multi_agent",
                        "shell_snapshot", "mcp_connection_sharing"):
            cmd.extend(["--disable", feature])
        cmd.extend(["--image", "image.png", "-"])
        try:
            p = subprocess.run(cmd, cwd=pack, env=env, input=prompt(v, a.mode, a.info),
                               capture_output=True, text=True, timeout=1800)
            final, record = audit(p.stdout, p.returncode, a.model)
            if p.returncode:
                for term in ("unknown", "login", "authentication", "limit", "unsupported", "network"):
                    if term in p.stderr.lower():
                        record["errors"].append(term)
        except subprocess.TimeoutExpired as err:
            final, record = audit((err.stdout or b"").decode(errors="replace"), -1, a.model)
            record["errors"].append("timeout")
        record.update(key=v["key"], seconds=round(time.monotonic() - start, 2))
        return final, record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("open", "marked"), required=True)
    ap.add_argument("--info", choices=("none", "given", "privileged"), default="none")
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--dir", default="data/vlm_baseline_v4")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="sessions in parallel")
    a = ap.parse_args()
    if (a.model, a.mode, a.info) != ("gpt-6.2-sol", "open", "none"):
        ap.error("Only the blind GPT-6.2 Sol benchmark is supported")
    exe = find_codex()
    if not exe:
        ap.error("codex missing")
    print(subprocess.check_output([exe, "--version"], text=True).strip(), a.model, "effort=default")
    root = REPO / a.dir
    views = [json.loads(l) for l in open(root / "gt.jsonl")]
    if a.limit:
        views = views[:a.limit]
    out = root / f"responses_{a.model}_{a.mode}_{a.info}.jsonl"
    aud = REPO / "runs/baselines/codex_vlm" / f"{a.model}_{a.mode}_{a.info}_audit.jsonl"
    aud.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["key"] for l in open(out)} if out.exists() else set()
    todo = [v for v in views if v["key"] not in done]
    print(f"{len(views)} views, {len(done)} done, {len(todo)} to do -> {out}", flush=True)

    start = time.monotonic()
    with ThreadPoolExecutor(a.workers) as pool, out.open("a") as f, aud.open("a") as fa:
        queue = deque((v, 0) for v in todo)
        pending = {}
        failures = 0
        stop = False
        while pending or (queue and not stop):
            while queue and len(pending) < a.workers and not stop:
                v, attempt = queue.popleft()
                pending[pool.submit(one_view, v, a, exe)] = (v, attempt)
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            delay = 0
            for future in completed:
                v, attempt = pending.pop(future)
                final, record = future.result()
                print(json.dumps(record), file=fa, flush=True)
                print(record, flush=True)
                if record["ok"]:
                    failures = 0
                    row = dict(key=record["key"], model=a.model, mode=a.mode, info=a.info, response=final)
                    print(json.dumps(row), file=f, flush=True)
                else:
                    failures += 1
                    if "limit" in record["errors"]:
                        if attempt < 2:
                            queue.appendleft((v, attempt + 1))
                            delay = max(delay, 15 * 2**attempt)
                        else:
                            stop = True
                    elif failures >= a.workers or "wrong model" in record["errors"]:
                        stop = True
            if delay and not stop:
                print(f"Rate limit: pausing submissions for {delay}s", flush=True)
                time.sleep(delay)
        if stop:
            raise SystemExit("Stopped after repeated failures. Check audit before resuming.")
    print(f"Elapsed {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()

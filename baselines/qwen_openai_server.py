"""A local stand-in for the OpenAI chat API, answered by a local Qwen3-VL, so third-party baselines written against
OpenAI (SiPhy, NeRF2Physics) run unchanged. Standalone (no project imports); run it in an env with transformers >= 4.57:

    python baselines/qwen_openai_server.py --port 8765

then point the baseline at it (openai 0.28 reads these at import):

    export OPENAI_API_BASE=http://127.0.0.1:8765/v1 OPENAI_API_KEY=local

For the final runs with real OpenAI, unset OPENAI_API_BASE and set your own OPENAI_API_KEY in that shell only.

Serves POST /v1/chat/completions with the fields those codebases use: messages (system / user / assistant; content as
a string or a list of {"type": "text"} / {"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}),
max_tokens, temperature and seed. The requested model name is ignored (echoed back). The first time a given request
is seen it is answered greedily; a repeat of the same request (the callers retry with a new seed when they cannot
parse an answer) is answered by sampling with that seed, so retries can differ. Every exchange is appended to
--log (jsonl) so the answers can be inspected later.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image

STATE = {}
LOCK = threading.Lock()


def to_qwen(messages):
    """OpenAI-format messages -> Qwen chat-template messages (images decoded to PIL)."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": m["role"], "content": [{"type": "text", "text": c}]})
            continue
        parts = []
        for p in c or []:
            if p.get("type") == "text":
                parts.append({"type": "text", "text": p["text"]})
            elif p.get("type") == "image_url":
                url = p["image_url"]["url"] if isinstance(p["image_url"], dict) else p["image_url"]
                if not url.startswith("data:"):
                    raise ValueError("only base64 data: image URLs are supported")
                img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
                parts.append({"type": "image", "image": img})
        out.append({"role": m["role"], "content": parts})
    return out


def generate(req):
    model, proc, seen = STATE["model"], STATE["proc"], STATE["seen"]
    msgs = to_qwen(req["messages"])
    key = hashlib.sha1(json.dumps(req["messages"], sort_keys=True).encode()).hexdigest()
    repeat = key in seen
    seen.add(key)
    inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
    kw = dict(max_new_tokens=int(req.get("max_tokens") or STATE["max_new_tokens"]))
    if repeat:
        torch.manual_seed(int(req.get("seed") or 0))
        kw.update(do_sample=True, temperature=float(req.get("temperature") or 0.7), top_p=0.95)
    else:
        kw.update(do_sample=False)
    with torch.no_grad():
        gen = model.generate(**inputs, **kw)
    n_in = inputs["input_ids"].shape[1]
    text = proc.batch_decode(gen[:, n_in:], skip_special_tokens=True)[0].strip()
    return text, n_in, int(gen.shape[1] - n_in), repeat


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self._send(200, {"object": "list", "data": [{"id": STATE["name"], "object": "model"}]})
        self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._send(404, {"error": {"message": "only /v1/chat/completions"}})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            t0 = time.time()
            with LOCK:
                text, n_in, n_out, repeat = generate(req)
            with LOCK, open(STATE["log"], "a") as f:
                f.write(json.dumps(dict(t=time.time(), requested_model=req.get("model"), seed=req.get("seed"),
                                        sampled=repeat, messages=[m for m in req["messages"]
                                                                  if isinstance(m.get("content"), str)],
                                        response=text, secs=round(time.time() - t0, 2))) + "\n")
        except Exception as e:  # noqa: BLE001 - report any failure to the client as an API error
            return self._send(500, {"error": {"message": f"{type(e).__name__}: {e}", "type": "server_error"}})
        self._send(200, {
            "id": f"chatcmpl-local-{int(time.time() * 1000)}", "object": "chat.completion", "created": int(time.time()),
            "model": req.get("model", STATE["name"]),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--log", default="data/siphy_rooms/qwen_server_log.jsonl")
    a = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    STATE.update(name=a.model.split("/")[-1], max_new_tokens=a.max_new_tokens, log=a.log, seen=set(),
                 model=Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16,
                                                                       device_map="cuda").eval(),
                 proc=AutoProcessor.from_pretrained(a.model))
    from pathlib import Path
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    print(f"serving {a.model} at http://{a.host}:{a.port}/v1 (log: {a.log})", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

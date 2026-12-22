"""Look up GSO product masses on the web with small, isolated, cheap Claude sessions.

Each session (Haiku by default) gets 5 products and only WebSearch + WebFetch (no file access, settings, memory or
MCP): at most 1 search per product, plus 1 page fetch only if the search results show no weight. Small batches keep
the re-read history short (cost grows with batch size). Our code, not the model, decides what to keep (`strict_ok`):
an item/product weight with a quoted number, not from eBay/marketplaces, not a shipping/package weight, and the
listing title must contain the product's model numbers. Later, with meshes: a density check (mass / scanned volume).

    python -m asset_curation.mass_lookup --n 100 --out runs/mass_lookup_gso100          # run + score
    python -m asset_curation.mass_lookup --n 100 --out runs/mass_lookup_gso100 --score  # re-score only

Finished batches are skipped on re-run, so it can be stopped and resumed.
Needs the Claude Code CLI: `claude` on PATH, or set CLAUDE_BIN=/path/to/claude.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from baselines.pseudo_mass_eval import find_claude

CATS = Path("data/gso_meta/categories_haiku.tsv")   # name<TAB>category, from one Haiku call over the names
# how many of the pilot's products come from each category (findable + useful for rooms first)
PRIORITY = {"kitchenware": 20, "home_decor": 20, "electronics": 20, "shoe": 20, "boxed_game_or_lego": 10, "toy": 10}

PROMPT = """You are looking up the physical mass of consumer products on the web.

For each product below: do ONE web search (e.g. "<brand> <model> weight"). If the search results do not show the
product's weight, you may open ONE page (manufacturer page or a large retailer's spec table preferred). Do not do more.
Report the weight of the product itself, as sold (these are 3D scans of the retail item):
- not the shipping or package weight (if that is all you find, say kind="shipping");
- food/drink/bottles: the full item as sold (contents + container);
- multi-packs (e.g. "12 PK", "2 pack", "6 pack"): the whole pack;
- shoes: ONE shoe (halve a per-pair weight), and say which size if the page says;
- capacities ("12 cup", "16 oz cup", "fl oz") are not weights.
If you find no weight, say kind="none" and mass_kg=null. Do not guess.

Products (id: name):
{items}

Reply with ONLY a JSON list, one object per product, no other text:
[{{"id": "<id>", "mass_kg": <number or null>, "kind": "item|shipping|net_contents|none",
  "listing_title": "<product title as shown on the source>", "source_url": "<url or null>",
  "quote": "<exact text with the weight, or null>", "note": "<short, e.g. size, variant>"}}]
"""

BAD_SITES = ("ebay.", "aliexpress.", "desertcart.", "ubuy.", "etsy.", "poshmark.", "mercari.", "worthpoint.")
WEIGHT_RE = re.compile(r"\d[\d.,]*\s*(kg|g|grams?|lbs?|pounds?|oz|ounces?)\b", re.I)


def pick_items(n, seed, pick=None):
    if pick:                                      # a hand-checked list [{"name", "cat"}, ...]
        items = json.load(open(pick))
        for i, it in enumerate(items):
            it["id"] = f"P{i:03d}"
            it["query"] = re.sub(r"_[A-Za-z0-9]{11}$", "", it["name"]).replace("_", " ")
        return items
    rows = [l.rstrip("\n").split("\t") for l in open(CATS) if "\t" in l]
    by = {}
    for name, cat in rows:
        if re.fullmatch(r"[A-Z0-9_]+", name) and cat == "toy":   # unbranded toy labels: never findable
            continue
        by.setdefault(cat, []).append(name)
    rng = random.Random(seed)
    scale = n / sum(PRIORITY.values())
    items = []
    for cat, k in PRIORITY.items():
        items += [{"name": x, "cat": cat} for x in rng.sample(sorted(by.get(cat, [])), round(k * scale))]
    for i, it in enumerate(items):
        it["id"] = f"P{i:03d}"
        it["query"] = re.sub(r"_[A-Za-z0-9]{11}$", "", it["name"]).replace("_", " ")   # drop GSO hash suffixes
    return items


def isolated_cmd(text, model, max_turns):
    home = str(Path.home())
    settings = {"permissions": {"allow": ["WebSearch", "WebFetch"],
                                "deny": ["Read", "Write", "Edit", "Bash",
                                         f"Read(/{home}/**)", f"Read({home}/**)", "Read(~/**)"]}}
    return [find_claude(), "-p", text, "--tools", "WebSearch,WebFetch", "--allowedTools", "WebSearch,WebFetch",
            "--setting-sources", "", "--settings", json.dumps(settings), "--strict-mcp-config",
            "--no-session-persistence", "--max-turns", str(max_turns),
            "--output-format", "stream-json", "--verbose", "--model", model]


def run_batch(batch, path, model):
    text = PROMPT.format(items="\n".join(f"{it['id']}: {it['query']}" for it in batch))
    with tempfile.TemporaryDirectory() as tmp, open(path.with_suffix(".part"), "w") as f:
        subprocess.run(isolated_cmd(text, model, 4 * len(batch) + 4), cwd=tmp, stdout=f,
                       stderr=subprocess.STDOUT, check=False, timeout=1200)
    path.with_suffix(".part").rename(path)


def parse(path):
    calls, final, cost = [], None, 0.0
    for line in open(path):
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        if m.get("type") == "assistant":
            calls += [(c["name"], c.get("input", {})) for c in m.get("message", {}).get("content", [])
                      if c.get("type") == "tool_use"]
        if m.get("type") == "result":
            final, cost = m.get("result"), m.get("total_cost_usd") or 0.0
    # the reply may hold several lists (e.g. a broken one, then a "Correction:"); take the last valid list of dicts
    answers, dec, text = [], json.JSONDecoder(), final or ""
    for i, ch in enumerate(text):
        if ch != "[":
            continue
        try:
            obj, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list) and obj and all(isinstance(o, dict) for o in obj):
            answers = obj
    return calls, answers, cost


def model_tokens(name):
    """Tokens of the name that contain a digit (model numbers), e.g. CM2035B, 4629, RTAC68R."""
    return [t.lower() for t in re.split(r"[_\s]+", name) if re.search(r"\d", t) and re.search(r"[A-Za-z]", t)
            and len(t) >= 3]


def strict_ok(it, a):
    """Our acceptance rule; returns (ok, reason)."""
    m, quote, url = a.get("mass_kg"), a.get("quote") or "", (a.get("source_url") or "").lower()
    if a.get("kind") != "item" or not isinstance(m, (int, float)) or m <= 0:
        return False, f"kind={a.get('kind')}"
    if not url or any(s in url for s in BAD_SITES):
        return False, "source site"
    if not WEIGHT_RE.search(quote):
        return False, "no weight in quote"
    if re.search(r"ship|package|packag|box weight|gross", quote, re.I):
        return False, "shipping/package weight"
    flat = re.sub(r"[^a-z0-9]", "", (a.get("listing_title") or "").lower() + url)
    missing = [t for t in model_tokens(it["query"]) if re.sub(r"[^a-z0-9]", "", t) not in flat]
    if missing:
        return False, f"model number not in listing: {missing}"
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/mass_lookup_gso100")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pick", help="JSON list of {name, cat} to look up instead of the PRIORITY sample")
    ap.add_argument("--upto", type=int, default=None, help="only run items [0, upto) this time (e.g. 100, 200, ...)")
    ap.add_argument("--score", action="store_true", help="only score existing transcripts")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "batches").mkdir(parents=True, exist_ok=True)
    items = pick_items(args.n, args.seed, args.pick)
    batches = [items[i:i + args.batch] for i in range(0, len(items), args.batch)]
    paths = [out / "batches" / f"b{i:03d}.jsonl" for i in range(len(batches))]
    json.dump(items, open(out / "items.json", "w"), indent=1)
    if not args.score:
        upto = len(items) if args.upto is None else args.upto
        todo = [(b, p) for i, (b, p) in enumerate(zip(batches, paths))
                if not p.exists() and i * args.batch < upto]
        print(f"{len(todo)} of {len(batches)} batches to run", flush=True)
        with ThreadPoolExecutor(args.workers) as ex:
            for _ in ex.map(lambda bp: run_batch(bp[0], bp[1], args.model), todo):
                pass

    rows, cost, n_calls, bad_calls = [], 0.0, 0, []
    for b, p in zip(batches, paths):
        if not p.exists():
            continue
        calls, answers, c = parse(p)
        cost += c
        n_calls += len(calls)
        bad_calls += [n for n, _ in calls if n not in ("WebSearch", "WebFetch")]
        by_id = {a.get("id"): a for a in answers}
        for it in b:
            a = by_id.get(it["id"], {})
            ok, why = strict_ok(it, a)
            rows.append(dict(it, **{k: a.get(k) for k in ("mass_kg", "kind", "listing_title", "source_url",
                                                          "quote", "note")}, keep=ok, reason=why))
    kept = [r for r in rows if r["keep"]]
    per_cat = {}
    for r in rows:
        k = per_cat.setdefault(r["cat"], [0, 0])
        k[0] += 1
        k[1] += r["keep"]
    summ = {"n_done": len(rows), "n_kept": len(kept), "kept_by_category": per_cat,
            "reasons": {w: sum(r["reason"].startswith(w) for r in rows) for w in
                        sorted({r["reason"].split(":")[0] for r in rows})},
            "n_tool_calls": n_calls, "audit_passed": not bad_calls, "cost_usd_list": round(cost, 3)}
    json.dump({"summary": summ, "rows": rows}, open(out / "results.json", "w"), indent=1)
    with open(out / "kept.tsv", "w") as f:
        f.write("name\tcategory\tmass_kg\tquote\tsource_url\tnote\n")
        for r in kept:
            f.write(f"{r['name']}\t{r['cat']}\t{r['mass_kg']}\t{r['quote']}\t{r['source_url']}\t{r['note']}\n")
    print(json.dumps(summ, indent=1))
    if len(kept) > 40:
        return
    for r in sorted(kept, key=lambda r: r["cat"]):
        print(f"{r['cat']:18} {r['mass_kg']:>7.3f} kg  {r['query'][:50]:50}  | {(r['quote'] or '')[:50]}")


if __name__ == "__main__":
    main()

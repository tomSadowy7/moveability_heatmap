"""More open shelves for the reachability scenes: pick bookcases / shelving / TV stands from the Amazon Berkeley Objects
listings, download and convert them (same conversion as the other furniture), keep the ones with usable open boards.

    python -m asset_curation.shelves            # -> asset_curation/indexes/abo_shelf_index.json
The existing furniture index is not changed, so room_v3 / room_v4 generation is unaffected.
"""
import csv, gzip, json, re, sys, urllib.request
import multiprocessing as mp
from pathlib import Path
M = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(M)); sys.dont_write_bytecode = True
from asset_curation import abo as A
INDEX = Path(__file__).parent / "indexes" / "abo_shelf_index.json"
N = 34


def candidates():
    with gzip.open(A.ABO_DATA / "3dmodels/metadata/3dmodels.csv.gz", "rt") as f:
        models = {r["3dmodel_id"]: r for r in csv.DictReader(f)}
    have = {a["id"] for a in json.loads(A.FURN_INDEX.read_text())}
    seen, pool = set(), {}
    for fn in sorted((A.ABO_DATA / "listings/metadata").glob("listings_*.json.gz")):
        for line in gzip.open(fn, "rt"):
            d = json.loads(line); mid = d.get("3dmodel_id")
            if not mid or mid not in models or mid in seen:
                continue
            seen.add(mid); m = models[mid]
            w, h, dp = (float(m[k]) for k in ("extent_x", "extent_y", "extent_z")); name = A._en(d.get("item_name")) or ""
            ptype = (d.get("product_type") or [{}])[0].get("value", "")
            wt = d.get("item_weight"); nv = (wt[0].get("normalized_value") or {}) if wt else {}
            if (nv.get("unit") or "").lower() != "pounds" or nv.get("value") is None:
                continue
            kg = float(nv["value"]) * A.LBS
            if mid in have or not 3 <= kg <= 100 or max(w, dp) > 2.0 or min(w, dp) < .22 or A.MULTI_ITEM.search(name):
                continue
            if re.search(r"wall[\s-]*mount|floating|corner|shoe|wire|wine", name, re.I):
                continue
            for kind in ("bookcase", "tv_stand"):
                types, pat, (lo, hi) = A.FURN_KINDS[kind]
                if ptype in types | {"SHELF", "BOOKCASE"} and re.search(pat, name, re.I) and lo <= h <= hi:
                    size = (kind, round(w * 20), round(h * 20), round(dp * 20))            # one per size (5 cm), not per color
                    pool.setdefault(size, dict(id=mid, path=m["path"], name=name, product_type=ptype, kind=kind, material_class="wood",
                                               material_from="default", friction=.4, mass=kg, mass_source="measured",
                                               extent_sorted=sorted([w, h, dp], reverse=True), max_hulls=48))
                    break
    return list(pool.values())


def main():
    C = candidates(); print(len(C), "sizes:", {k: sum(c["kind"] == k for c in C) for k in ("bookcase", "tv_stand")}, flush=True)
    C = sorted(C, key=lambda c: (c["kind"], c["id"]))[::max(1, len(C) // N)] if len(C) > N * 2 else C
    (A.ABO_DATA / "glb").mkdir(exist_ok=True)
    for c in C:
        p = A.ABO_DATA / "glb" / f"{c['id']}.glb"
        if not p.exists():
            urllib.request.urlretrieve(A.S3 + c["path"], p.with_suffix(".part")); p.with_suffix(".part").rename(p)
    print(f"downloaded {len(C)}", flush=True)
    from asset_curation.library import _by_name
    from force_data.surfaces import surfaces
    out = []
    with mp.get_context("spawn").Pool(10, maxtasksperchild=1) as pool:
        for c, r, dt in pool.imap_unordered(A._floor_worker, C):
            if "error" in r or not 20 <= r["density"] <= 9000:
                print("  dropped", c["id"], r.get("error", "density")[-80:], flush=True); continue
            r.update(kind=c["kind"], placement="furniture")
            _by_name()[r["name"]] = r; S = surfaces(r); ok = [float((L["mask"] & (L["clear"] >= .12) & (L["clear"] <= .70)).sum() * L["res"] ** 2) for L in S]
            r["open_board_m2"] = sum(a for a in ok if a >= .06); out.append(r)
            print(f"  {c['id']} {c['kind']} {[round(x, 2) for x in r['extent']]} open boards {sum(a >= .06 for a in ok)} ({r['open_board_m2']:.2f} m2) {c['name'][:50]}", flush=True)
    out = [r for r in out if r["open_board_m2"] >= .12]
    INDEX.write_text(json.dumps(sorted(out, key=lambda r: r["name"]), indent=0)); print("kept", len(out), {s: sum(r["split"] == s for r in out) for s in ("train", "test")})


if __name__ == "__main__":
    main()

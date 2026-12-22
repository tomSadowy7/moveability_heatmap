"""Google Scanned Objects (GSO) with web-sourced masses, converted like the ABO / YCB / ASOS objects (room_v4).

    python -m asset_curation.gso convert     # data/gso_models/<name>/ -> assets/gso_v4/<name>/ + asset_curation/indexes/gso_v4_index.json
    python -m asset_curation.gso check       # size / density report

Meshes: Google Research, "Google Scanned Objects" (Downs et al., ICRA 2022), CC BY 4.0, downloaded from Gazebo Fuel
(fuel.gazebosim.org/1.0/GoogleResearch/models/<name>). Metres, z up, one textured mesh per object; used as is.

Masses: looked up on the web (asset_curation.mass_lookup: Haiku with web search, strict filter), then reviewed by
hand against the renders (runs/mass_lookup_gso_all/review.tsv, verdict == "ok"). Excluded on review: wrong or doubtful
weights, scans of several separate pieces, scans of a retail box whose weight is the bare device, and the categories
personal care / supplements / other. Each entry keeps the source URL and the quoted text.

Split: about 15 % held out ("test"), chosen per category (at least 1 in each category with 4 or more objects) by a hash
of the name, so test rooms contain unseen objects of every kind.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import zlib

import numpy as np

from asset_curation.abo import REPO, meshes_to_asset

DATA = REPO / "data" / "gso_models"
ASSETS = REPO / "assets"
OUT_DIR = ASSETS / "gso_v4"
REVIEW = REPO / "runs" / "mass_lookup_gso_all" / "review.tsv"
RESULTS = REPO / "runs" / "mass_lookup_gso_all" / "results.json"
SIZE_OK = (0.01, 0.60)           # smallest / largest extent (m); 0.60 admits full-size keyboards and board-game boxes
DENSITY_OK = (20.0, 9000.0)      # kg/m^3 over the convex collision volume; outside = wrong weight or broken mesh
TEST_FRAC = 0.15


def _clean(name):
    return re.sub(r"_[A-Za-z0-9]{11}$", "", name).replace("_", " ")


def candidates():
    """Reviewed rows with verdict ok, plus the lookup's source URL / quote."""
    rows = [r for r in csv.DictReader(open(REVIEW), delimiter="\t") if r["verdict"] == "ok"]
    look = {r["name"]: r for r in json.loads(RESULTS.read_text())["rows"]}
    out = []
    for r in rows:
        lk = look.get(r["name"], {})
        out.append(dict(name=r["name"], category=r["category"], mass=float(r["mass_kg"]),
                        source_url=lk.get("source_url"), quote=lk.get("quote")))
    return out


# colour / edition variants of one product: always on the same side of the split (else "unseen" objects are seen)
FAMILIES = ((r"Seagate_1TB_Backup_Plus_portable_drive", "seagate_backup_plus"), (r"Nintendo_3DSXL", "3dsxl"),
            (r"Razer_Black[Ww]idow", "razer_blackwidow"))


def _family(name):
    for pat, fam in FAMILIES:
        if re.search(pat, name):
            return fam
    return name


def splits(cands):
    """~15 % test per category (>= 1 for categories with >= 4 objects), whole product families at a time,
    deterministic by a hash of the family name."""
    test = set()
    by = {}
    for c in cands:
        by.setdefault(c["category"], {}).setdefault(_family(c["name"]), []).append(c["name"])
    for cat, fams in by.items():
        n = sum(len(v) for v in fams.values())
        k = int(round(TEST_FRAC * n))
        if n >= 4:
            k = max(k, 1)
        got = 0
        for fam in sorted(fams, key=lambda f: zlib.crc32(f.encode())):
            if got >= k:
                break
            test |= set(fams[fam])
            got += len(fams[fam])
    return test


def convert_one(c, split):
    import trimesh
    from PIL import Image
    od = OUT_DIR / c["name"]
    cache = od / "entry.json"
    if cache.exists():
        e = json.loads(cache.read_text())
        e["split"] = split                      # the split may change without reconverting
        return e
    src = DATA / c["name"]
    m = trimesh.load(src / "meshes" / "model.obj", force="mesh", process=False)
    img = Image.open(src / "materials" / "textures" / "texture.png")
    uv = getattr(m.visual, "uv", None)
    if uv is None or len(uv) != len(m.vertices):
        return dict(id=c["name"], error="mesh has no per-vertex UVs")
    m.visual = trimesh.visual.TextureVisuals(uv=uv, image=img)
    geo = meshes_to_asset([m], od, c["name"])
    if "error" in geo:
        return dict(id=c["name"], error=geo["error"])
    e = dict(name=f"gso_{c['name']}", source="gso", id=c["name"], title=_clean(c["name"]), category=c["category"],
             **geo, mass=c["mass"], mass_source="web lookup, reviewed (GSO; runs/mass_lookup_gso_all)",
             mass_url=c["source_url"], mass_quote=c["quote"], density=c["mass"] / geo["volume"], split=split)
    cache.write_text(json.dumps(e))
    return e


def _safe(args):
    import traceback
    c, split = args
    try:
        return convert_one(c, split)
    except Exception:  # noqa: BLE001
        return dict(id=c["name"], error=traceback.format_exc(limit=3))


def convert(workers):
    import multiprocessing as mp
    cands = candidates()
    test = splits(cands)
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        res = list(pool.imap_unordered(_safe, [(c, "test" if c["name"] in test else "train") for c in cands]))
    ok = [r for r in res if "error" not in r]
    bad = [r for r in res if "error" in r]
    size_bad = [r for r in ok if not (SIZE_OK[0] <= min(r["extent"]) and max(r["extent"]) <= SIZE_OK[1])]
    dens_bad = [r for r in ok if not (DENSITY_OK[0] <= r["density"] <= DENSITY_OK[1])]
    keep = [r for r in ok if r not in size_bad and r not in dens_bad]
    (REPO / "asset_curation" / "indexes" / "gso_v4_index.json").write_text(json.dumps(sorted(keep, key=lambda r: r["name"]), indent=0))
    print(f"gso: {len(cands)} candidates, converted {len(ok)}, kept {len(keep)} "
          f"({sum(r['split'] == 'test' for r in keep)} test), errors {len(bad)}")
    for r in size_bad:
        print(f"  size filter  {r['id']}: extent {np.round(np.array(r['extent']) * 100, 1)} cm")
    for r in dens_bad:
        print(f"  density filter {r['id']}: {r['density']:.0f} kg/m^3 (mass {r['mass']} kg, convex volume "
              f"{r['volume'] * 1e6:.0f} cm^3)")
    for r in bad:
        print("  error", r["id"], r["error"].strip().splitlines()[-1][:160])


def check():
    R = json.loads((REPO / "asset_curation" / "indexes" / "gso_v4_index.json").read_text())
    m = np.array([r["mass"] for r in R]); d = np.array([r["density"] for r in R])
    print(f"{len(R)} objects ({sum(r['split'] == 'test' for r in R)} test); mass kg p10/50/90 "
          f"{np.round(np.percentile(m, [10, 50, 90]), 3)}; density kg/m^3 p10/50/90 {np.round(np.percentile(d, [10, 50, 90]))}")
    for r in sorted(R, key=lambda r: r["density"]):
        print(f"  {r['density']:7.0f} kg/m^3  {r['mass']:6.3f} kg  {r['split']:5}  {r['category'][:12]:12} {r['title'][:50]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("convert", "check"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    convert(a.workers) if a.cmd == "convert" else check()

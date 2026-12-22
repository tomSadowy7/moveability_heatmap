"""Amazon Berkeley Objects (ABO, CC BY 4.0, credit: Amazon.com) as tabletop clutter with real listing weights.

    python -m asset_curation.abo select      # listings -> assets/abo_candidates.json (filters below)
    python -m asset_curation.abo download    # fetch only the selected .glb files -> data/abo/glb/
    python -m asset_curation.abo convert     # glb -> MuJoCo assets in assets/abo/<id>/ + asset_curation/indexes/abo_index.json

Selection (from the listing metadata in data/abo/listings and data/abo/3dmodels/metadata):
  - has a 3D model and a listing weight; largest side <= 45 cm, smallest >= 1.5 cm, weight 0.02-15 kg;
  - not a ceiling/wall fixture (LIGHT_FIXTURE, names with wall-mount / ceiling / pendant / sconce ...);
  - not a multi-item listing ("2-pack", "set of 3", "pair", ...), whose weight is not one object's weight.
Mass = listing weight (measured by the seller, "measured" in the index). Friction = from the material class
(listing `material`, else keywords in the product name), see MATERIAL_CLASSES. Conversion: glTF (y-up) -> z-up,
centred in x/y with the lowest point at z=0; one visual OBJ + PNG per glTF material (textures downscaled);
collision = CoACD convex pieces; density = mass / total convex volume (objects with implausible density dropped).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ABO_DATA = REPO / "data" / "abo"
OUT_DIR = REPO / "assets" / "abo"
CANDIDATES = REPO / "assets" / "abo_candidates.json"
INDEX = Path(__file__).parent / "indexes" / "abo_index.json"
S3 = "https://amazon-berkeley-objects.s3.amazonaws.com/3dmodels/original/"

# material class -> sliding friction against a wooden / laminate surface (MuJoCo uses the max of the pair, and the
# furniture is 0.3, so this value is what counts). Mid-range of typical published dry coefficients.
MATERIAL_CLASSES = {
    "rubber": 0.9, "fabric": 0.6, "leather": 0.55, "stone": 0.55, "paper": 0.45, "wood": 0.45,
    "ceramic": 0.4, "plastic": 0.35, "glass": 0.3, "metal": 0.3,
}
DEFAULT_CLASS = "plastic"
_KEYWORDS = [  # (class, keywords), checked in order; covers the multilingual strings seen in ABO listings
    ("rubber", ["rubber", "silicone", "neoprene", "caucho", "gomma"]),
    ("ceramic", ["ceramic", "stoneware", "earthenware", "porcelain", "clay", "terracotta", "cerámica", "ceramica",
                 "céramique", "陶", "dolomite"]),
    ("glass", ["glass", "vidrio", "vetro", "verre", "crystal"]),
    ("stone", ["stone", "marble", "concrete", "cement", "granite", "slate", "mármol", "marmo", "石"]),
    ("metal", ["metal", "steel", "iron", "alumin", "brass", "copper", "zinc", "alloy", "chrome", "tin", "acero",
               "hierro", "metallo", "ferro", "métal"]),
    ("wood", ["wood", "bamboo", "mdf", "rattan", "wicker", "jute", "madera", "legno", "bois", "pine", "oak", "walnut",
              "acacia", "mango", "teak", "木"]),
    ("leather", ["leather", "cuero", "pelle", "cuir"]),
    ("paper", ["paper", "cardboard", "cardstock", "carton", "cartón"]),
    ("fabric", ["fabric", "cotton", "polyester", "linen", "canvas", "velvet", "wool", "felt", "microfiber", "nylon",
                "acrylic fiber", "textile", "algodón", "cotone", "coton", "faux fur", "fleece", "fibra"]),
    ("plastic", ["plastic", "resin", "polyresin", "acrylic", "vinyl", "abs", "polypropylene", "polyethylene", "pvc",
                 "melamine", "plástico", "plastica"]),
]
EXCLUDE_TYPES = {"LIGHT_FIXTURE"}
EXCLUDE_NAME = re.compile(r"wall[\s-]*mount|ceiling|pendant|sconce|flush[\s-]*mount|chandelier", re.I)
MULTI_ITEM = re.compile(r"\b\d+\s*-?\s*(pack|pk|count|ct|pcs|pieces)\b|\bpack of\b|\bset of\b|\bpairs?\b|\bset\b|"
                        r"\(\s*\d+\s*\)|\bbundle\b|\b\d+\s*x\s+\w", re.I)
LBS = 0.45359237


def material_class(material: str | None, name: str | None):
    for text, how in ((material, "listing"), (name, "name")):
        t = (text or "").lower()
        if not t:
            continue
        t = t.replace("stone & beam", "")                  # brand name, not a material
        for cls, kws in _KEYWORDS:
            if any(k in t for k in kws):
                return cls, how
    return DEFAULT_CLASS, "default"


def _en(v):
    if not v:
        return None
    for x in v:
        if str(x.get("language_tag", "")).startswith("en"):
            return x.get("value")
    return v[0].get("value")


def select():
    models = {}
    with gzip.open(ABO_DATA / "3dmodels" / "metadata" / "3dmodels.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            models[r["3dmodel_id"]] = r
    seen, out, drop = set(), [], {}
    for fn in sorted((ABO_DATA / "listings" / "metadata").glob("listings_*.json.gz")):
        with gzip.open(fn, "rt") as f:
            for line in f:
                d = json.loads(line)
                mid = d.get("3dmodel_id")
                if not mid or mid not in models or mid in seen:
                    continue
                seen.add(mid)
                m = models[mid]
                ext = sorted(float(m[k]) for k in ("extent_x", "extent_y", "extent_z"))
                name = _en(d.get("item_name")) or ""
                ptype = (d.get("product_type") or [{}])[0].get("value", "")
                w = d.get("item_weight")
                wkg = None
                if w:
                    nv = w[0].get("normalized_value") or {}
                    if (nv.get("unit") or "").lower() == "pounds" and nv.get("value") is not None:
                        wkg = float(nv["value"]) * LBS

                def reject(why):
                    drop[why] = drop.get(why, 0) + 1
                if wkg is None:
                    reject("no weight"); continue
                if ext[2] > 0.45 or ext[0] < 0.015:
                    reject("size"); continue
                if not 0.02 <= wkg <= 15.0:
                    reject("weight range"); continue
                if ptype in EXCLUDE_TYPES or EXCLUDE_NAME.search(name):
                    reject("fixture"); continue
                if MULTI_ITEM.search(name):
                    reject("multi-item listing"); continue
                mat = _en(d.get("material"))
                cls, how = material_class(mat, name)
                out.append(dict(id=mid, path=m["path"], name=name, product_type=ptype, listing_material=mat,
                                material_class=cls, material_from=how, friction=MATERIAL_CLASSES[cls],
                                mass=wkg, mass_source="measured", extent_sorted=ext))
    CANDIDATES.write_text(json.dumps(out, indent=0))
    print(f"selected {len(out)} of {len(models)} 3D models; dropped: {drop}")
    from collections import Counter
    print("material classes:", Counter(o["material_class"] for o in out).most_common())
    print("material from:", Counter(o["material_from"] for o in out).most_common())
    print("product types:", Counter(o["product_type"] for o in out).most_common(15))


def download(workers=16):
    import concurrent.futures as cf
    import urllib.request
    cands = json.loads(CANDIDATES.read_text())
    dst = ABO_DATA / "glb"
    dst.mkdir(parents=True, exist_ok=True)

    def get(c):
        p = dst / f"{c['id']}.glb"
        if p.exists() and p.stat().st_size > 0:
            return 0
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(S3 + c["path"], tmp)
        tmp.rename(p)
        return p.stat().st_size

    total = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, n in enumerate(ex.map(get, cands)):
            total += n
            if i % 50 == 0:
                print(f"{i}/{len(cands)} ({total / 1e9:.2f} GB new)", flush=True)
    print(f"done: {len(cands)} models in {dst} ({total / 1e9:.2f} GB downloaded this run)")


# ---------------------------------------------------------------- conversion
Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
TEX_MAX = 1024
COLLISION_MAX_FACES = 50000
MAX_VIS_PARTS = 12


def _texture_image(mat):
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    return img


def _base_rgba(mat):
    f = getattr(mat, "baseColorFactor", None)
    if f is None:
        f = getattr(mat, "main_color", None)
    if f is None:
        return [0.7, 0.7, 0.7, 1.0]
    f = np.asarray(f, float).ravel()[:4]
    if f.max() > 1.0:
        f = f / 255.0
    return [float(x) for x in f] + [1.0] * (4 - len(f))


def meshes_to_asset(meshes, od, key, coacd_threshold=0.08, max_hulls=24):
    """Shared by ABO / YCB / ASOS. meshes: trimesh.Trimesh in metres, z up (any position). Centres them in x/y with
    the lowest point at z=0, writes one visual OBJ (+ PNG) per material and CoACD collision pieces into `od`.
    Returns the geometric part of an index entry (no mass), or dict(error=...)."""
    import coacd
    import trimesh
    from PIL import Image
    coacd.set_log_level("error")
    od.mkdir(parents=True, exist_ok=True)
    if not meshes:
        return dict(error="no meshes")
    allv = np.concatenate([m.vertices for m in meshes])
    lo, hi = allv.min(0), allv.max(0)
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    for m in meshes:
        m.apply_translation(shift)

    # ---- visuals: group by material, one OBJ (+ PNG) per group
    groups = {}
    for m in meshes:
        mat = getattr(m.visual, "material", None)
        gk = id(mat) if mat is not None else -1
        groups.setdefault(gk, (mat, []))[1].append(m)
    groups = sorted(groups.values(), key=lambda g: -sum(len(x.faces) for x in g[1]))
    if len(groups) > MAX_VIS_PARTS:                       # fold the smallest groups into one untextured part
        rest = [x for g in groups[MAX_VIS_PARTS - 1:] for x in g[1]]
        groups = groups[:MAX_VIS_PARTS - 1] + [(None, rest)]
    visuals = []
    for k, (mat, ms) in enumerate(groups):
        img = _texture_image(mat) if mat is not None else None
        uv_ok = img is not None and all(getattr(x.visual, "uv", None) is not None and len(x.visual.uv) == len(x.vertices)
                                        for x in ms)
        merged = trimesh.util.concatenate(ms)
        obj_path = od / f"vis{k}.obj"
        if uv_ok:
            uv = np.concatenate([x.visual.uv for x in ms])
            _write_obj(obj_path, merged.vertices, merged.faces, uv)
            im = img.convert("RGB")
            if max(im.size) > TEX_MAX:
                sc = TEX_MAX / max(im.size)
                im = im.resize((max(1, int(im.size[0] * sc)), max(1, int(im.size[1] * sc))), Image.LANCZOS)
            tex_path = od / f"vis{k}.png"
            im.save(tex_path)
            visuals.append(dict(mesh=str(obj_path.relative_to(REPO)), texture=str(tex_path.relative_to(REPO)),
                                rgba=[1, 1, 1, 1]))
        else:
            _write_obj(obj_path, merged.vertices, merged.faces, None)
            visuals.append(dict(mesh=str(obj_path.relative_to(REPO)), texture=None,
                                rgba=_base_rgba(mat) if mat is not None else [0.7, 0.7, 0.7, 1.0]))

    # ---- collision: CoACD on the whole object (on a simplified copy: convex pieces do not need full detail, and
    #      CoACD time grows quickly with face count)
    whole = trimesh.util.concatenate([trimesh.Trimesh(m.vertices, m.faces, process=False) for m in meshes])
    whole.merge_vertices()
    if len(whole.faces) > COLLISION_MAX_FACES:
        whole = whole.simplify_quadric_decimation(face_count=COLLISION_MAX_FACES)
    cm = coacd.Mesh(np.asarray(whole.vertices), np.asarray(whole.faces))
    parts = coacd.run_coacd(cm, threshold=coacd_threshold, max_convex_hull=max_hulls, preprocess_mode="auto",
                            seed=zlib.crc32(key.encode()) % (2 ** 31))
    cols, vol = [], 0.0
    for k, (v, f) in enumerate(parts):
        h = trimesh.Trimesh(v, f, process=True).convex_hull
        if h.volume <= 1e-9:
            continue
        p = od / f"col{k}.obj"
        _write_obj(p, h.vertices, h.faces, None)
        cols.append(str(p.relative_to(REPO)))
        vol += float(h.volume)
    if not cols:
        return dict(error="no collision pieces")
    ext = (hi - lo).tolist()
    allv = np.concatenate([m.vertices for m in meshes])
    return dict(extent=[float(e) for e in ext], zmin=0.0, center=[0.0, 0.0, float(ext[2] / 2)],
                rxy=float(np.hypot(allv[:, 0], allv[:, 1]).max()), volume=vol, n_coll=len(cols),
                has_tex=any(v["texture"] for v in visuals), visuals=visuals, collision=cols)


def convert_one(c, coacd_threshold=0.08, max_hulls=24):
    """Convert one ABO candidate; returns its index entry, or a dict with 'error'."""
    import trimesh
    scene = trimesh.load(ABO_DATA / "glb" / f"{c['id']}.glb", force="scene", process=False)
    meshes = []
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        g = scene.geometry[gname]
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        m = g.copy()
        m.apply_transform(Y_UP_TO_Z_UP @ T)
        meshes.append(m)
    geo = meshes_to_asset(meshes, OUT_DIR / c["id"], c["id"], coacd_threshold, max_hulls)
    if "error" in geo:
        return dict(id=c["id"], error=geo["error"])
    return dict(name=f"abo_{c['id']}", source="abo", id=c["id"], title=c["name"], product_type=c["product_type"],
                **geo, mass=float(c["mass"]), mass_source=c["mass_source"], density=float(c["mass"] / geo["volume"]),
                material_class=c["material_class"], material_from=c["material_from"], friction=float(c["friction"]),
                split="test" if zlib.crc32(c["id"].encode()) % 5 == 0 else "train")


def _write_obj(path, V, F, UV):
    with open(path, "w") as f:
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        if UV is not None:
            for t in UV:
                f.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
            for a, b, c in F + 1:
                f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
        else:
            for a, b, c in F + 1:
                f.write(f"f {a} {b} {c}\n")


DENSITY_OK = (20.0, 9000.0)       # kg/m^3 against the convex volume; outside = wrong weight or broken mesh


def _convert_worker(c):
    """Convert one model, caching the result in assets/abo/<id>/entry.json so reruns skip finished models."""
    import traceback
    cache = OUT_DIR / c["id"] / "entry.json"
    if cache.exists():
        return json.loads(cache.read_text())
    try:
        r = convert_one(c, max_hulls=c.get("max_hulls", 24))
    except Exception:  # noqa: BLE001 - report and continue with the other models
        return dict(id=c["id"], error=traceback.format_exc(limit=2))
    if "error" not in r:
        cache.write_text(json.dumps(r))
    return r


def convert(workers=8, limit=0, ids=None):
    import multiprocessing as mp
    cands = json.loads(CANDIDATES.read_text())
    if ids:
        cands = [c for c in cands if c["id"] in set(ids)]
    if limit:
        cands = cands[:limit]
    cands = [c for c in cands if (ABO_DATA / "glb" / f"{c['id']}.glb").exists()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out, errs, bad_density = [], [], []
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=10) as pool:
        for i, r in enumerate(pool.imap_unordered(_convert_worker, cands)):
            if "error" in r:
                errs.append(r)
            elif not DENSITY_OK[0] <= r["density"] <= DENSITY_OK[1]:
                bad_density.append(r)
            else:
                out.append(r)
            if i % 25 == 0:
                print(f"{i}/{len(cands)} ok={len(out)} err={len(errs)} bad_density={len(bad_density)}", flush=True)
    out.sort(key=lambda r: r["name"])
    INDEX.write_text(json.dumps(out, indent=0))
    print(f"kept {len(out)}/{len(cands)}; errors {len(errs)}; implausible density {len(bad_density)}")
    for r in bad_density[:20]:
        print(f"  density {r['density']:.0f} kg/m3: {r['mass']:.2f} kg, vol {r['volume'] * 1e3:.2f} L - {r['title'][:60]}")
    for r in errs[:5]:
        print("  error", r["id"], r["error"].strip().splitlines()[-1][:150])


# ---------------------------------------------------------------- small floor furniture (2026-12-01)
FLOOR_CANDIDATES = REPO / "assets" / "abo_floor_candidates.json"
FLOOR_INDEX = Path(__file__).parent / "indexes" / "abo_floor_index.json"
FLOOR_KINDS = {   # kind -> (product types, name pattern)
    "side_table": ({"TABLE", "HOME_FURNITURE_AND_DECOR"},
                   r"side table|end table|accent table|nightstand|bedside|lamp table|table d'appoint|table de chevet"),
    "chair": ({"CHAIR", "HOME_FURNITURE_AND_DECOR"}, r"\bchair\b|chaise|stuhl|silla"),
    "ottoman": ({"OTTOMAN", "HOME_FURNITURE_AND_DECOR"}, r"ottoman"),
    "pouf": ({"OTTOMAN", "HOME_FURNITURE_AND_DECOR", "HOME"}, r"\bpouf\b|\bpouffe\b"),
}


def select_floor(per_kind=6):
    """Small furniture (largest side 45-80 cm, 2-15 kg) placed on the floor in rooms: `per_kind` distinct products
    per kind, spread across sizes. A later audit keeps 3 per kind."""
    models = {}
    with gzip.open(ABO_DATA / "3dmodels" / "metadata" / "3dmodels.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            models[r["3dmodel_id"]] = r
    seen, pool = set(), {k: {} for k in FLOOR_KINDS}
    for fn in sorted((ABO_DATA / "listings" / "metadata").glob("listings_*.json.gz")):
        with gzip.open(fn, "rt") as f:
            for line in f:
                d = json.loads(line)
                mid = d.get("3dmodel_id")
                if not mid or mid not in models or mid in seen:
                    continue
                seen.add(mid)
                m = models[mid]
                ext = sorted((float(m[k]) for k in ("extent_x", "extent_y", "extent_z")), reverse=True)
                name = _en(d.get("item_name")) or ""
                ptype = (d.get("product_type") or [{}])[0].get("value", "")
                w = d.get("item_weight")
                nv = (w[0].get("normalized_value") or {}) if w else {}
                if (nv.get("unit") or "").lower() != "pounds" or nv.get("value") is None:
                    continue
                kg = float(nv["value"]) * LBS
                if not (0.45 < ext[0] <= 0.80 and 2.0 <= kg <= 15.0) or MULTI_ITEM.search(name):
                    continue
                for kind, (types, pat) in FLOOR_KINDS.items():
                    if ptype in types and re.search(pat, name, re.I) and not (kind == "ottoman" and re.search("pouf", name, re.I)):
                        mat = _en(d.get("material"))
                        cls, how = material_class(mat, name)
                        pool[kind].setdefault(_product_key(name), dict(
                            id=mid, path=m["path"], name=name, product_type=ptype, kind=kind, listing_material=mat,
                            material_class=cls, material_from=how, friction=MATERIAL_CLASSES[cls], mass=kg,
                            mass_source="measured", extent_sorted=ext))
                        break
    out = []
    for kind, prods in pool.items():
        g = sorted(prods.values(), key=lambda c: np.prod(c["extent_sorted"]))
        idx = np.unique(np.round(np.linspace(0, len(g) - 1, min(per_kind, len(g)))).astype(int)) if g else []
        out += [g[i] for i in idx]
        print(f"{kind}: {len(prods)} distinct products, picked {len(idx)}")
    FLOOR_CANDIDATES.write_text(json.dumps(out, indent=0))


def _floor_worker(c):
    import time
    t0 = time.time()
    print(f"  start  {c['kind']:10s} {c['name'][:60]}", flush=True)
    r = _convert_worker(c)
    return c, r, time.time() - t0


def convert_floor(workers=0, cands_path=None):
    """Convert the floor-furniture candidates in parallel (one process per object), print progress and a check
    table (mesh size vs listing size, density). Results are cached in assets/abo/<id>/entry.json."""
    import multiprocessing as mp
    import os
    import time
    import urllib.request
    cands = json.loads((cands_path or FLOOR_CANDIDATES).read_text())
    for c in cands:                                        # download any missing model
        p = ABO_DATA / "glb" / f"{c['id']}.glb"
        if not p.exists():
            print("downloading", c["id"], flush=True)
            urllib.request.urlretrieve(S3 + c["path"], p.with_suffix(".part"))
            p.with_suffix(".part").rename(p)
    todo = [c for c in cands if not (OUT_DIR / c["id"] / "entry.json").exists()]
    n = workers or min(len(todo), os.cpu_count() or 8) or 1
    print(f"{len(cands)} candidates, {len(cands) - len(todo)} already converted, converting {len(todo)} "
          f"with {n} processes", flush=True)
    t0, done = time.time(), 0
    with mp.get_context("spawn").Pool(n, maxtasksperchild=1) as pool:
        for c, r, dt in pool.imap_unordered(_floor_worker, todo):
            done += 1
            status = "ERROR " + r["error"].strip().splitlines()[-1][:80] if "error" in r else "ok"
            print(f"[{done}/{len(todo)}] {time.time() - t0:5.0f}s  done {c['kind']:10s} in {dt:4.0f}s  {status}  "
                  f"{c['name'][:50]}", flush=True)
    print("\ncheck: kind, listing kg, mesh vs listing size (cm), density kg/m3")
    for c in cands:
        p = OUT_DIR / c["id"] / "entry.json"
        if not p.exists():
            print(f"  {c['kind']:10s} NOT CONVERTED  {c['name'][:60]}")
            continue
        e = json.loads(p.read_text())
        mesh = sorted(e["extent"], reverse=True)
        print(f"  {c['kind']:10s} {c['mass']:5.1f} kg  mesh {'x'.join(str(round(x * 100)) for x in mesh):>9} vs "
              f"listing {'x'.join(str(round(x * 100)) for x in c['extent_sorted']):>9}  density {e['density']:5.0f}  "
              f"{c['id']}  {c['name'][:55]}")
    print(f"total {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- room furniture (2026-12-01)
FURN_CANDIDATES = REPO / "assets" / "abo_furniture_candidates.json"
FURN_INDEX = Path(__file__).parent / "indexes" / "abo_furniture_index.json"
FURN_KINDS = {  # kind -> (product types, name pattern, height range m); objects are placed on these pieces
    "dining_table": ({"TABLE", "HOME_FURNITURE_AND_DECOR", "FURNITURE"},
                     r"dining table|kitchen table|pub table|bistro table|counter height table", (0.65, 1.10)),
    "desk": ({"DESK", "TABLE", "HOME_FURNITURE_AND_DECOR", "FURNITURE", "OFFICE_PRODUCTS"}, r"\bdesk\b", (0.65, 1.20)),
    "coffee_table": ({"TABLE", "HOME_FURNITURE_AND_DECOR", "FURNITURE"}, r"coffee table|cocktail table", (0.30, 0.60)),
    "console_table": ({"TABLE", "HOME_FURNITURE_AND_DECOR", "FURNITURE"},
                      r"console table|sofa table|entryway table|hall table", (0.65, 1.00)),
    "side_table": ({"TABLE", "HOME_FURNITURE_AND_DECOR", "FURNITURE", "CABINET"},
                   r"side table|end table|accent table|nightstand|bedside", (0.40, 0.80)),
    "bookcase": ({"SHELF", "BOOKCASE", "HOME_FURNITURE_AND_DECOR", "FURNITURE", "STORAGE_RACK"},
                 r"bookcase|bookshelf|shelf unit|shelving|etagere|ladder shelf|cube storage|cube organizer", (0.60, 2.00)),
    "cabinet": ({"CABINET", "DRESSER", "HOME_FURNITURE_AND_DECOR", "FURNITURE", "STORAGE_DRAWER"},
                r"cabinet|dresser|sideboard|buffet|credenza|chest of drawers|storage chest", (0.50, 1.30)),
    "tv_stand": ({"TABLE", "HOME_FURNITURE_AND_DECOR", "FURNITURE", "CABINET", "STAND"},
                 r"tv stand|media console|entertainment center|tv console", (0.40, 0.90)),
}


def select_furniture(per_kind=5):
    """Room furniture from ABO: `per_kind` distinct products per kind (English listings preferred), spread across
    weight. Weight 3-100 kg, footprint <= 2.2 m."""
    models = {}
    with gzip.open(ABO_DATA / "3dmodels" / "metadata" / "3dmodels.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            models[r["3dmodel_id"]] = r
    seen, pool = set(), {k: {} for k in FURN_KINDS}
    for fn in sorted((ABO_DATA / "listings" / "metadata").glob("listings_*.json.gz")):
        with gzip.open(fn, "rt") as f:
            for line in f:
                d = json.loads(line)
                mid = d.get("3dmodel_id")
                if not mid or mid not in models or mid in seen:
                    continue
                seen.add(mid)
                m = models[mid]
                w, h, dp = (float(m[k]) for k in ("extent_x", "extent_y", "extent_z"))     # glTF: y is up
                name = _en(d.get("item_name")) or ""
                ptype = (d.get("product_type") or [{}])[0].get("value", "")
                wt = d.get("item_weight")
                nv = (wt[0].get("normalized_value") or {}) if wt else {}
                if (nv.get("unit") or "").lower() != "pounds" or nv.get("value") is None:
                    continue
                kg = float(nv["value"]) * LBS
                if not 3.0 <= kg <= 100.0 or max(w, dp) > 2.2 or MULTI_ITEM.search(name) or not name.isascii():
                    continue
                for kind, (types, pat, (hlo, hhi)) in FURN_KINDS.items():
                    if ptype in types and re.search(pat, name, re.I) and hlo <= h <= hhi:
                        pool[kind].setdefault(_product_key(name), dict(
                            id=mid, path=m["path"], name=name, product_type=ptype, kind=kind, listing_material=None,
                            material_class="wood", material_from="default", friction=0.4, mass=kg,
                            mass_source="measured", extent_sorted=sorted([w, h, dp], reverse=True), max_hulls=48))
                        break
    out = []
    for kind, prods in pool.items():
        g = sorted(prods.values(), key=lambda c: c["mass"])
        idx = np.unique(np.round(np.linspace(0, len(g) - 1, min(per_kind, len(g)))).astype(int)) if g else []
        out += [g[i] for i in idx]
        print(f"{kind}: {len(prods)} distinct products, picked {len(idx)}: "
              + ", ".join(f"{g[i]['mass']:.0f} kg" for i in idx))
    FURN_CANDIDATES.write_text(json.dumps(out, indent=0))


# ---------------------------------------------------------------- manual exclusions
# From the weight audit (assets/abo_audit.csv), reviewed by hand on 2026-12-01: the listing weight is not the weight
# of the modelled object, or the mesh does not match the listing's size.
EXCLUDE = {
    **{i: "weight includes the power adapter, which is not modelled (density ~2400 kg/m3)" for i in (
        "B076YL2CTT", "B076YS4SJT", "B076YRSWGH", "B076YJFGCW", "B076YRSP32", "B076YRSWH3", "B076YKYHCB", "B076YRSWH2")},
    **{i: "mesh 44 cm vs listing 22 cm: mesh scale unreliable" for i in (
        "B07QHKV3ZP", "B07QC8C8TT", "B07QB8LPPF", "B07QFB5H6Y")},
    "B00NO73Q84": "listing weight too heavy for one cable (pack or packaging)",
    "B073NZS57V": "density 4300 kg/m3: shipping weight or includes the power supply",
    "B07HK3HJ1Q": "density 2600 kg/m3 and mesh half the listed size",
    "B0824FH9GS": "mesh 43x42x42 cm vs listing 72x28x25 cm: different geometry",
    "B07HK83QRB": "mesh ~2x larger than the listing dimensions",
    "B075HWDTHZ": "mesh 10 cm vs listing 23 cm (density 9900 kg/m3)",
    "B077X5Y6GM": "mesh 39x11x4 cm vs listing 11x11x4 cm: wrong geometry",
    "B07B7DMNZC": "a 100 cm table modelled at 27 cm",
    "B07QFB5MXX": "mesh half the listed size (density 9400 kg/m3)",
    "B07QB8L3L5": "density 4600 kg/m3: too heavy for its size",
    "B075YLTF49": "4.5 kg for a 38 cm print (density 1800 kg/m3)",
}


# curation (2026-12-01): ABO's tabletop-sized items are mostly wall decor and colour variants of the same product
WALL_ITEM = re.compile(r"wall art|wall decor|\bprint\b|canvas|framed|poster|painting|photograph|wall clock|"
                       r"\bmirror\b|wall[\s-]*mount|stool|creeper|\bframe\b|\bclock\b", re.I)
CAP_PER_TYPE = 3                 # at most 3 objects per ABO product type (decided 2026-12-01)


def _product_key(title):
    """Product name without brand prefix and variant suffix ('..., 14"H, White' -> one product)."""
    t = re.sub(r"^\s*(amazon\s*brand\s*\W*\s*)", "", title, flags=re.I)
    return re.sub(r",.*", "", t).strip().lower()


def curate(entries):
    """Drop wall decor / paintings and garage furniture, keep one listing per product, cap planters and vases
    (keeping sizes spread across the range). Returns (kept, counts of what was dropped)."""
    drop = {"wall decor / painting / mirror / stool": 0, "colour or size variant": 0, "type cap": 0}
    keep = []
    for e in entries:
        if e["product_type"] in ("WALL_ART", "HOME_MIRROR") or WALL_ITEM.search(e["title"]):
            drop["wall decor / painting / mirror / stool"] += 1
        else:
            keep.append(e)
    seen, uniq = set(), []
    for e in sorted(keep, key=lambda e: e["id"]):
        k = (e["product_type"], _product_key(e["title"]))
        if k in seen:
            drop["colour or size variant"] += 1
            continue
        seen.add(k); uniq.append(e)
    out = []
    for t in sorted({e["product_type"] for e in uniq}):
        g = sorted((e for e in uniq if e["product_type"] == t), key=lambda e: e["volume"])
        cap = CAP_PER_TYPE
        if cap and len(g) > cap:
            idx = np.unique(np.round(np.linspace(0, len(g) - 1, cap)).astype(int))
            drop["type cap"] += len(g) - len(idx)
            g = [g[i] for i in idx]
        out += g
    return out, drop


def build_index():
    """asset_curation/indexes/abo_index.json from the cached conversions, minus implausible densities, EXCLUDE, and curation."""
    cands = json.loads(CANDIDATES.read_text())
    out, miss, bad, excl = [], 0, 0, 0
    for c in cands:
        p = OUT_DIR / c["id"] / "entry.json"
        if not p.exists():
            miss += 1; continue
        e = json.loads(p.read_text())
        if c["id"] in EXCLUDE:
            excl += 1; continue
        if not DENSITY_OK[0] <= e["density"] <= DENSITY_OK[1]:
            bad += 1; continue
        out.append(e)
    n_checked = len(out)
    out, dropped = curate(out)
    INDEX.write_text(json.dumps(sorted(out, key=lambda r: r["name"]), indent=0))
    print(f"ABO index: {len(out)} objects (of {len(cands)} selected; not converted {miss}, excluded by review {excl}, "
          f"implausible density {bad}; curation of {n_checked}: dropped {dropped})")


# ---------------------------------------------------------------- weight audit
_DIM_UNITS = {"inches": 0.0254, "inch": 0.0254, "centimeters": 0.01, "millimeters": 0.001, "meters": 1.0, "feet": 0.3048}
# plausible effective density (kg / m^3 of convex collision volume) by material class. The convex volume includes
# enclosed air (a planter's inside, a lamp shade), so the lower bounds are well below the solid material.
_DENSITY_RANGE = {"fabric": (10, 500), "paper": (30, 1500), "wood": (50, 1500), "plastic": (30, 2000),
                  "ceramic": (50, 3000), "glass": (50, 3000), "stone": (100, 3500), "metal": (50, 8000),
                  "rubber": (50, 2000), "leather": (30, 1500)}
AUDIT = REPO / "assets" / "abo_audit.csv"


def audit():
    """Flag ABO objects whose listing weight is probably not the weight of the modelled object."""
    cands = {c["id"]: c for c in json.loads(CANDIDATES.read_text())}
    dims = {}
    for fn in sorted((ABO_DATA / "listings" / "metadata").glob("listings_*.json.gz")):
        with gzip.open(fn, "rt") as f:
            for line in f:
                d = json.loads(line)
                mid = d.get("3dmodel_id")
                if mid in cands and mid not in dims and d.get("item_dimensions"):
                    try:
                        v = [x["normalized_value"]["value"] * _DIM_UNITS[x["normalized_value"]["unit"].lower()]
                             for x in (d["item_dimensions"][k] for k in ("height", "length", "width"))]
                        dims[mid] = sorted(v, reverse=True)
                    except (KeyError, TypeError):
                        pass
    rows = []
    for mid, c in cands.items():
        p = OUT_DIR / mid / "entry.json"
        if not p.exists():
            continue
        e = json.loads(p.read_text())
        rows.append(dict(id=mid, title=c["name"], ptype=c["product_type"], material=c["material_class"],
                         mass=c["mass"], ext=sorted(e["extent"], reverse=True), vol=e["volume"], dens=c["mass"] / e["volume"],
                         ldims=dims.get(mid)))
    med = {}
    for r in rows:
        med.setdefault(r["ptype"], []).append(r["dens"])
    med = {k: float(np.median(v)) for k, v in med.items() if len(v) >= 4}
    for r in rows:
        why = []
        if r["ldims"]:
            ratio = np.array(r["ext"]) / np.maximum(np.array(r["ldims"]), 1e-4)
            r["size_ratio"] = float(np.exp(np.abs(np.log(ratio)).max()))
            if r["size_ratio"] > 1.5:
                why.append(f"size: mesh {[round(x * 100) for x in r['ext']]} cm vs listing "
                           f"{[round(x * 100) for x in r['ldims']]} cm")
        lo, hi = _DENSITY_RANGE[r["material"]]
        if not lo <= r["dens"] <= hi:
            why.append(f"density {r['dens']:.0f} kg/m3 outside {lo}-{hi} for {r['material']}")
        m = med.get(r["ptype"])
        if m and not m / 4 <= r["dens"] <= m * 4:
            why.append(f"density {r['dens']:.0f} vs {r['ptype']} median {m:.0f}")
        r["flags"] = "; ".join(why)
    with open(AUDIT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "title", "product_type", "material", "listing_kg", "mesh_cm", "listing_dims_cm",
                    "density", "flags", "decision", "corrected_kg", "note"])
        for r in sorted(rows, key=lambda r: (r["flags"] == "", r["ptype"])):
            w.writerow([r["id"], r["title"], r["ptype"], r["material"], round(r["mass"], 3),
                        "x".join(str(round(x * 100)) for x in r["ext"]),
                        "x".join(str(round(x * 100)) for x in r["ldims"]) if r["ldims"] else "",
                        round(r["dens"]), r["flags"], "", "", ""])
    n = sum(bool(r["flags"]) for r in rows)
    print(f"{len(rows)} converted ABO objects; {n} flagged; {sum(r['ldims'] is None for r in rows)} without listing "
          f"dimensions -> {AUDIT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "download", "convert", "audit", "index", "floor", "furniture"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", nargs="*")
    a = ap.parse_args()
    if a.cmd == "select":
        select()
    elif a.cmd == "furniture":
        select_furniture()
        convert_floor(a.workers if a.workers != 8 else 0, FURN_CANDIDATES)
    elif a.cmd == "floor":
        convert_floor(a.workers if a.workers != 8 else 0)
    elif a.cmd == "index":
        build_index()
    elif a.cmd == "audit":
        audit()
    elif a.cmd == "download":
        download(a.workers)
    else:
        convert(a.workers, a.limit, a.ids)

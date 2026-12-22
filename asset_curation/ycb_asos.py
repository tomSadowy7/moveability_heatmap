"""YCB and ASOS objects with their published, measured masses, converted like the ABO objects.

    python -m asset_curation.ycb_asos ycb      # data/ycb/google_16k/*.tgz -> assets/ycb/<id>/ + asset_curation/indexes/ycb_index.json
    python -m asset_curation.ycb_asos asos     # data/asos/zips/*.zip      -> assets/asos/<id>/ + asset_curation/indexes/asos_index.json
    python -m asset_curation.ycb_asos check    # cross-dataset consistency report (scale vs published size, density)

Sources (masses measured on a scale by the dataset authors; dimensions as published):
  YCB   Calli et al., "Benchmarking in Manipulation Research: The YCB Object and Model Set and Benchmarking
        Protocols", IEEE Robotics & Automation Magazine 22(3), 2015, Table 2. (The 2017 IJRR Table 1 has copy errors
        in its third column - e.g. golf ball 665 g - so it is not used.) Meshes: YCB google_16k, CC BY 4.0.
  ASOS  Chumbley et al., "Australian Supermarket Object Set (ASOS)", arXiv:2509.09720, Table 2.
        Meshes: Coles Object Set, Monash Bridges doi:10.26180/20179550.v2, CC BY 4.0.
Friction is not taken from the datasets: rooms draw it per placement (RoomConfig.friction_range).

YCB meshes are in metres with z up and are used as is. ASOS meshes are photogrammetry scans in arbitrary units and
orientation: the largest connected component is PCA-aligned, matched axis-by-axis to the published dimensions
(sorted), scaled by least squares, and placed with the published height axis vertical (the wider end down for
cylinders). The per-axis disagreement after scaling is kept as `scale_residual` and checked. The scans store colour
per vertex; they are decimated to 20k faces and the colours are baked into a 6-view planar-projection texture.
"""
from __future__ import annotations

import argparse
import json
import re
import tarfile
import zipfile
import zlib
from pathlib import Path

import numpy as np

from asset_curation.abo import REPO, meshes_to_asset

DATA = REPO / "data"
ASSETS = REPO / "assets"

# ---------------------------------------------------------------- YCB (RAM 2015, Table 2): id -> (mass g, dims mm)
YCB = {
    "002_master_chef_can": (414, (102, 139)), "003_cracker_box": (411, (60, 158, 210)),
    "004_sugar_box": (514, (38, 89, 175)), "005_tomato_soup_can": (349, (66, 101)),
    "006_mustard_bottle": (603, (58, 95, 190)), "007_tuna_fish_can": (171, (85, 33)),
    "008_pudding_box": (187, (35, 110, 89)), "009_gelatin_box": (97, (28, 85, 73)),
    "010_potted_meat_can": (370, (50, 97, 82)), "011_banana": (66, (36, 190)), "012_strawberry": (18, (43.8, 55)),
    "013_apple": (68, (75,)), "014_lemon": (29, (54, 68)), "015_peach": (33, (59,)), "016_pear": (49, (66.2, 100)),
    "017_orange": (47, (73,)), "018_plum": (25, (52,)), "019_pitcher_base": (178, (108, 235)),
    "021_bleach_cleanser": (1131, (250, 98, 65)), "022_windex_bottle": (1022, (80, 105, 270)),
    "024_bowl": (147, (159, 53)), "025_mug": (118, (80, 82)), "026_sponge": (6.2, (72, 114, 14)),
    "028_skillet_lid": (652, (270, 10, 22)), "029_plate": (279, (258, 24)), "030_fork": (34, (14, 20, 198)),
    "031_spoon": (30, (14, 20, 195)), "032_knife": (31, (14, 20, 215)), "033_spatula": (51.5, (35, 83, 350)),
    "035_power_drill": (895, (35, 46, 184)), "036_wood_block": (729, (85, 85, 200)),
    "037_scissors": (82, (87, 200, 14)), "038_padlock": (304, (24, 47, 65)), "040_large_marker": (15.8, (18, 121)),
    "042_adjustable_wrench": (252, (5, 55, 205)), "043_phillips_screwdriver": (97, (31, 215)),
    "044_flat_screwdriver": (98.4, (31, 215)), "048_hammer": (665, (24, 32, 135)),
    "050_medium_clamp": (59, (90, 115, 27)), "051_large_clamp": (125, (125, 165, 32)),
    "052_extra_large_clamp": (202, (165, 213, 37)), "053_mini_soccer_ball": (123, (140,)),
    "054_softball": (191, (96,)), "055_baseball": (148, (75,)), "056_tennis_ball": (58, (64.7,)),
    "057_racquetball": (41, (55.3,)), "058_golf_ball": (46, (42.7,)), "061_foam_brick": (28, (50, 75, 50)),
    "062_dice": (5.2, (16.2,)), "076_timer": (102, (85, 80, 40)), "077_rubiks_cube": (94, (57, 57, 57)),
    "070-a_colored_wood_blocks": (10.8, (26,)), "070-b_colored_wood_blocks": (10.8, (26,)),
}
# cups a-j: masses and (diameter x height) listed in size order in Table 2
for _k, (_m, _d) in enumerate(zip((13, 14, 17, 19, 21, 26, 28, 31, 35, 38),
                                  ((55, 60), (60, 62), (65, 64), (70, 66), (75, 68), (80, 70), (85, 72), (90, 74),
                                   (95, 76), (100, 78)))):
    YCB[f"065-{'abcdefghij'[_k]}_cups"] = (_m, _d)
# not used: 059 chain (not rigid), 063 marbles (no mass), 071 nine-hole peg test (dimensions inconsistent),
# 072 toy airplane / 073 Lego parts (only the whole set's mass is published)
# Excluded by design (decided 2026-12-01):
#  - plastic fruit 011-018: hollow replicas that look like real fruit but weigh 2-3x less, a misleading visual cue
#  - nesting cups: 10 near-identical shapes; keep 4 sizes spanning the range (a, d, g, j)
for _k in ("011_banana", "012_strawberry", "013_apple", "014_lemon", "015_peach", "016_pear", "017_orange", "018_plum"):
    del YCB[_k]
for _c in "bcefhi":
    del YCB[f"065-{_c}_cups"]

# ---------------------------------------------------------------- ASOS (arXiv:2509.09720, Table 2)
# name -> (mass g, dims mm, shape). Boxes: width x height(vertical) x depth; cylinders: height x diameter.
ASOS = {
    "Alcohol_Wipes": (45, (66, 107, 30), "box"), "Ibuprofen": (18, (125, 49, 19), "box"),
    "Medistrips": (13, (74, 96, 22), "box"), "Tampons": (95, (107, 54, 54), "box"),
    "Electrolyte_Tablets": (94, (151, 38, 38), "box"), "Gravy_Mix": (450, (80, 191, 43), "box"),
    "Jelly": (97, (94, 66, 29), "box"), "Soup_Box": (89, (110, 149, 30), "box"),
    "Aluminum_Foil": (162, (312, 51, 52), "box"), "Disposable_Gloves": (373, (220, 97, 49), "box"),
    "Resealable_Bags": (196, (237, 91, 46), "box"), "Soap_Box": (505, (184, 62, 54), "box"),
    "Toothpaste": (169, (206, 40, 52), "box"), "Cookies": (474, (149, 211, 68), "box"),
    "Crisp_Bread": (158, (162, 135, 66), "box"), "Milk": (1074, (92, 197, 58), "box"),
    "Rice_Bars": (170, (156, 156, 39), "box"), "Tea": (129, (159, 83, 61), "box"),
    "Water_Crackers": (161, (230, 60, 60), "box"),
    "Bubbles": (121, (102, 42), "cyl"), "Chest_Rub_Ointment": (123, (68, 60), "cyl"),
    "Disinfectant_Bleach_Cleaner": (1458, (293, 85), "cyl"), "Fish_Flakes": (70, (115, 60), "cyl"),
    "Glow_Sticks": (96, (220, 30), "cyl"), "Rubbish_Bags": (262, (131, 56), "cyl"),
    "Baked_Beans": (485, (109, 75), "cyl"), "Condensed_Milk": (445, (84, 75), "cyl"),
    "Diced_Tomatoes_Can": (471, (109, 75), "cyl"), "Stacked_Chips": (183, (233, 72), "cyl"),
    "Tuna_Can": (126, (39, 68), "cyl"),
    "Gel_Nail_Polish_Remover": (127, (40, 124, 40), "box"), "Nail_Polish_Remover": (134, (58, 146, 38), "box"),
    "Sunscreen_Roll_On": (105, (107, 45), "cyl"), "Sunscreen_Tube": (116, (178, 36), "cyl"),
    "Toothbrush_Case": (24, (30, 208, 20), "box"),
    "BBQ_Sauce": (632, (225, 68), "cyl"), "Burger_Sauce": (477, (78, 156, 58), "box"),
    "Hazelnut_Spread": (441, (82, 100, 65), "box"), "Noodle_Cup": (94, (106, 95), "cyl"),
    "Salt": (829, (205, 83), "cyl"),
    "Bathroom_Cleaner": (654, (112, 258, 53), "box"), "Dishwasher_Powder": (1128, (140, 220, 65), "box"),
    "Dishwashing_Liquid": (510, (91, 209, 43), "box"), "Intimate_Wash": (289, (67, 179, 40), "box"),
    "Toilet_Cleaner": (761, (91, 246, 55), "box"),
    "Crackers": (128, (265, 77, 48), "box"), "Digestive_Biscuits": (214, (280, 85, 38), "box"),
    "Milk_Biscuits": (221, (175, 64, 45), "box"), "Scotch_Finger_Biscuits": (257, (170, 75, 44), "box"),
    "Wafers": (140, (217, 79, 23), "box"),
}
# Dropped after the size check (tight bounding box vs published dimensions, reviewed 2026-12-01)
EXCLUDE = {
    "Digestive_Biscuits": "scan 115 mm wide vs 85 mm published (36% off)",
    "Gel_Nail_Polish_Remover": "scan 51 mm wide vs 40 mm published (29% off)",
    "Sunscreen_Tube": "scan 46 mm across vs 36 mm published (28% off)",
    "070-a_colored_wood_blocks": "the scan is a pile of blocks (~20 cm), the published mass (10.8 g) is one block",
}
SIZE_OK = (0.01, 0.45)        # smallest / largest extent (m) usable as tabletop clutter


def _split(key):
    return "test" if zlib.crc32(key.encode()) % 5 == 0 else "train"


def _sorted_dims(d, two="dia_h"):
    """Published dimensions (mm) -> three extents in metres, largest first.
    One value: sphere / cube. Two values: a cylinder, given as (diameter, height) in YCB (two="dia_h") and as
    (height, diameter) in ASOS (two="h_dia"); its extents are height, diameter, diameter."""
    d = tuple(float(x) for x in d)
    if len(d) == 1:
        d = (d[0], d[0], d[0])
    elif len(d) == 2:
        dia, h = d if two == "dia_h" else (d[1], d[0])
        d = (h, dia, dia)
    return np.sort(np.array(d))[::-1] / 1000.0


# ---------------------------------------------------------------- YCB
def _ycb_one(name):
    import trimesh
    mass_g, dims = YCB[name]
    od = ASSETS / "ycb" / name
    cache = od / "entry.json"
    if cache.exists():
        return json.loads(cache.read_text())
    tmp = DATA / "ycb" / "x"
    if not (tmp / name).exists():
        with tarfile.open(DATA / "ycb" / "google_16k" / f"{name}.tgz") as t:
            t.extractall(tmp, filter="data")
    m = trimesh.load(tmp / name / "google_16k" / "textured.obj", force="mesh", process=False)
    geo = meshes_to_asset([m], od, name)
    if "error" in geo:
        return dict(id=name, error=geo["error"])
    e = dict(name=f"ycb_{name}", source="ycb", id=name, title=name[4:].replace("_", " "), **geo,
             mass=mass_g / 1000.0, mass_source="measured (YCB, Calli et al. 2015)",
             density=mass_g / 1000.0 / geo["volume"], published_dims=_sorted_dims(dims).tolist(), split=_split(name))
    cache.write_text(json.dumps(e))
    return e


# ---------------------------------------------------------------- ASOS
def _bake_planar_texture(DV, DC, DN, V, F, res=512):
    """Bake per-point colours (DV, DC, DN: dense points, colours, normals) onto mesh (V, F) with a 6-chart axis-aligned projection atlas (3 x 2 tiles).
    Returns (V_unshared, F_unshared, UV, PIL image)."""
    from PIL import Image
    from scipy import ndimage
    lo, hi = V.min(0), V.max(0)
    span = np.maximum(hi - lo, 1e-9)
    tiles = [(a, s) for a in range(3) for s in (1, -1)]                    # chart k: axis a, sign s

    def chart_uv(P, k):
        a, _ = tiles[k]
        u_ax, v_ax = [i for i in range(3) if i != a]
        u = (P[:, u_ax] - lo[u_ax]) / span[u_ax]
        v = (P[:, v_ax] - lo[v_ax]) / span[v_ax]
        col, row = k % 3, k // 3
        pad = 0.02
        return np.stack([(col + pad + (1 - 2 * pad) * u) / 3, (row + pad + (1 - 2 * pad) * v) / 2], 1)

    def chart_of(N):
        a = np.abs(N).argmax(1)
        s = np.sign(N[np.arange(len(N)), a])
        return a * 2 + (s < 0)

    # texture: splat dense vertices, keep the outermost along each chart's direction
    W, H = 3 * res, 2 * res
    img = np.zeros((H, W, 3), np.uint8)
    depth = np.full((H, W), -np.inf)
    ck = chart_of(DN)
    for k in range(6):
        sel = ck == k
        if not sel.any():
            continue
        a, s = tiles[k]
        uv = chart_uv(DV[sel], k)
        x = np.clip((uv[:, 0] * W).astype(int), 0, W - 1)
        y = np.clip(((1 - uv[:, 1]) * H).astype(int), 0, H - 1)
        d = s * DV[sel, a]
        order = np.argsort(d)                                              # later writes = more outward
        img[y[order], x[order]] = DC[sel][order]
        np.maximum.at(depth, (y, x), d)
    empty = ~np.isfinite(depth)
    if empty.any() and (~empty).any():                                     # fill gaps with the nearest colour
        idx = ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True)
        img = img[idx[0], idx[1]]
    # mesh: unshare vertices so each face lives in its own chart
    FN = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fk = chart_of(FN / np.maximum(np.linalg.norm(FN, axis=1, keepdims=True), 1e-12))
    Vu = V[F].reshape(-1, 3)
    UV = np.zeros((len(Vu), 2))
    for k in range(6):                                                     # per-chart UVs
        sel = np.repeat(fk == k, 3)
        if sel.any():
            UV[sel] = chart_uv(Vu[sel], k)
    Fu = np.arange(len(Vu)).reshape(-1, 3)
    return Vu, Fu, UV, Image.fromarray(img)


def _asos_one(name):
    import trimesh
    from trimesh.visual import TextureVisuals
    mass_g, dims, shape = ASOS[name]
    od = ASSETS / "asos" / name
    cache = od / "entry.json"
    if cache.exists():
        return json.loads(cache.read_text())
    ply = DATA / "asos" / "ply" / f"{name}.ply"
    if not ply.exists():
        for z in sorted((DATA / "asos" / "zips").glob("*.zip")):
            with zipfile.ZipFile(z) as zf:
                hit = [n for n in zf.namelist() if n.endswith(f"/{name}.ply") or n == f"{name}.ply"]
                if hit:
                    ply.parent.mkdir(parents=True, exist_ok=True)
                    ply.write_bytes(zf.read(hit[0]))
                    break
    # memory-light: decimate first, keep only the dense scan's points / colours / normals for texture baking
    dense = trimesh.load(ply, process=False)
    DV = np.asarray(dense.vertices, np.float32)
    DC = np.asarray(dense.visual.vertex_colors[:, :3], np.uint8)
    DN = np.asarray(dense.vertex_normals, np.float32)
    small = dense.simplify_quadric_decimation(face_count=20000)
    del dense
    # keep the largest connected piece (scans carry small noise fragments)
    labels = trimesh.graph.connected_component_labels(small.face_adjacency, node_count=len(small.faces))
    main = np.bincount(labels).argmax()
    if (labels != main).any():
        small = small.submesh([np.nonzero(labels == main)[0]], append=True)
    V = np.asarray(small.vertices)
    # PCA frame of the main piece, axes sorted by extent
    c = V.mean(0)
    _, _, Vt = np.linalg.svd(V - c, full_matrices=False)
    ext = np.ptp((V - c) @ Vt.T, axis=0)
    order = np.argsort(-ext)
    B, ext = Vt[order].copy(), ext[order]
    pub = _sorted_dims(dims, "h_dia")
    # scale by the longest side: photogrammetry inflates thin parts, so a fit over all axes would shrink
    # the long axis to compensate; the disagreement of the other axes is kept as scale_residual
    s = float(pub[0] / ext[0])
    resid = float(np.max(np.abs(s * ext / pub - 1)))
    # vertical axis: the published height (boxes: 2nd entry W x H x D; cylinders: the height)
    h = dims[1] / 1000.0 if shape == "box" else dims[0] / 1000.0
    vert = int(np.argmin(np.abs(pub - h)))
    B = B[[i for i in range(3) if i != vert] + [vert]]
    if np.linalg.det(B) < 0:
        B[0] *= -1                                       # keep a proper rotation (no mirror)
    if shape == "cyl":                                   # wider end down
        z = (V - c) @ B[2]
        r = np.linalg.norm((V - c) @ B[:2].T, axis=1)
        if r[z > np.quantile(z, 0.9)].mean() > r[z < np.quantile(z, 0.1)].mean():
            B[1] *= -1; B[2] *= -1                       # rotate 180 deg about x
    Vs = (V - c) @ B.T * s
    # dense points: same transform; drop points outside the main piece (noise fragments)
    DVs = (DV - c) @ B.T.astype(np.float32) * s
    DNs = DN @ B.T.astype(np.float32)
    lo, hi = Vs.min(0) - 0.02 * np.ptp(Vs, 0), Vs.max(0) + 0.02 * np.ptp(Vs, 0)
    inside = np.all((DVs >= lo) & (DVs <= hi), axis=1)
    Vu, Fu, UV, img = _bake_planar_texture(DVs[inside], DC[inside], DNs[inside], Vs, np.asarray(small.faces))
    m = trimesh.Trimesh(Vu, Fu, process=False, visual=TextureVisuals(uv=UV, image=img))
    geo = meshes_to_asset([m], od, name)
    if "error" in geo:
        return dict(id=name, error=geo["error"])
    e = dict(name=f"asos_{name}", source="asos", id=name, title=name.replace("_", " "), **geo,
             mass=mass_g / 1000.0, mass_source="measured (ASOS, Chumbley et al. 2025)",
             density=mass_g / 1000.0 / geo["volume"], published_dims=pub.tolist(), scale_residual=resid,
             split=_split(name))
    cache.write_text(json.dumps(e))
    return e


def _safe(fn, name):
    import traceback
    try:
        return fn(name)
    except Exception:  # noqa: BLE001
        return dict(id=name, error=traceback.format_exc(limit=3))


def _ycb_safe(n):
    return _safe(_ycb_one, n)


def _asos_safe(n):
    return _safe(_asos_one, n)


def convert(which, workers):
    import multiprocessing as mp
    names = [n for n in YCB if (DATA / "ycb" / "google_16k" / f"{n}.tgz").exists()] if which == "ycb" else list(ASOS)
    fn = _ycb_safe if which == "ycb" else _asos_safe
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        res = list(pool.imap_unordered(fn, names))
    ok = [r for r in res if "error" not in r]
    bad = [r for r in res if "error" in r]
    keep = [r for r in ok if SIZE_OK[0] <= min(r["extent"]) and max(r["extent"]) <= SIZE_OK[1]
            and r["id"] not in EXCLUDE]
    (Path(__file__).parent / "indexes" / f"{which}_index.json").write_text(json.dumps(sorted(keep, key=lambda r: r["name"]), indent=0))
    print(f"{which}: converted {len(ok)}/{len(names)}, kept {len(keep)} (size filter), errors {len(bad)}")
    for r in bad:
        print("  error", r["id"], r["error"].strip().splitlines()[-1][:160])


# ---------------------------------------------------------------- consistency report
def check():
    rows = []
    for src in ("abo", "ycb", "asos"):
        p = Path(__file__).parent / "indexes" / f"{src}_index.json"
        if p.exists():
            rows += json.loads(p.read_text())
    print(f"{len(rows)} objects")
    for src in ("abo", "ycb", "asos"):
        R = [r for r in rows if r["source"] == src]
        if not R:
            continue
        m = np.array([r["mass"] for r in R]); d = np.array([r["density"] for r in R])
        mx = np.array([max(r["extent"]) for r in R])
        print(f"\n{src}: n={len(R)}  mass kg p10/50/90 {np.round(np.percentile(m, [10, 50, 90]), 3)}  "
              f"largest side m p10/50/90 {np.round(np.percentile(mx, [10, 50, 90]), 3)}  "
              f"density kg/m3 p10/50/90 {np.round(np.percentile(d, [10, 50, 90]))}")
        if "published_dims" in R[0]:                     # scale check against published dimensions
            err = []
            for r in R:
                got = np.sort(np.array(r["extent"]))[::-1]
                pub = np.array(r["published_dims"])
                err.append((float(np.max(np.abs(got / pub - 1))), r["id"]))
            err.sort(reverse=True)
            e = np.array([x for x, _ in err])
            print(f"  size vs published: median max-axis error {np.median(e) * 100:.0f}%, "
                  f"{(e > 0.25).sum()} objects off by > 25%: {[n for x, n in err if x > 0.25][:12]}")
        lo, hi = np.percentile(d, [2, 98])
        out = [(r["density"], r["id"], r.get("title", "")[:40]) for r in R if r["density"] < lo or r["density"] > hi]
        print(f"  density outliers (outside this source's 2-98%): {[(round(a), b) for a, b, _ in out][:10]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("ycb", "asos", "check"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "check":
        check()
    else:
        convert(a.cmd, a.workers)

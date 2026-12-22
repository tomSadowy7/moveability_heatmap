"""HILO objects (Song, Banerjee & Kholgade Banerjee, ICARA 2025; data: doi:10.5281/zenodo.15263380, CC BY 4.0).

253 everyday objects, each weighed on a digital scale before scanning (metadata "Mass (g)"). The objects were painted
white before scanning, so the meshes carry geometry only. Each object here gets ONE flat colour chosen by hand from its
description and the usual look of that product (e.g. "muffin pan" -> steel, "rolling pin" -> wood, "gatorade" ->
orange). These colours are illustrative, not observed: report HILO results separately from the photo-textured sets.
Glass and clear plastic are rendered semi-transparent (alpha < 1).

    python -m asset_curation.hilo gallery      # logs/hilo_objects.png
    python -m asset_curation.hilo convert      # assets/hilo/<id>/ + asset_curation/indexes/hilo_index.json (simulator-ready)
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
HILO = REPO / "data" / "hilo" / "HILO_Dataset" / "HILO_Objects"
META = HILO / "objects_metadata.csv"

# material -> rgba
STEEL, DSTEEL, ALU = (0.66, 0.67, 0.69, 1), (0.36, 0.37, 0.39, 1), (0.80, 0.81, 0.82, 1)
BLACK, WHITE, GREY = (0.12, 0.12, 0.13, 1), (0.93, 0.93, 0.91, 1), (0.60, 0.60, 0.62, 1)
CERAMIC = (0.92, 0.90, 0.85, 1)
GLASS, CLEAR = (0.80, 0.88, 0.92, 0.5), (0.85, 0.90, 0.93, 0.6)
WOOD, DWOOD = (0.72, 0.53, 0.33, 1), (0.45, 0.30, 0.18, 1)
RED, ORANGE, YELLOW = (0.80, 0.12, 0.10, 1), (0.95, 0.50, 0.10, 1), (0.95, 0.80, 0.15, 1)
GREEN, BLUE, DBLUE = (0.28, 0.55, 0.28, 1), (0.25, 0.45, 0.80, 1), (0.15, 0.25, 0.55, 1)
BROWN, PINK, PURPLE = (0.50, 0.30, 0.15, 1), (0.95, 0.60, 0.70, 1), (0.45, 0.30, 0.60, 1)
BRASS, BEIGE, SKIN = (0.75, 0.60, 0.25, 1), (0.85, 0.72, 0.55, 1), (0.93, 0.78, 0.65, 1)

COLORS = {  # id -> (material label, rgba), from the description
    "T001": ("plastic", SKIN), "T002": ("leather", BROWN), "T003": ("plastic", RED), "T004": ("rubber", BLACK),
    "T005": ("plastic", YELLOW), "T006": ("plastic", BLUE), "T007": ("plastic", GREEN), "T008": ("plastic", BLUE),
    "T009": ("plastic", RED), "T010": ("plastic", YELLOW), "T011": ("plastic", ORANGE), "T012": ("plastic", BROWN),
    "T013": ("plastic", BLACK), "T014": ("plastic", RED), "T100": ("plastic", RED), "T101": ("rubber", WHITE),
    "T102": ("felt", (0.80, 0.90, 0.20, 1)), "T112": ("plastic", BLACK), "T113": ("plastic", BLACK),
    "T123": ("plastic", BLACK), "T227": ("plastic", WHITE), "T606": ("composite", BLUE), "T701": ("plastic", BLACK),
    "T702": ("plastic", BLACK), "T703": ("plastic", GREY), "T704": ("plastic", PURPLE), "T705": ("plastic", BLACK),
    "T706": ("plastic", (0.75, 0.75, 0.78, 1)), "T708": ("plastic", WHITE), "T211": ("plastic", (0.90, 0.20, 0.35, 1)),
    "T200": ("paper", RED), "T605": ("rubber/wood", RED), "T707": ("plastic", GREY),
    "F001": ("paper", BLUE), "F003": ("plastic", RED), "F004": ("plastic", DBLUE), "F005": ("plastic", RED),
    "F006": ("plastic", (0.55, 0.30, 0.15, 1)), "F007": ("plastic", (0.30, 0.60, 0.85, 1)),
    "F008": ("paper", (0.45, 0.30, 0.20, 1)), "F009": ("plastic", (0.95, 0.85, 0.50, 1)), "F010": ("plastic", ORANGE),
    "F011": ("plastic", (0.85, 0.20, 0.30, 1)), "F012": ("plastic", (0.85, 0.35, 0.10, 1)),
    "F013": ("glass", (0.35, 0.50, 0.20, 1)), "F014": ("glass", (0.25, 0.25, 0.25, 1)),
    "F015": ("glass", (0.40, 0.25, 0.15, 1)), "F016": ("metal", DBLUE), "F017": ("paper", PURPLE),
    "F305": ("plastic", (0.93, 0.90, 0.85, 1)), "F309": ("paper", RED), "F310": ("metal", RED), "F312": ("metal", RED),
    "F313": ("metal", (0.30, 0.35, 0.60, 1)), "F314": ("metal", GREEN), "F315": ("paper", YELLOW),
    "F318": ("plastic", BLUE), "F319": ("plastic", ORANGE), "F325": ("plastic", CLEAR), "F329": ("paper", RED),
    "F330": ("metal", ORANGE), "F402": ("glass", (0.95, 0.70, 0.20, 1)), "F411": ("paper", RED), "F415": ("metal", STEEL),
    "F212": ("paper", (0.40, 0.20, 0.10, 1)), "F201": ("paper", RED),
    "C001": ("metal", STEEL), "C002": ("plastic", YELLOW), "C003": ("plastic", BLUE), "C004": ("metal", STEEL),
    "C202": ("ceramic", CERAMIC), "C205": ("metal", STEEL), "C213": ("ceramic", CERAMIC), "C216": ("plastic", RED),
    "C225": ("paper", BLUE), "C403": ("metal", STEEL), "C427": ("metal", YELLOW), "C429": ("metal", STEEL),
    "C501": ("glass", GLASS), "C507": ("ceramic", CERAMIC), "C508": ("metal", STEEL), "C512": ("metal", DSTEEL),
    "C513": ("metal", DSTEEL), "C515": ("metal", STEEL), "C516": ("plastic", BLACK), "C527": ("glass", GLASS),
    "C528": ("metal", STEEL), "C534": ("metal", DSTEEL), "C601": ("metal", STEEL), "C700": ("metal", STEEL),
    "C712": ("metal", BLACK), "C713": ("metal", DSTEEL), "C714": ("wood", WOOD), "C418": ("metal", STEEL),
    "C421": ("metal", STEEL), "C203": ("metal", ALU), "C204": ("wood", WOOD), "C404": ("wood", WOOD),
    "C417": ("metal", STEEL), "C428": ("metal", STEEL), "C431": ("metal", STEEL), "C433": ("metal", STEEL),
    "C434": ("silicone", (0.85, 0.20, 0.20, 1)), "C602": ("wood", WOOD),
    "L001": ("metal", STEEL), "L002": ("metal", STEEL), "L003": ("metal", RED), "L004": ("metal", STEEL),
    "L005": ("metal", GREEN), "L006": ("plastic", ORANGE), "L007": ("metal", STEEL), "L008": ("plastic", YELLOW),
    "L009": ("plastic", BLUE), "L010": ("metal", RED), "L011": ("metal", RED), "L012": ("foam", (0.90, 0.70, 0.30, 1)),
    "L013": ("metal", STEEL), "L106": ("PVC", WHITE), "L107": ("PVC", WHITE), "L108": ("PVC", WHITE),
    "L109": ("PVC", WHITE), "L110": ("PVC", WHITE), "L111": ("PVC", WHITE), "L136": ("plastic", BLACK),
    "L231": ("metal", STEEL), "L400": ("plastic", YELLOW), "L419": ("metal", GREEN), "L420": ("plastic", WHITE),
    "L423": ("wood/metal", (0.55, 0.40, 0.25, 1)), "L430": ("metal", GREEN), "L509": ("plastic", BLUE),
    "L603": ("metal", STEEL), "L608": ("metal", STEEL), "L410": ("plastic", ORANGE), "L226": ("plastic", RED),
    "L604": ("plastic", YELLOW), "L224": ("plastic", YELLOW), "L401": ("metal", RED), "L412": ("wood", WOOD),
    "L432": ("metal", STEEL), "L526": ("plastic", BLACK), "L607": ("metal", STEEL), "L711": ("metal", BLUE),
    "L709": ("metal", ORANGE),
    "M001": ("plastic", CLEAR), "M002": ("plastic", CLEAR), "M003": ("plastic", CLEAR), "M004": ("plastic", CLEAR),
    "M005": ("plastic", CLEAR), "M006": ("plastic", CLEAR), "M007": ("plastic", CLEAR), "M008": ("glass", GLASS),
    "M009": ("glass", GLASS), "M010": ("glass", GLASS), "M011": ("plastic", PINK),
    "M012": ("plastic", (0.30, 0.60, 0.90, 1)), "M331": ("plastic", BLACK), "M332": ("metal", BLUE),
    "M333": ("metal", STEEL), "M502": ("ceramic", CERAMIC), "M504": ("metal", STEEL),
    "M505": ("ceramic", (0.85, 0.82, 0.75, 1)), "M506": ("metal", STEEL), "M300": ("glass", GLASS),
    "M519": ("glass", GLASS), "M306": ("metal", STEEL), "M500": ("plastic", CLEAR),
    "O001": ("metal", BLACK), "O002": ("paper", YELLOW), "O004": ("metal", BLUE), "O005": ("felt", DBLUE),
    "O006": ("plastic", BLACK), "O007": ("plastic", (0.25, 0.25, 0.27, 1)), "O008": ("metal", BLACK),
    "O009": ("plastic", BLUE), "O010": ("rubber", PINK), "O011": ("plastic", YELLOW), "O012": ("plastic", BLACK),
    "O013": ("plastic", WHITE), "O015": ("metal", BLACK), "O016": ("metal", BLACK), "O017": ("plastic", BLACK),
    "O018": ("plastic", (0.75, 0.85, 0.95, 0.7)), "O019": ("paper", RED), "O020": ("plastic", CLEAR),
    "O021": ("plastic", BLACK), "O022": ("plastic", BLUE), "O316": ("plastic", WHITE), "O424": ("metal", BLACK),
    "O425": ("metal", BLACK), "O324": ("metal", BLUE), "O103": ("plastic", (0.80, 0.70, 0.50, 1)),
    "O208": ("plastic", DBLUE), "O408": ("plastic", BLACK), "O514": ("metal", BRASS), "O304": ("plastic", RED),
    "O134": ("plastic", BLACK), "O222": ("plastic", BLACK), "O223": ("fabric", (0.40, 0.40, 0.42, 1)),
    "O409": ("plastic", GREEN), "O206": ("paper", (0.20, 0.20, 0.20, 1)), "O207": ("paper", BLUE),
    "H114": ("paper", WHITE), "H135": ("wood", WOOD), "H217": ("paper", (0.85, 0.90, 0.95, 1)), "H220": ("plastic", BLACK),
    "H302": ("foam", (0.20, 0.20, 0.22, 1)), "H303": ("plastic", CLEAR), "H311": ("fabric", BEIGE),
    "H317": ("plastic", PURPLE), "H320": ("ceramic", CERAMIC), "H321": ("plastic", BROWN),
    "H322": ("plastic", (0.95, 0.75, 0.80, 1)), "H323": ("plastic", WHITE), "H326": ("plastic", CLEAR),
    "H328": ("metal", BLUE), "H334": ("plastic", CLEAR), "H335": ("glass", GLASS), "H336": ("glass", GLASS),
    "H405": ("plastic", CLEAR), "H406": ("plastic", CLEAR), "H407": ("plastic", CLEAR), "H413": ("plastic", BLACK),
    "H414": ("plastic", (0.30, 0.65, 0.40, 1)), "H416": ("paper", (0.60, 0.75, 0.90, 1)),
    "H422": ("plastic", (0.30, 0.30, 0.32, 1)), "H426": ("plastic", BLACK), "H435": ("plastic", BLACK),
    "H503": ("plastic", WHITE), "H517": ("plastic", WHITE), "H518": ("plastic", ORANGE), "H525": ("metal", BLACK),
    "H533": ("plastic", WHITE), "H600": ("plastic", BLACK), "H307": ("wood", WOOD), "H308": ("wood", BLACK),
    "H609": ("wood", WOOD), "H610": ("plastic", GREY), "H611": ("wood", WOOD), "H301": ("glass", GLASS),
    "H133": ("plastic", BLACK),
}
_TRAVEL_MUG = [STEEL, BLACK, RED, BLUE, (0.20, 0.55, 0.55, 1), WHITE, DSTEEL]   # travel mugs 2-12: one of these


def color_of(oid: str, desc: str):
    if oid in COLORS:
        return COLORS[oid]
    if "travel mug" in desc.lower():
        k = int(hashlib.md5(oid.encode()).hexdigest(), 16) % len(_TRAVEL_MUG)
        return "metal", _TRAVEL_MUG[k]
    raise KeyError(f"no colour for {oid} ({desc})")


def objects():
    rows = list(csv.DictReader(open(META)))
    out = []
    for r in rows:
        oid, desc = r["ID#"], r["Description"].strip()
        mat, rgba = color_of(oid, desc)
        out.append(dict(id=oid, desc=desc, cls=r["Hi-Lo Class"], mass=float(r["Mass (g)"]) / 1000.0, material=mat,
                        rgba=list(rgba), mesh=str(HILO / "simplified" / f"{oid}_simplified.obj")))
    return out


def _render(o, tile=360):
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import trimesh
    from asset_curation.abo import _write_obj
    m = trimesh.load(o["mesh"], force="mesh", process=False)
    V = np.asarray(m.vertices) / 1000.0                          # HILO meshes are in mm
    V -= [(V[:, 0].min() + V[:, 0].max()) / 2, (V[:, 1].min() + V[:, 1].max()) / 2, V[:, 2].min()]
    ext = np.ptp(V, 0)
    tmp = f"/tmp/hilo_{os.getpid()}_{o['id']}.obj"
    _write_obj(tmp, V, np.asarray(m.faces), None)
    r = float(np.linalg.norm(ext)) / 2
    d = r / np.tan(np.deg2rad(15)) * 1.05
    az, el = np.deg2rad(35), np.deg2rad(25)
    tgt = np.array([0, 0, ext[2] / 2])
    pos = tgt + d * np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    f = (tgt - pos) / np.linalg.norm(tgt - pos)
    x = np.cross(f, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(x, f)
    bar_y = -max(ext[1] / 2, 0.02) - 0.01
    xml = f"""<mujoco><visual><global offwidth="{tile}" offheight="{tile}"/>
      <headlight ambient="0.4 0.4 0.4" diffuse="0.55 0.55 0.55" specular="0.15 0.15 0.15"/></visual>
      <asset><mesh name="m" file="{tmp}"/><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="8" height="8"/></asset>
      <worldbody><light pos="1 -1 2" dir="-0.4 0.4 -1" diffuse="0.4 0.4 0.4"/>
        <geom type="mesh" mesh="m" rgba="{' '.join(f'{c:.3f}' for c in o['rgba'])}"/>
        <geom type="box" size="0.05 0.002 0.001" pos="0 {bar_y:.4f} 0.001" rgba="0.85 0.1 0.1 1"/>
        <camera name="c" pos="{' '.join(f'{v:.4f}' for v in pos)}" xyaxes="{' '.join(f'{v:.4f}' for v in (*x, *y))}" fovy="30"/>
      </worldbody></mujoco>"""
    mm = mujoco.MjModel.from_xml_string(xml)
    dd = mujoco.MjData(mm)
    mujoco.mj_forward(mm, dd)
    with mujoco.Renderer(mm, tile, tile) as rr:
        rr.update_scene(dd, camera="c")
        img = rr.render().copy()
    os.remove(tmp)
    return img, ext


def gallery(out="logs/hilo_objects.png", cols=16, workers=12):
    import multiprocessing as mp
    from PIL import Image, ImageDraw, ImageFont
    objs = sorted(objects(), key=lambda o: (o["cls"], o["desc"].lower()))
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_render, objs, chunksize=4)
    tile, lab, head = 360, 64, 90
    font = lambda s: ImageFont.load_default(size=s)
    classes = sorted({o["cls"] for o in objs})
    rows = sum(int(np.ceil(sum(o["cls"] == c for o in objs) / cols)) for c in classes)
    W, H = cols * tile, 120 + len(classes) * head + rows * (tile + lab) + 40
    canvas = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(canvas)
    dr.text((20, 20), f"HILO - weighed by the dataset authors, flat colours assigned from descriptions ({len(objs)} objects)",
            fill="black", font=font(48))
    yy = 120
    for c in classes:
        g = [(o, r) for o, r in zip(objs, res) if o["cls"] == c]
        dr.text((20, yy + 25), f"{c} ({len(g)})", fill="black", font=font(40))
        yy += head
        for i, (o, (im, e)) in enumerate(g):
            cx, cy = (i % cols) * tile, yy + (i // cols) * (tile + lab)
            canvas.paste(Image.fromarray(im), (cx, cy))
            dr.rectangle([cx, cy + tile, cx + tile - 1, cy + tile + lab - 1], outline=(220, 220, 220))
            dr.text((cx + 6, cy + tile + 6), f"{o['id']}  {o['desc'][:36]}", fill="black", font=font(15))
            dr.text((cx + 6, cy + tile + 30), f"{o['mass'] * 1000:.0f} g  {e[0]*100:.0f}x{e[1]*100:.0f}x{e[2]*100:.0f} cm  "
                    f"{o['material']}", fill=(40, 40, 160), font=font(15))
        yy += int(np.ceil(len(g) / cols)) * (tile + lab)
    dr.text((20, H - 30), "red bar = 10 cm", fill=(200, 20, 20), font=font(15))
    canvas.save(out, optimize=True)
    print(f"wrote {out}: {len(objs)} objects, {W}x{H} px")


# ---------------------------------------------------------------- simulator assets
OUT_DIR = REPO / "assets" / "hilo"
INDEX = Path(__file__).parent / "indexes" / "hilo_index.json"
SIZE_OK = (0.01, 0.45)          # smallest / largest extent (m), same tabletop limits as the other object sets
# "(2pk)" / "(pack)" in HILO descriptions is how the item was bought: the listed mass is of the one scanned item
# (e.g. "(pack) Coca Cola Can" 387 g = one can, "ceramic mug (2pk)" 358 g = one mug), so nothing is filtered.
# Kept as a pattern for reference only.
import re as _re
MULTI = _re.compile(r"\(\s*\d+\s*(pk|pack)\s*\)|\(pack\)|\bpack\b|\(\d+\)|\b\d+\s*pk\b", _re.I)


def convert_one(o):
    """Simplified HILO mesh (mm) -> MuJoCo asset in assets/hilo/<id>/ (metres, centred, base at z=0, CoACD collision
    pieces, flat colour). Cached in entry.json."""
    import json
    import zlib
    import trimesh
    from asset_curation.abo import meshes_to_asset
    od = OUT_DIR / o["id"]
    cache = od / "entry.json"
    if cache.exists():
        return json.loads(cache.read_text())
    m = trimesh.load(o["mesh"], force="mesh", process=False)
    m = trimesh.Trimesh(np.asarray(m.vertices) / 1000.0, np.asarray(m.faces), process=False)
    geo = meshes_to_asset([m], od, o["id"])
    if "error" in geo:
        return dict(id=o["id"], error=geo["error"])
    for v in geo["visuals"]:                      # no texture: the flat colour assigned from the description
        v["rgba"] = o["rgba"]
    e = dict(name=f"hilo_{o['id']}", source="hilo", id=o["id"], title=o["desc"], hilo_class=o["cls"], **geo,
             mass=o["mass"], mass_source="measured (HILO, Song et al. 2025)", density=o["mass"] / geo["volume"],
             material=o["material"], color_source="assigned from description",
             split="test" if zlib.crc32(o["id"].encode()) % 5 == 0 else "train")
    cache.write_text(json.dumps(e))
    return e


def _convert_worker(o):
    import time
    import traceback
    t0 = time.time()
    try:
        r = convert_one(o)
    except Exception:  # noqa: BLE001 - report and continue
        r = dict(id=o["id"], error=traceback.format_exc(limit=2))
    return o, r, time.time() - t0


def convert(workers=0):
    import json
    import multiprocessing as mp
    import os
    import time
    objs = objects()
    todo = [o for o in objs if not (OUT_DIR / o["id"] / "entry.json").exists()]
    n = workers or min(len(todo), os.cpu_count() or 8) or 1
    print(f"{len(objs)} HILO objects, {len(objs) - len(todo)} already converted, converting {len(todo)} "
          f"with {n} processes", flush=True)
    t0, done, errors = time.time(), 0, []
    if todo:
        with mp.get_context("spawn").Pool(n, maxtasksperchild=8) as pool:
            for o, r, dt in pool.imap_unordered(_convert_worker, todo):
                done += 1
                if "error" in r:
                    errors.append((o, r))
                el = time.time() - t0
                eta = el / done * (len(todo) - done)
                print(f"[{done:3d}/{len(todo)}] {el:5.0f}s elapsed, ~{eta:4.0f}s left  {o['id']} {o['desc'][:40]:40s} "
                      f"{dt:4.1f}s {'ERROR' if 'error' in r else 'ok'}", flush=True)
    keep, too_big, multi = [], [], []
    for o in objs:
        p = OUT_DIR / o["id"] / "entry.json"
        if not p.exists():
            continue
        e = json.loads(p.read_text())
        (keep if SIZE_OK[0] <= min(e["extent"]) and max(e["extent"]) <= SIZE_OK[1] else too_big).append(e)
    INDEX.write_text(json.dumps(sorted(keep, key=lambda e: e["name"]), indent=0))
    print(f"\nindex: {len(keep)} objects -> {INDEX}  (dropped {len(multi)} multi-item entries: "
          + ", ".join(e["title"] for e in multi) + ")")
    if too_big:
        print(f"left out by the size limit ({SIZE_OK[0] * 100:.0f}-{SIZE_OK[1] * 100:.0f} cm): "
              + ", ".join(f"{e['id']} {e['title']} ({max(e['extent']) * 100:.0f} cm)" for e in too_big))
    for o, r in errors:
        print("ERROR", o["id"], o["desc"], r["error"].strip().splitlines()[-1][:120])
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "gallery":
        gallery()
    elif cmd == "convert":
        convert(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    else:
        print(__doc__)

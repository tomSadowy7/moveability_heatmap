"""room_v3: rooms where every movable thing is a real dataset object with a sourced mass.

Per room (decided 2026-12-01):
  - 1 main table (dining table / desk / coffee table / console table, ABO furniture), free-standing or against a wall
  - 1-3 other furniture pieces against the walls (bookcase / cabinet / side table / TV stand)
  - 0-2 small floor furniture pieces near the main table (chairs, poufs, ottomans)
  - 10-25 household objects: ~60% on the main table, ~25% on other furniture surfaces, ~15% on the floor.
    Drawn from HILO with probability 0.4, otherwise from ABO tabletop + YCB + ASOS (uniform within each pool).
    Size augmentation: uniform scale s ~ logU(0.8, 1.25), mass scales with s^3 (density kept).
  - every body is free (no anchoring); friction ~ U(0.35, 0.45) per object; only floor and walls are static
  - 16 views (VIEW_MIX): 4 close-up, 4 medium, 3 room-wide, 3 narrow-FOV zoom on one object, 2 low viewpoint
room_v4 (Room3Config.v4(), decided 2026-12-10): the same layout, plus
  - object library v4 = v3 + 61 Google Scanned Objects (web-sourced, reviewed masses; asset_curation/gso.py)
  - household sampling by per-object weight instead of a fixed HILO share: textured objects (ABO / YCB / ASOS / GSO)
    weight 2, flat-painted HILO weight 1 (with the v4 counts: HILO 38 %, GSO 18 %, ABO 15 %, YCB 14 %, ASOS 14 %)
  - sliding friction 0.4 for every object (floor / furniture-box geoms are 0.3; MuJoCo takes the pair's max)
  - contacts as room_v3 (pyramidal cone, impratio 1): the elliptic cone + impratio 10 was tried and made creep worse
    (2026-12-10); creep is handled in labelling instead (LabelConfig.baseline_relative / creep_noslip)
Furniture surfaces come from force_data.surfaces (vertical ray casts through the collision pieces).
Assets face local -y (glTF +z -> -y), so a wall-backed piece's back is local +y.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from asset_curation.library import asset_files, load_library
from force_data.tabletop import FURNITURE_FRICTION, _f

def _rot(facing):
    """Rotation by facing*90 deg: local front (-y) points to world -y, +x, +y, -x for facing 0..3."""
    return [np.eye(2), np.array([[0, -1], [1, 0]]), -np.eye(2), np.array([[0, 1], [-1, 0]])][facing]


def _box(name, size, pos, rgba, extra=""):
    return (f'<geom name="{name}" type="box" size="{_f(size)}" pos="{_f(pos)}" rgba="{_f(rgba)}" '
            f'friction="{FURNITURE_FRICTION} 0.005 0.0001"{extra}/>')


MAIN_KINDS = ("dining_table", "desk", "coffee_table", "console_table")
OTHER_KINDS = ("bookcase", "cabinet", "side_table", "tv_stand")
# camera view types per room (decided 2026-12-01): close-up of the table, robot at the table, room-wide from a wall,
# narrow-FOV zoom on one object, low viewpoint (small robot)
VIEW_MIX = (("close", 4), ("medium", 4), ("far", 3), ("zoom", 3), ("low", 2))
# ABO "tabletop-sized" items that are really small furniture: floor only (stools, storage ottoman, plant stand)
FLOOR_ONLY_TYPES = {"CHAIR", "OTTOMAN"}
FLOOR_ONLY_IDS = {"B0842H6Q9W"}            # planter on a 36 cm stand
WALL_PREF = {"dining_table": 0.25, "desk": 0.7, "coffee_table": 0.1, "console_table": 0.85}


@dataclass
class Room3Config:
    width: int = 256
    height: int = 256
    version: str = "room_v3"
    n_views: int = 16                       # = sum of VIEW_MIX
    room_w: tuple = (3.2, 5.5)
    room_d: tuple = (3.0, 5.0)
    wall_h: float = 2.6
    n_other_furn: tuple = (1, 3)
    n_small_furn: tuple = (0, 2)
    n_objects: tuple = (10, 25)
    frac_main: float = 0.60
    frac_other: float = 0.25                 # the rest go on the floor
    hilo_share: float = 0.40
    scale_range: tuple = (0.8, 1.25)
    friction_range: tuple = (0.35, 0.45)
    n_lights: tuple = (1, 3)
    asset_split: str = "auto"                # "auto": all assets for val/test seeds (1600-1999), train otherwise
    library: str = "v3"
    textured_weight: float = 0.0             # > 0: household objects drawn by weight (textured w, HILO 1), not hilo_share
    cone: str = "pyramidal"                  # MuJoCo friction cone; "elliptic" + impratio > 1 reduces contact creep
    impratio: float = 1.0
    noslip_iterations: int = 0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def v4(cls, **kw):
        """room_v4 settings (2026-12-10); keyword arguments override (e.g. cone / impratio for the physics test)."""
        d = dict(version="room_v4", library="v4", textured_weight=2.0, friction_range=(0.4, 0.4))
        d.update(kw)
        return cls(**d)


TEXTURED_SOURCES = ("abo", "ycb", "asos", "gso")


def _pools(split, library="v3"):
    lib = load_library(library, split)
    furn = [a for a in lib if a.get("placement") == "furniture"]
    floorish = lambda a: a["source"] == "abo" and (a.get("product_type") in FLOOR_ONLY_TYPES or a.get("id") in FLOOR_ONLY_IDS)
    return dict(
        main=[a for a in furn if a.get("kind") in MAIN_KINDS],
        other=[a for a in furn if a.get("kind") in OTHER_KINDS],
        small=[a for a in lib if a.get("placement") == "floor" or (not a.get("placement") and floorish(a))],
        hilo=[a for a in lib if a["source"] == "hilo"],
        textured=[a for a in lib if not a.get("placement") and a["source"] in TEXTURED_SOURCES and not floorish(a)],
    )


def _aabb(x, y, R, ex, ey):
    """World half extents of a local ex x ey rectangle rotated by 2x2 R, centred at (x, y)."""
    A = np.abs(R)
    return x, y, A[0, 0] * ex / 2 + A[0, 1] * ey / 2, A[1, 0] * ex / 2 + A[1, 1] * ey / 2


def _overlap(a, b, m):
    return abs(a[0] - b[0]) < a[2] + b[2] + m and abs(a[1] - b[1]) < a[3] + b[3] + m


def _yaw_R(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _place_piece(rng, a, W, D, boxes, wall_p, free_margin=0.6):
    ex, ey = a["extent"][0], a["extent"][1]
    for _ in range(40):
        if rng.random() < wall_p:
            wall = int(rng.integers(4))
            R = _rot(wall)
            _, _, hx, hy = _aabb(0, 0, R, ex, ey)
            if wall == 0:
                x, y = rng.uniform(-W / 2 + hx, W / 2 - hx), D / 2 - hy - 0.01
            elif wall == 2:
                x, y = rng.uniform(-W / 2 + hx, W / 2 - hx), -D / 2 + hy + 0.01
            elif wall == 1:
                x, y = -W / 2 + hx + 0.01, rng.uniform(-D / 2 + hy, D / 2 - hy)
            else:
                x, y = W / 2 - hx - 0.01, rng.uniform(-D / 2 + hy, D / 2 - hy)
            if 2 * hx > W - 0.1 or 2 * hy > D - 0.1:
                continue
        else:
            R = _yaw_R(int(rng.integers(4)) * np.pi / 2 + rng.uniform(-0.14, 0.14))
            _, _, hx, hy = _aabb(0, 0, R, ex, ey)
            if W - 2 * hx - 2 * free_margin < 0 or D - 2 * hy - 2 * free_margin < 0:
                continue
            x = rng.uniform(-W / 2 + hx + free_margin, W / 2 - hx - free_margin)
            y = rng.uniform(-D / 2 + hy + free_margin, D / 2 - hy - free_margin)
        box = (x, y, hx, hy)
        if any(_overlap(box, b, 0.25) for b in boxes):
            continue
        return dict(x=float(x), y=float(y), R=R, box=box)
    return None


def _quat_from_R(R2, extra_yaw=0.0):
    th = float(np.arctan2(R2[1, 0], R2[0, 0])) + extra_yaw
    return [float(np.cos(th / 2)), 0.0, 0.0, float(np.sin(th / 2))]


def _obj_entry(rng, cfg, a, role):
    s = 1.0 if role != "household" else float(np.exp(rng.uniform(*np.log(cfg.scale_range))))
    return dict(shape="mesh", asset=a["name"], source=a["source"], role=role, kind=a.get("kind", ""), scale=s,
                _hh=float(a["extent"][2]) * s,
                density=float(a["density"]), friction=float(rng.uniform(*cfg.friction_range)), roll=0.0001,
                material="scanned", rgba=[1, 1, 1, 1], color_random=False, hollow=False, anchored=False,
                _r=float(a["rxy"]) * s, _h=float(a["extent"][2]) * s, _entry=a)


def sample_room3(seed: int, cfg: Room3Config) -> dict | None:
    from scipy import ndimage
    from force_data.surfaces import surfaces
    rng = np.random.default_rng(seed)
    split = cfg.asset_split
    if split == "auto":
        split = "all" if 1600 <= seed < 2000 else "train"
    P = _pools(split, cfg.library)
    if cfg.textured_weight > 0:                  # one weighted pool: textured objects w, flat-painted HILO 1
        hh_pool = P["hilo"] + P["textured"]
        hh_w = np.array([1.0] * len(P["hilo"]) + [cfg.textured_weight] * len(P["textured"]))
        hh_w /= hh_w.sum()
    for _attempt in range(20):
        W, D = rng.uniform(*cfg.room_w), rng.uniform(*cfg.room_d)
        boxes, pieces, objects = [], [], []
        # ---- main table
        main_a = P["main"][int(rng.integers(len(P["main"])))]
        pl = _place_piece(rng, main_a, W, D, boxes, WALL_PREF.get(main_a.get("kind"), 0.3))
        if pl is None:
            continue
        boxes.append(pl["box"]); pieces.append(dict(entry=main_a, role="main", **pl))
        # ---- other furniture against walls
        for _ in range(int(rng.integers(cfg.n_other_furn[0], cfg.n_other_furn[1] + 1))):
            a = P["other"][int(rng.integers(len(P["other"])))]
            pl = _place_piece(rng, a, W, D, boxes, 1.0)
            if pl is not None:
                boxes.append(pl["box"]); pieces.append(dict(entry=a, role="other", **pl))
        # ---- small floor furniture near the main table
        mx, my, mhx, mhy = pieces[0]["box"]
        for _ in range(int(rng.integers(cfg.n_small_furn[0], cfg.n_small_furn[1] + 1))):
            a = P["small"][int(rng.integers(len(P["small"])))]
            for _try in range(30):
                R = _yaw_R(rng.uniform(-np.pi, np.pi))
                _, _, hx, hy = _aabb(0, 0, R, a["extent"][0], a["extent"][1])
                ang = rng.uniform(-np.pi, np.pi)
                dist = rng.uniform(0.2, 0.9)
                x = mx + np.cos(ang) * (mhx + hx + dist)
                y = my + np.sin(ang) * (mhy + hy + dist)
                box = (x, y, hx, hy)
                if abs(x) + hx > W / 2 - 0.05 or abs(y) + hy > D / 2 - 0.05 or any(_overlap(box, b, 0.1) for b in boxes):
                    continue
                boxes.append(box); pieces.append(dict(entry=a, role="small", x=float(x), y=float(y), R=R, box=box))
                break
        # furniture bodies are objects too (pushable, labelled)
        for p in pieces:
            o = _obj_entry(rng, cfg, p["entry"], "furniture" if p["role"] != "small" else "small_furniture")
            o.update(pos=[p["x"], p["y"], 0.002], quat=_quat_from_R(p["R"]), surface="floor", furn=-1)
            objects.append(o)
        # ---- surfaces of the main table and other furniture, in world coordinates
        surf = []                                    # (piece index, level, usable-mask distance map)
        for pi, p in enumerate(pieces):
            if p["role"] == "small":
                continue
            for L in surfaces(p["entry"]):
                if not L["mask"].any():
                    continue
                dist = ndimage.distance_transform_edt(L["mask"]) * L["res"]
                surf.append(dict(pi=pi, L=L, dist=dist, main=p["role"] == "main"))
        main_s = [s for s in surf if s["main"]]
        other_s = [s for s in surf if not s["main"]]
        placed = []                                  # (pi or -1, level z, x, y, r)
        n_target = int(rng.integers(cfg.n_objects[0], cfg.n_objects[1] + 1))
        for _ in range(n_target * 8):
            if sum(o["role"] == "household" for o in objects) >= n_target:
                break
            if cfg.textured_weight > 0:
                o = _obj_entry(rng, cfg, hh_pool[int(rng.choice(len(hh_pool), p=hh_w))], "household")
            else:
                pool = P["hilo"] if rng.random() < cfg.hilo_share else P["textured"]
                o = _obj_entry(rng, cfg, pool[int(rng.integers(len(pool)))], "household")
            u = rng.random()
            dest = main_s if u < cfg.frac_main else (other_s if u < cfg.frac_main + cfg.frac_other else None)
            if dest is not None and not dest:
                dest = main_s
            if dest:
                s = dest[int(rng.choice(len(dest), p=np.array([x["L"]["area"] for x in dest]) / sum(x["L"]["area"] for x in dest)))]
                L = s["L"]
                ok = (s["dist"] >= o["_r"] + 0.03) & (L["clear"] >= o["_h"] + 0.01)
                if not ok.any():
                    continue
                ii, jj = np.nonzero(ok)
                k = int(rng.integers(len(ii)))
                lx, ly = L["x0"] + ii[k] * L["res"], L["y0"] + jj[k] * L["res"]
                p = pieces[s["pi"]]
                wx, wy = np.array([p["x"], p["y"]]) + p["R"] @ [lx, ly]
                z = float(L["z"])
                key = (s["pi"], round(z, 3))
                surface = "table" if L["clear"][ii[k], jj[k]] >= 0.9 else "shelf"
                furn = s["pi"]
            else:
                r = o["_r"]
                wx, wy = rng.uniform(-W / 2 + r + 0.05, W / 2 - r - 0.05), rng.uniform(-D / 2 + r + 0.05, D / 2 - r - 0.05)
                if any(_overlap((wx, wy, r, r), b, 0.03) for b in boxes):
                    continue
                z, key, surface, furn = 0.0, (-1, 0.0), "floor", -1
            if any(pk == key and np.hypot(wx - px, wy - py) < o["_r"] + pr + 0.01 for pk, px, py, pr in placed):
                continue
            placed.append((key, wx, wy, o["_r"]))
            yaw = rng.uniform(-np.pi, np.pi)
            o.update(pos=[float(wx), float(wy), z + 0.004], quat=[float(np.cos(yaw / 2)), 0, 0, float(np.sin(yaw / 2))],
                     surface=surface, furn=furn)
            objects.append(o)
        if sum(o["role"] == "household" for o in objects) < cfg.n_objects[0]:
            continue
        # ---- cameras: a mix of view types (VIEW_MIX), each checked to be inside the room and not inside furniture
        cams, anchors = [], []
        hh = [o for o in objects if o["role"] == "household"]

        def pick_target(vt):
            on_main = [o for o in hh if o.get("furn") == 0]
            if vt in ("close", "medium"):
                pool = on_main or hh
                if rng.random() < 0.6:
                    c = np.mean([o["pos"] for o in pool], 0)
                else:
                    c = np.array(pool[int(rng.integers(len(pool)))]["pos"])
                return np.asarray(c) + rng.normal(0, [0.06, 0.06, 0.03]), pool
            if vt == "zoom":
                o = hh[int(rng.integers(len(hh)))]
                return np.array(o["pos"]) + [0, 0, 0.5 * o.get("_hh", 0.05)], [o]
            if vt == "low":
                pool = [o for o in hh if o["pos"][2] < 0.5] or [o for o in objects if o["role"] == "small_furniture"] or hh
                o = pool[int(rng.integers(len(pool)))]
                return np.array(o["pos"]) + rng.normal(0, [0.05, 0.05, 0.02]), [o]
            p = pieces[0]                                   # far: the main table / room centre
            c = np.array([p["x"], p["y"], 0.6]) if rng.random() < 0.7 else np.array([0.0, 0.0, 0.5])
            return c + rng.normal(0, [0.2, 0.2, 0.1]), hh

        def ok_pos(pos):
            if abs(pos[0]) > W / 2 - 0.15 or abs(pos[1]) > D / 2 - 0.15:
                return False
            for q in pieces:                                # inside a piece's footprint only if well above it
                if _overlap((pos[0], pos[1], 0, 0), q["box"], 0.08) and pos[2] < q["entry"]["extent"][2] + 0.25:
                    return False
            return True

        for vt, n_v in VIEW_MIX:
            for _ in range(n_v):
                for _try in range(80):
                    tgt, _ = pick_target(vt)
                    ang = rng.uniform(-np.pi, np.pi)
                    if vt == "far":
                        # stand near a wall or corner, look across the room
                        pos = np.array([rng.uniform(-W / 2 + 0.2, W / 2 - 0.2), rng.uniform(-D / 2 + 0.2, D / 2 - 0.2),
                                        rng.uniform(1.2, 1.9)])
                        if min(W / 2 - abs(pos[0]), D / 2 - abs(pos[1])) > 0.6 or np.hypot(*(pos[:2] - tgt[:2])) < 1.8:
                            continue
                        fovy = rng.uniform(65, 80)
                    else:
                        dist, h, fovy = {"close": ((0.3, 0.7), (0.9, 1.5), (50, 65)),
                                         "medium": ((0.8, 1.6), (1.0, 1.6), (45, 65)),
                                         "zoom": ((0.5, 1.2), (0.8, 1.6), (20, 35)),
                                         "low": ((0.6, 1.5), (0.3, 0.7), (50, 70))}[vt]
                        d = rng.uniform(*dist)
                        pos = np.array([tgt[0] + np.cos(ang) * d, tgt[1] + np.sin(ang) * d, rng.uniform(*h)])
                        fovy = rng.uniform(*fovy)
                    if not ok_pos(pos) or np.linalg.norm(tgt - pos) < 0.2:
                        continue
                    break
                else:
                    continue
                f = tgt - pos
                f /= np.linalg.norm(f)
                x = np.cross(f, [0, 0, 1.0]); x /= np.linalg.norm(x)
                y = np.cross(x, f)
                roll = np.deg2rad(rng.uniform(-5, 5))      # slight camera roll
                x, y = np.cos(roll) * x + np.sin(roll) * y, -np.sin(roll) * x + np.cos(roll) * y
                cams.append(dict(pos=pos.tolist(), xaxis=x.tolist(), yaxis=y.tolist(), fovy=float(fovy),
                                 target=np.asarray(tgt).tolist(), view_type=vt))
                anchors.append(dict(pos=pos[:2].tolist(), heading=float(np.arctan2(f[1], f[0])), cam_h=float(pos[2]),
                                    view_type=vt))
        if len(cams) < cfg.n_views:
            continue
        lighting = dict(
            ambient=float(rng.uniform(0.2, 0.4)), diffuse=float(rng.uniform(0.5, 0.8)),
            light_xy=[float(rng.uniform(-W / 4, W / 4)), float(rng.uniform(-D / 4, D / 4))],
            floor1=np.round(rng.uniform(0.15, 0.8, 3), 3).tolist(), floor2=np.round(rng.uniform(0.15, 0.8, 3), 3).tolist(),
            floor_checker=bool(rng.random() < 0.5), wall=np.round(rng.uniform(0.55, 0.95, 3), 3).tolist(), extra_lights=[])
        for _ in range(int(rng.integers(cfg.n_lights[0], cfg.n_lights[1] + 1)) - 1):
            warm = rng.uniform(0, 1)
            col = np.array([1.0, 0.92 + 0.06 * warm, 0.8 + 0.2 * warm]) * rng.uniform(0.25, 0.6)
            lighting["extra_lights"].append(dict(xy=[float(rng.uniform(-W / 2.5, W / 2.5)), float(rng.uniform(-D / 2.5, D / 2.5))],
                                                 rgb=np.round(col, 3).tolist()))
        for o in objects:
            for k in ("_r", "_h", "_hh", "_entry"):
                o.pop(k, None)
        return dict(seed=int(seed), kind=cfg.version, cfg=cfg.to_dict(), room=dict(w=W, d=D, h=cfg.wall_h),
                    furniture=[dict(asset=p["entry"]["name"], role=p["role"], x=p["x"], y=p["y"]) for p in pieces],
                    objects=objects, cameras=cams, lighting=lighting, view_anchors=anchors,
                    robot_anchor=dict(pos=anchors[0]["pos"], heading=anchors[0]["heading"], cam_h=anchors[0]["cam_h"]))
    return None


def _contact_opts(cfg):
    """Contact options of a room spec's config (room_v3 specs have none: MuJoCo defaults, pyramidal, impratio 1)."""
    s = ""
    if cfg.get("cone", "pyramidal") != "pyramidal":
        s += f' cone="{cfg["cone"]}"'
    if cfg.get("impratio", 1.0) != 1.0:
        s += f' impratio="{cfg["impratio"]:g}"'
    if cfg.get("noslip_iterations", 0):
        s += f' noslip_iterations="{int(cfg["noslip_iterations"])}"'
    return s


def build_room3_mjcf(spec: dict) -> str:
    cfg, L, rm = spec["cfg"], spec["lighting"], spec["room"]
    W, D, Hh = rm["w"], rm["d"], rm["h"]
    wall = [*L["wall"], 1.0]
    g = [_box(f"wall{k}", s, p, wall) for k, (s, p) in enumerate([
        ([W / 2 + 0.05, 0.05, Hh / 2], [0, D / 2 + 0.05, Hh / 2]), ([W / 2 + 0.05, 0.05, Hh / 2], [0, -D / 2 - 0.05, Hh / 2]),
        ([0.05, D / 2 + 0.05, Hh / 2], [W / 2 + 0.05, 0, Hh / 2]), ([0.05, D / 2 + 0.05, Hh / 2], [-W / 2 - 0.05, 0, Hh / 2])])]
    assets, bodies, tex_seen = [], [], set()
    for i, o in enumerate(spec["objects"]):
        a, s = o["asset"], o.get("scale", 1.0)
        visuals, cols = asset_files(a)
        sc = f'scale="{s:.5g} {s:.5g} {s:.5g}"'
        geoms = []
        for k, (vis, tex, rgba) in enumerate(visuals):
            assets.append(f'<mesh name="o{i}_v{k}" file="{vis}" {sc}/>')
            if tex:
                tn = f"{a}_t{k}"
                if tn not in tex_seen:
                    tex_seen.add(tn)
                    assets.append(f'<texture name="{tn}" type="2d" file="{tex}"/><material name="{tn}_m" texture="{tn}"/>')
                mat = f'material="{tn}_m"'
            else:
                mat = f'rgba="{_f(rgba)}"'
            geoms.append(f'<geom name="obj{i}_v{k}" type="mesh" mesh="o{i}_v{k}" {mat} contype="0" conaffinity="0" '
                         f'density="0" group="2"/>')
        for k, c in enumerate(cols):
            assets.append(f'<mesh name="o{i}_c{k}" file="{c}" {sc}/>')
            geoms.append(f'<geom name="obj{i}_c{k}" type="mesh" mesh="o{i}_c{k}" density="{o["density"]:.5g}" '
                         f'friction="{o["friction"]:.4g} 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>')
        bodies.append(f'<body name="obj{i}" pos="{_f(o["pos"])}" quat="{_f(o["quat"])}"><freejoint name="obj{i}_j"/>'
                      f'{"".join(geoms)}</body>')
    cams = [f'<camera name="cam{i}" mode="fixed" pos="{_f(c["pos"])}" xyaxes="{_f(c["xaxis"])} {_f(c["yaxis"])}" '
            f'fovy="{c["fovy"]:.4g}"/>' for i, c in enumerate(spec["cameras"])]
    a_, d_ = L["ambient"], L["diffuse"]
    lx, ly = L["light_xy"]
    floortex = (f'<texture name="floortex" type="2d" builtin="checker" rgb1="{_f(L["floor1"])}" rgb2="{_f(L["floor2"])}" width="512" height="512"/>'
                if L["floor_checker"] else
                f'<texture name="floortex" type="2d" builtin="flat" rgb1="{_f(L["floor1"])}" rgb2="{_f(L["floor2"])}" '
                f'mark="random" random="0.05" markrgb="{_f(L["floor2"])}" width="512" height="512"/>')
    extra = [f'<light name="ceiling{k + 1}" directional="false" pos="{e["xy"][0]:.3g} {e["xy"][1]:.3g} {Hh - 0.05:.3g}" '
             f'dir="0 0 -1" diffuse="{_f(e["rgb"])}" cutoff="80" exponent="1" attenuation="1 0 0" castshadow="false"/>'
             for k, e in enumerate(L.get("extra_lights", []))]
    nl = "\n    "
    return f"""<mujoco model="morphheat_room3_{spec['seed']}">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"{_contact_opts(cfg)}/>
  <size memory="200M"/>
  <statistic center="0 0 1" extent="{max(W, D):.3g}"/>
  <visual>
    <global offwidth="{cfg['width']}" offheight="{cfg['height']}"/>
    <headlight ambient="{a_:.3g} {a_:.3g} {a_:.3g}" diffuse="0.25 0.25 0.25" specular="0.05 0.05 0.05"/>
    <quality shadowsize="4096"/>
    <map znear="0.01" zfar="50"/>
  </visual>
  <asset>
    {floortex}
    <material name="floormat" texture="floortex" texrepeat="{W:.2g} {D:.2g}"/>
    <texture type="skybox" builtin="flat" rgb1="0.9 0.9 0.9" rgb2="0.9 0.9 0.9" width="64" height="64"/>
    {nl.join(assets)}
  </asset>
  <worldbody>
    <light name="ceiling" directional="false" pos="{lx:.3g} {ly:.3g} {Hh - 0.05:.3g}" dir="0 0 -1" diffuse="{d_:.3g} {d_:.3g} {d_:.3g}" cutoff="80" exponent="1" attenuation="1 0 0" castshadow="true"/>
    {nl.join(extra)}
    <geom name="floor" type="plane" size="{W / 2 + 0.1:.3g} {D / 2 + 0.1:.3g} 0.1" material="floormat" friction="{FURNITURE_FRICTION} 0.005 0.0001"/>
    {nl.join(g)}
    {nl.join(cams)}
    {nl.join(bodies)}
  </worldbody>
</mujoco>
"""

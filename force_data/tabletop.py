"""Procedural tabletop scenes for MuJoCo.

A scene is a plain-dict *spec* (fully determined by an RNG seed) that is turned
into an MJCF string by `build_mjcf`. The spec and XML are both saved with every
sample so a scene can be rebuilt exactly (e.g. to add a robot in stage 2).

Layout: floor, a static table, an optional static shelf behind it (+y), and
N primitive objects (box / cylinder / sphere / capsule) on the table, shelf
boards, or floor. Object material sets density, friction and a colour band, so
there is a visual cue for mass (with some colours randomised to avoid a pure
colour shortcut). Cameras look at the table from the -y side.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, field, asdict

import numpy as np

# density kg/m^3, sliding friction range, base hue, saturation / value ranges
MATERIALS = {
    "foam":    dict(density=(20, 60),     friction=(0.8, 1.2), hue=0.15, sat=(0.5, 0.9),  val=(0.8, 1.0)),
    "wood":    dict(density=(400, 800),   friction=(0.4, 0.7), hue=0.08, sat=(0.4, 0.7),  val=(0.4, 0.7)),
    "plastic": dict(density=(900, 1400),  friction=(0.3, 0.6), hue=0.60, sat=(0.6, 1.0),  val=(0.6, 1.0)),
    "stone":   dict(density=(2200, 3000), friction=(0.6, 0.9), hue=0.35, sat=(0.05, 0.25), val=(0.3, 0.6)),
    "metal":   dict(density=(6000, 8500), friction=(0.3, 0.5), hue=0.00, sat=(0.0, 0.08), val=(0.55, 0.85)),
}
MATERIAL_NAMES = list(MATERIALS)
SHAPES = ["box", "cylinder", "sphere", "capsule"]
FURNITURE_FRICTION = 0.3  # MuJoCo takes the max of the pair, so objects' own friction dominates


@dataclass
class SceneConfig:
    width: int = 256
    height: int = 256
    version: str = "v1"
    n_objects: tuple = (4, 12)
    n_views: int = 1
    shelf_prob: float = 0.5
    surface_weights: tuple = (0.7, 0.2, 0.1)  # table, shelf, floor
    color_noise_prob: float = 0.2             # prob. an object's colour ignores its material
    anchored_prob: float = 0.08               # prob. a clutter object is welded in place (no visual cue)
    hollow_prob: float = 0.08                 # prob. density x0.1 while keeping the material's look
    roll_coef: tuple = (0.05, 0.6)            # rolling resistance / radius (log-uniform) for spheres/capsules
    cam_dist: tuple = (0.6, 1.15)             # x table-size scale
    cam_fovy: tuple = (40, 55)
    shape_weights: tuple = (0.4, 0.3, 0.15, 0.15)
    material_weights: tuple = (0.1, 0.15, 0.2, 0.25, 0.3)   # foam, wood, plastic, stone, metal

    def to_dict(self):
        return asdict(self)


def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _color(rng, mat, noise_prob):
    if rng.random() < noise_prob:
        h, s, v = rng.random(), rng.uniform(0.2, 1.0), rng.uniform(0.3, 1.0)
    else:
        m = MATERIALS[mat]
        h = (m["hue"] + rng.uniform(-0.04, 0.04)) % 1.0
        s, v = rng.uniform(*m["sat"]), rng.uniform(*m["val"])
    return [*colorsys.hsv_to_rgb(h, s, v), 1.0]


def _sample_object(rng, cfg):
    shape = SHAPES[rng.choice(len(SHAPES), p=np.array(cfg.shape_weights) / sum(cfg.shape_weights))]
    yaw = rng.uniform(-np.pi, np.pi)
    qyaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    if shape == "box":
        size = [_loguniform(rng, 0.03, 0.12) for _ in range(3)]
        foot, zhalf, quat = float(np.hypot(size[0], size[1])), size[2], qyaw
    elif shape == "cylinder":
        size = [_loguniform(rng, 0.03, 0.09), _loguniform(rng, 0.03, 0.13)]
        foot, zhalf, quat = size[0], size[1], qyaw
    elif shape == "sphere":
        size = [_loguniform(rng, 0.03, 0.08)]
        foot, zhalf, quat = size[0], size[0], qyaw
    else:  # capsule lying on its side
        size = [_loguniform(rng, 0.025, 0.06), _loguniform(rng, 0.04, 0.12)]
        qy90 = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])
        foot, zhalf, quat = size[0] + size[1], size[0], _qmul(qyaw, qy90)
    mw = np.array(cfg.material_weights, dtype=float)
    mat = MATERIAL_NAMES[rng.choice(len(MATERIAL_NAMES), p=mw / mw.sum())]
    m = MATERIALS[mat]
    color_random = bool(rng.random() < cfg.color_noise_prob)
    hollow = bool(rng.random() < cfg.hollow_prob)
    density = float(rng.uniform(*m["density"])) * (0.1 if hollow else 1.0)
    roll = 0.0001
    if shape in ("sphere", "capsule"):
        roll = _loguniform(rng, *cfg.roll_coef) * size[0]   # resistance torque = roll * normal force
    return dict(
        shape=shape, size=size, quat=[float(q) for q in quat], material=mat,
        density=density, friction=float(rng.uniform(*m["friction"])), roll=float(roll),
        rgba=_color(rng, mat, 1.0 if color_random else 0.0), color_random=color_random, hollow=hollow,
        anchored=bool(rng.random() < cfg.anchored_prob),
        _foot=foot, _zhalf=zhalf,
    )


def _look_at_camera(rng, target, dist_scale, cfg):
    az = np.deg2rad(rng.uniform(-70, 70))     # 0 = camera on -y side looking toward +y
    el = np.deg2rad(rng.uniform(20, 60))
    dist = rng.uniform(*cfg.cam_dist) * dist_scale
    tgt = np.asarray(target) + rng.normal(0, [0.05, 0.05, 0.02])
    pos = tgt + dist * np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    f = tgt - pos
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return dict(pos=pos.tolist(), xaxis=x.tolist(), yaxis=y.tolist(), fovy=float(rng.uniform(*cfg.cam_fovy)),
                target=tgt.tolist())


def sample_scene(seed: int, cfg: SceneConfig) -> dict:
    rng = np.random.default_rng(seed)
    th = rng.uniform(0.6, 0.9)
    tdx, tdy = rng.uniform(0.35, 0.7), rng.uniform(0.3, 0.5)
    table = dict(h=th, hx=tdx, hy=tdy, thick=0.02, rgba=_color(rng, "wood", 0.5))
    surfaces = [dict(kind="table", cx=0.0, cy=0.0, hx=tdx, hy=tdy, z=th, zmax=10.0)]

    shelf = None
    if rng.random() < cfg.shelf_prob:
        sy = tdy + rng.uniform(0.25, 0.45)
        sw, sd = rng.uniform(0.35, 0.7), rng.uniform(0.15, 0.25)
        n_boards = int(rng.integers(2, 4))
        z0 = rng.uniform(0.3, 0.6)
        gap = rng.uniform(0.3, 0.45)
        boards = [z0 + i * gap for i in range(n_boards)]
        shelf = dict(cy=sy, hx=sw, hy=sd, boards=boards, gap=gap, thick=0.015, rgba=_color(rng, "wood", 0.5))
        for i, z in enumerate(boards):
            zmax = gap - 0.03 if i < n_boards - 1 else 10.0
            surfaces.append(dict(kind="shelf", cx=0.0, cy=sy, hx=sw, hy=sd, z=z + 0.0075, zmax=zmax))
    floor_surf = dict(kind="floor", cx=0.0, cy=-(tdy + 0.4), hx=0.7, hy=0.2, z=0.0, zmax=10.0)
    surfaces.append(floor_surf)

    w = np.array(cfg.surface_weights, dtype=float)
    if shelf is None:
        w[1] = 0.0
    w /= w.sum()
    by_kind = {k: [s for s in surfaces if s["kind"] == k] for k in ("table", "shelf", "floor")}

    objects, placed = [], []
    n_target = int(rng.integers(cfg.n_objects[0], cfg.n_objects[1] + 1))
    for _ in range(n_target * 6):
        if len(objects) >= n_target:
            break
        o = _sample_object(rng, cfg)
        kind = ("table", "shelf", "floor")[rng.choice(3, p=w)]
        s = by_kind[kind][rng.integers(len(by_kind[kind]))]
        if 2 * o["_zhalf"] > s["zmax"] or o["_foot"] > min(s["hx"], s["hy"]) * 0.95:
            continue
        x = s["cx"] + rng.uniform(-s["hx"] + o["_foot"], s["hx"] - o["_foot"])
        y = s["cy"] + rng.uniform(-s["hy"] + o["_foot"], s["hy"] - o["_foot"])
        if any(abs(z - s["z"]) < 1e-6 and np.hypot(x - px, y - py) < o["_foot"] + r + 0.01
               for px, py, z, r in placed):
            continue
        placed.append((x, y, s["z"], o["_foot"]))
        o["pos"] = [float(x), float(y), float(s["z"] + o["_zhalf"] + 0.003)]
        o["surface"] = kind
        objects.append(o)
    for o in objects:
        o.pop("_foot"), o.pop("_zhalf")

    # aim at the object cluster (not the table centre) so objects fill more of the frame
    vis = [o["pos"] for o in objects if o["surface"] != "floor"] or [[0.0, 0.0, th]]
    centroid = np.mean(vis, axis=0)
    dist_scale = max(0.8, tdx / 0.5)
    cams = []
    for _ in range(cfg.n_views):
        tgt = centroid if rng.random() < 0.8 else np.asarray(vis[rng.integers(len(vis))])
        cams.append(_look_at_camera(rng, tgt, dist_scale, cfg))
    light_dir = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), -1.0])
    lighting = dict(
        dir=(light_dir / np.linalg.norm(light_dir)).tolist(),
        diffuse=float(rng.uniform(0.4, 0.8)), ambient=float(rng.uniform(0.15, 0.4)),
        floor1=np.round(rng.uniform(0.1, 0.9, 3), 3).tolist(), floor2=np.round(rng.uniform(0.1, 0.9, 3), 3).tolist(),
        sky1=np.round(rng.uniform(0.5, 1.0, 3), 3).tolist(), sky2=np.round(rng.uniform(0.0, 0.4, 3), 3).tolist(),
    )
    return dict(seed=int(seed), cfg=cfg.to_dict(), table=table, shelf=shelf, objects=objects,
                cameras=cams, lighting=lighting)


def _f(v):
    return " ".join(f"{float(x):.5g}" for x in v)


def build_mjcf(spec: dict) -> str:
    cfg, t, L = spec["cfg"], spec["table"], spec["lighting"]
    g = []  # static furniture geoms
    th, hx, hy, tk = t["h"], t["hx"], t["hy"], t["thick"]
    rgba = _f(t["rgba"])
    fr = f'friction="{FURNITURE_FRICTION} 0.005 0.0001"'
    g.append(f'<geom name="table_top" type="box" size="{hx} {hy} {tk}" pos="0 0 {th - tk}" rgba="{rgba}" {fr}/>')
    leg = 0.025
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        lh = (th - 2 * tk) / 2
        g.append(f'<geom name="table_leg{i}" type="box" size="{leg} {leg} {lh:.5g}" '
                 f'pos="{sx * (hx - leg):.5g} {sy * (hy - leg):.5g} {lh:.5g}" rgba="{rgba}" {fr}/>')
    s = spec["shelf"]
    if s is not None:
        rgba = _f(s["rgba"])
        top = s["boards"][-1] + 0.1
        g.append(f'<geom name="shelf_back" type="box" size="{s["hx"]:.5g} 0.01 {top / 2:.5g}" '
                 f'pos="0 {s["cy"] + s["hy"] + 0.01:.5g} {top / 2:.5g}" rgba="{rgba}" {fr}/>')
        for i, sx in enumerate((1, -1)):
            g.append(f'<geom name="shelf_side{i}" type="box" size="0.01 {s["hy"]:.5g} {top / 2:.5g}" '
                     f'pos="{sx * (s["hx"] + 0.01):.5g} {s["cy"]:.5g} {top / 2:.5g}" rgba="{rgba}" {fr}/>')
        for i, z in enumerate(s["boards"]):
            g.append(f'<geom name="shelf_board{i}" type="box" size="{s["hx"]:.5g} {s["hy"]:.5g} {s["thick"] / 2}" '
                     f'pos="0 {s["cy"]:.5g} {z:.5g}" rgba="{rgba}" {fr}/>')

    bodies = []
    for i, o in enumerate(spec["objects"]):
        joint = "" if o["anchored"] else f'<freejoint name="obj{i}_j"/>'
        bodies.append(
            f'<body name="obj{i}" pos="{_f(o["pos"])}" quat="{_f(o["quat"])}">{joint}'
            f'<geom name="obj{i}_g" type="{o["shape"]}" size="{_f(o["size"])}" density="{o["density"]:.5g}" '
            f'friction="{o["friction"]:.4g} 0.005 {o.get("roll", 0.0001):.4g}" '
            f'condim="{6 if o["shape"] in ("sphere", "capsule") else 3}" rgba="{_f(o["rgba"])}"/></body>')

    cams = [f'<camera name="cam{i}" mode="fixed" pos="{_f(c["pos"])}" '
            f'xyaxes="{_f(c["xaxis"])} {_f(c["yaxis"])}" fovy="{c["fovy"]:.4g}"/>'
            for i, c in enumerate(spec["cameras"])]
    a, d = L["ambient"], L["diffuse"]
    # spot light (directional-light shadow maps showed heavy acne; see logs/shadow_variants2.png)
    spot_pos = np.array([0.0, 0.2, 0.7]) - 2.5 * np.asarray(L["dir"])
    nl = "\n    "
    return f"""<mujoco model="morphheat_scene_{spec['seed']}">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <statistic center="0 0.2 0.6" extent="1.5"/>
  <visual>
    <global offwidth="{cfg['width']}" offheight="{cfg['height']}"/>
    <headlight ambient="{a:.3g} {a:.3g} {a:.3g}" diffuse="0.3 0.3 0.3" specular="0.1 0.1 0.1"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture name="floortex" type="2d" builtin="checker" rgb1="{_f(L['floor1'])}" rgb2="{_f(L['floor2'])}" width="512" height="512"/>
    <material name="floormat" texture="floortex" texrepeat="4 4"/>
    <texture type="skybox" builtin="gradient" rgb1="{_f(L['sky1'])}" rgb2="{_f(L['sky2'])}" width="256" height="256"/>
  </asset>
  <worldbody>
    <light name="sun" directional="false" pos="{_f(spot_pos)}" dir="{_f(L['dir'])}" diffuse="{d:.3g} {d:.3g} {d:.3g}" cutoff="50" exponent="2" attenuation="1 0 0" castshadow="true"/>
    <geom name="floor" type="plane" size="3 3 0.1" material="floormat" friction="{FURNITURE_FRICTION} 0.005 0.0001"/>
    {nl.join(g)}
    {nl.join(cams)}
    {nl.join(bodies)}
  </worldbody>
</mujoco>
"""

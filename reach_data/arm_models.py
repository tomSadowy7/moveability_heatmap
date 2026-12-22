"""Robot morphologies for stage 2: Menagerie arms, uniformly scaled, with a parametric gripper proxy.

A robot *config* is a plain dict (family, scale, gripper opening / finger length, payload, max push force,
base pose). `build_robot_scene` attaches the scaled arm + gripper proxy to a scene MJCF at the base pose.
The robot is never rendered into the training images; it is only used for kinematic labels.

Gripper proxy (child of the arm's flange, +z = approach, +y = closing axis):
  palm box (z in [0, 0.06]), two finger boxes at y = ±(opening/2 + 0.008), length finger_len,
  site "tcp" between the fingertips (z = 0.06 + finger_len - 0.01).
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

MEN = Path(__file__).resolve().parents[1] / "assets" / "mujoco_menagerie"
FAMILIES = {
    # xml, flange site, flange parent body, real payload (kg)
    "ur5e":  dict(xml="universal_robots_ur5e/ur5e.xml",   site="attachment_site", parent="wrist_3_link",  payload=5.0),
    "panda": dict(xml="franka_emika_panda/panda_nohand.xml", site="attachment_site", parent="attachment", payload=3.0),
    "gen3":  dict(xml="kinova_gen3/gen3.xml",             site="pinch_site",      parent="bracelet_link", payload=4.0),
    "xarm7": dict(xml="ufactory_xarm7/xarm7_nohand.xml",  site="attachment_site", parent="link7",         payload=3.5),
}
FAMILY_NAMES = list(FAMILIES)
ID_FAMILIES = ("ur5e", "panda", "gen3")
OOD_FAMILY = "xarm7"
KINDS = ("id", "ood_family", "ood_param")

ID_RANGES = dict(scale=(0.8, 1.25), opening=(0.05, 0.12), payload=(1.5, 10.0))
OOD_RANGES = dict(scale=[(0.6, 0.75), (1.3, 1.5)], opening=[(0.03, 0.045), (0.13, 0.16)],
                  payload=[(0.7, 1.3), (12.0, 20.0)])
PALM = 0.06


def _logu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def sample_robot_config(rng, spec: dict, kind: str = "id") -> dict:
    """Sample morphology + a base pose beside the table (not overlapping floor objects)."""
    fam = OOD_FAMILY if kind == "ood_family" else ID_FAMILIES[rng.integers(len(ID_FAMILIES))]
    scale = rng.uniform(*ID_RANGES["scale"])
    opening = rng.uniform(*ID_RANGES["opening"])
    payload = _logu(rng, *ID_RANGES["payload"])
    if kind == "ood_param":           # push one or more parameters outside the training range
        which = [p for p in ("scale", "opening", "payload") if rng.random() < 0.5] or \
                [("scale", "opening", "payload")[rng.integers(3)]]
        for p in which:
            lo, hi = OOD_RANGES[p][rng.integers(2)]
            v = _logu(rng, lo, hi) if p == "payload" else rng.uniform(lo, hi)
            scale, opening, payload = (v if p == "scale" else scale, v if p == "opening" else opening,
                                       v if p == "payload" else payload)
    if spec.get("kind") == "room":    # robot's-eye camera: base just ahead of the camera spot, on a mobile torso
        a = spec["robot_anchor"]
        h = a["heading"]
        fwd, lat = rng.uniform(0.0, 0.25), rng.uniform(-0.2, 0.2)
        pos = [a["pos"][0] + fwd * np.cos(h) - lat * np.sin(h), a["pos"][1] + fwd * np.sin(h) + lat * np.cos(h),
               float(rng.uniform(0.55, 0.95))]
        yaw = float(h + rng.uniform(-np.pi / 6, np.pi / 6))
        return dict(family=fam, kind=kind, scale=float(scale), opening=float(opening),
                    finger_len=float(rng.uniform(0.035, 0.06)), payload=float(payload),
                    max_push=float(9.81 * payload), base_pos=[float(p) for p in pos], base_yaw=yaw, side="room")
    t = spec["table"]
    floor_objs = [o["pos"] for o in spec["objects"] if o["surface"] == "floor"]
    for _ in range(100):
        side = ("front", "left", "right")[rng.integers(3)]
        d = rng.uniform(0.08, 0.25)
        if side == "front":
            pos = [rng.uniform(-t["hx"], t["hx"]) * 0.8, -(t["hy"] + d), 0.0]
        else:
            sx = -1 if side == "left" else 1
            pos = [sx * (t["hx"] + d), rng.uniform(-t["hy"], t["hy"]) * 0.8, 0.0]
        if all(np.hypot(pos[0] - p[0], pos[1] - p[1]) > 0.25 for p in floor_objs):
            break
    pos[2] = float(t["h"] + rng.uniform(-0.05, 0.05))     # pedestal top near table-top height
    yaw = float(np.arctan2(-pos[1], -pos[0]) + rng.uniform(-np.pi / 6, np.pi / 6))   # face table centre
    return dict(family=fam, kind=kind, scale=float(scale), opening=float(opening),
                finger_len=float(rng.uniform(0.035, 0.06)), payload=float(payload),
                max_push=float(9.81 * payload), base_pos=[float(p) for p in pos], base_yaw=yaw, side=side)


def _scale_spec(arm: mujoco.MjSpec, s: float):
    for b in arm.bodies:
        b.pos = np.asarray(b.pos) * s
        b.ipos = np.asarray(b.ipos) * s
    for g in arm.geoms:
        g.pos = np.asarray(g.pos) * s
        g.size = np.asarray(g.size) * s
        ft = np.asarray(g.fromto)
        if np.all(np.isfinite(ft)):
            g.fromto = ft * s
    for st in arm.sites:
        st.pos = np.asarray(st.pos) * s
    for m in arm.meshes:
        m.scale = np.asarray(m.scale) * s


def build_robot_scene(scene_xml: str, cfg: dict):
    """Return (model, info) with the robot attached under prefix 'r_'."""
    fam = FAMILIES[cfg["family"]]
    spec = mujoco.MjSpec.from_string(scene_xml)
    arm = mujoco.MjSpec.from_file(str(MEN / fam["xml"]))
    home = np.array(arm.keys[0].qpos) if len(arm.keys) else None
    for k in list(arm.keys):
        arm.delete(k)
    _scale_spec(arm, cfg["scale"])
    site = arm.site(fam["site"])
    g = arm.body(fam["parent"]).add_body(name="gripper", pos=site.pos, quat=site.quat)
    op, fl = cfg["opening"], cfg["finger_len"]
    col = [0.2, 0.2, 0.2, 1]
    g.add_geom(name="palm", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, op / 2 + 0.016, PALM / 2],
               pos=[0, 0, PALM / 2], rgba=col)
    for sgn, nm in ((1, "finger_l"), (-1, "finger_r")):
        g.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.008, fl / 2],
                   pos=[0, sgn * (op / 2 + 0.008), PALM + fl / 2], rgba=col)
    g.add_site(name="tcp", pos=[0, 0, PALM + fl - 0.01], size=[0.005, 0.005, 0.005])
    c, s_ = np.cos(cfg["base_yaw"] / 2), np.sin(cfg["base_yaw"] / 2)
    frame = spec.worldbody.add_frame(pos=cfg["base_pos"], quat=[c, 0, 0, s_])
    frame.attach_body(arm.worldbody.first_body(), "r_", "")
    model = spec.compile()

    jids = [j for j in range(model.njnt) if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j).startswith("r_")
            and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r_tcp")
    root = model.body_rootid[model.site_bodyid[tcp]]
    robot_geom = model.body_rootid[model.geom_bodyid] == root
    check_geom = robot_geom & (model.geom_bodyid != root)      # static base link sits on its pedestal: not checked
    # reach bound: sum of body offsets from the first moving body to the TCP
    b, reach = model.site_bodyid[tcp], float(np.linalg.norm(model.site_pos[tcp]))
    first = model.jnt_bodyid[jids[0]]
    while b != first:
        reach += float(np.linalg.norm(model.body_pos[b]))
        b = model.body_parentid[b]
    info = dict(jids=np.array(jids), qadr=model.jnt_qposadr[jids], dadr=model.jnt_dofadr[jids],
                range=model.jnt_range[jids].copy(), limited=model.jnt_limited[jids].astype(bool),
                tcp=tcp, root=root, robot_geom=robot_geom, check_geom=check_geom, shoulder_body=first, reach=reach,
                home=home[: len(jids)] if home is not None else np.zeros(len(jids)), dof=len(jids))
    return model, info

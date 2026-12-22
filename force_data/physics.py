"""Settling, RGB-D rendering and force-probe labelling for one scene.

Two label types are produced (both robot-agnostic, i.e. the unconditional task):

1. Object-level force sweep. For every free object and each of 5 directions
   (+x, -x, +y, -y, +z), a world-frame force is applied at its COM for
   `obj_T` seconds; we binary-search the force levels for the smallest one that
   moves the object (COM displacement > disp_thresh or rotation > rot_thresh).
   -> fmin[N, 5] in Newtons (inf = did not move at the largest level).

2. Pixel probes. On a regular pixel grid, a ray is cast from the camera; if it
   hits a free object, a force is applied at the hit point for `probe_T`
   seconds, in D=5 directions (into the surface, and the 4 horizontal world
   axes) and L force levels. We record the hit body's COM displacement and
   rotation, plus the max displacement of any *other* free body (collateral).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import mujoco
from pathlib import Path

import numpy as np


@dataclass
class LabelConfig:
    settle_s: float = 2.0
    settle_max_extra: int = 3
    settle_vel_tol: float = 0.02
    obj_T: float = 0.5
    obj_levels: tuple = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)
    # "levels": binary search over obj_levels (pilot_v1 / room_v1). "bisect": continuous bisection in log force
    # between obj_f_min and obj_f_max until hi / lo <= 1 + obj_rel_tol, horizontal directions only.
    obj_mode: str = "levels"
    obj_f_min: float = 0.02
    obj_f_max: float = 200.0
    obj_rel_tol: float = 0.1
    probe_stride: int = 8              # 0 = no pixel probes
    probe_T: float = 0.3
    probe_levels: tuple = (5.0, 20.0)
    disp_thresh: float = 0.02      # m
    rot_thresh: float = 0.26       # rad (~15 deg)
    motion_tags: bool = False      # also push each object once at its label force and record how it moves (room_v4)
    # room_v4: "moved" = 2 cm / 15 deg beyond where the object ends up with NO push (one extra zero-force run per
    # object), so an object still drifting / rocking after settling is not labelled by its own drift
    baseline_relative: bool = False
    # room_v4: objects whose label is a creep (physics.object_motion) are bisected again with this many MuJoCo
    # noslip iterations (removes soft-contact slip; ~2x the cost per push, so only for the flagged few), then re-tagged
    creep_noslip: int = 0

    def to_dict(self):
        return asdict(self)


OBJ_DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=float)
HORIZ_DIRS = OBJ_DIRS[:4]


def quat_angle(q0, q1):
    return float(2 * np.arccos(np.clip(abs(np.dot(q0, q1)), 0.0, 1.0)))


def free_object_bodies(model, n_objects):
    """Body id per object index (obj{i}) and whether it has a free joint."""
    bids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"obj{i}") for i in range(n_objects)])
    is_free = np.array([model.body_jntnum[b] > 0 for b in bids])
    return bids, is_free


def settle(model, data, cfg: LabelConfig, free_bids):
    mujoco.mj_forward(model, data)
    n = int(cfg.settle_s / model.opt.timestep)
    mujoco.mj_step(model, data, nstep=n)
    vmax = float(np.abs(data.qvel).max()) if model.nv else 0.0
    extra = 0
    while vmax > cfg.settle_vel_tol and extra < cfg.settle_max_extra:
        mujoco.mj_step(model, data, nstep=n // 2)
        vmax = float(np.abs(data.qvel).max())
        extra += 1
    data.qvel[:] = 0
    data.qacc_warmstart[:] = 0
    mujoco.mj_forward(model, data)
    return dict(settle_vmax=vmax, settle_extra=extra, settled=vmax <= cfg.settle_vel_tol)


def camera_matrices(model, data, cam_name, W, H):
    """Intrinsics K and OpenCV-convention world_from_camera T_wc (x right, y down, z forward)."""
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    fovy = model.cam_fovy[cid]
    f = 0.5 * H / np.tan(np.deg2rad(fovy) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    R_mj = data.cam_xmat[cid].reshape(3, 3)          # columns: cam x (right), y (up), z (backward)
    R_cv = R_mj @ np.diag([1.0, -1.0, -1.0])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_cv, data.cam_xpos[cid]
    return K, T


def render_view(renderer, model, data, cam_name, geom2inst):
    renderer.update_scene(data, camera=cam_name)
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=cam_name)
    depth = renderer.render().copy().astype(np.float32)
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=cam_name)
    seg = renderer.render().copy()
    renderer.disable_segmentation_rendering()
    ids, types = seg[..., 0], seg[..., 1]
    inst = np.full(ids.shape, -1, dtype=np.int16)          # -1 = nothing (sky)
    is_geom = (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
    inst[is_geom] = geom2inst[ids[is_geom]]
    return rgb, depth, inst


def _push(model, d, d0, bid, force, point, nsteps, other_bids):
    mujoco.mj_copyData(d, model, d0)
    d.xfrc_applied[bid, :3] = force
    d.xfrc_applied[bid, 3:] = np.cross(point - d0.xipos[bid], force)
    mujoco.mj_step(model, d, nstep=nsteps)
    disp = float(np.linalg.norm(d.xipos[bid] - d0.xipos[bid]))
    rot = quat_angle(d0.xquat[bid], d.xquat[bid])
    coll = float(np.linalg.norm(d.xipos[other_bids] - d0.xipos[other_bids], axis=1).max()) if len(other_bids) else 0.0
    return disp, rot, coll


def object_force_bisect(model, d0, bids, is_free, cfg: LabelConfig):
    """Per object and horizontal direction, the force interval (lo, hi] that first moves it.

    hi = smallest force tried that moved it (inf if obj_f_max did not); lo = largest that did not (0 if obj_f_min
    already moved it). Bisection is geometric, so the interval is relative: hi / lo <= 1 + obj_rel_tol.
    Returns (hi, lo), each (N, 5); the +z column is not searched and stays (inf, 0) like an anchored object.
    """
    d = mujoco.MjData(model)
    nsteps = int(cfg.obj_T / model.opt.timestep)
    hi_out = np.full((len(bids), len(OBJ_DIRS)), np.inf, dtype=np.float32)
    lo_out = np.zeros((len(bids), len(OBJ_DIRS)), dtype=np.float32)
    n_sims = 0
    for i, b in enumerate(bids):
        if not is_free[i]:
            continue
        others = bids[is_free & (bids != b)]
        if cfg.baseline_relative:                   # where the object ends up with no push at all
            _push(model, d, d0, b, np.zeros(3), d0.xipos[b].copy(), nsteps, others)
            n_sims += 1
            ref_pos, ref_quat = d.xipos[b].copy(), d.xquat[b].copy()

        def moved(f, dv):
            nonlocal n_sims
            n_sims += 1
            disp, rot, _ = _push(model, d, d0, b, f * dv, d0.xipos[b].copy(), nsteps, others)
            if cfg.baseline_relative:
                disp = float(np.linalg.norm(d.xipos[b] - ref_pos))
                rot = quat_angle(ref_quat, d.xquat[b])
            return disp > cfg.disp_thresh or rot > cfg.rot_thresh

        for j, dv in enumerate(HORIZ_DIRS):
            if not moved(cfg.obj_f_max, dv):
                lo_out[i, j] = cfg.obj_f_max
                continue
            if moved(cfg.obj_f_min, dv):
                hi_out[i, j] = cfg.obj_f_min
                continue
            lo, hi = cfg.obj_f_min, cfg.obj_f_max
            while hi / lo > 1.0 + cfg.obj_rel_tol:
                mid = float(np.sqrt(lo * hi))
                if moved(mid, dv):
                    hi = mid
                else:
                    lo = mid
            hi_out[i, j], lo_out[i, j] = hi, lo
    return hi_out, lo_out, n_sims


def object_force_sweep(model, d0, bids, is_free, cfg: LabelConfig):
    d = mujoco.MjData(model)
    nsteps = int(cfg.obj_T / model.opt.timestep)
    levels = cfg.obj_levels
    fmin = np.full((len(bids), len(OBJ_DIRS)), np.inf, dtype=np.float32)
    n_sims = 0
    for i, b in enumerate(bids):
        if not is_free[i]:
            continue
        others = bids[is_free & (bids != b)]

        def moved(f, dv):
            nonlocal n_sims
            n_sims += 1
            disp, rot, _ = _push(model, d, d0, b, f * dv, d0.xipos[b].copy(), nsteps, others)
            return disp > cfg.disp_thresh or rot > cfg.rot_thresh

        for j, dv in enumerate(OBJ_DIRS):
            if not moved(levels[-1], dv):
                continue
            lo, hi = 0, len(levels) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if moved(levels[mid], dv):
                    hi = mid
                else:
                    lo = mid + 1
            fmin[i, j] = levels[lo]
    return fmin, n_sims


# motion classes (object_motion): 0 slide, 1 tip, 2 roll, 3 fall, -1 not tagged
CREEP_RATIO = 0.8           # a slide below this fraction of the static-friction limit is creep
FLAT_DEG = 5.0              # a slide rotates at most this much about any horizontal axis
RISE_M, DROP_M = 0.001, 0.01


def object_motion(model, d0, bids, is_free, fmin, mu, cfg: LabelConfig):
    """How every free object moves at its label force: one push at the upper end of its interval, in its easiest
    horizontal direction, at the centre of mass, for cfg.obj_T. d0 = the settled state the labels were made from,
    mu = each object's sliding friction. Returns per-object arrays:
      motion (i8): 3 fall (centre of mass drops > DROP_M), else 0 slide (rotates <= FLAT_DEG about any horizontal axis;
                   spinning about the vertical is still a slide), else 1 tip
                   (centre of mass rises > RISE_M), else 2 roll; -1 not tagged (fixed, or did not move inside the range)
      creep (bool): slid at a force below CREEP_RATIO x m g (mu cos(theta) - sin(theta)), the least force static
                    friction allows on its support (theta = support tilt): only MuJoCo's soft contacts let it go there
      tilt_deg, rise_m, drop_m, disp_m (f32): max tilt, max rise / drop of the centre of mass, final displacement
      support_tilt_deg (f32): tilt of the strongest supporting contact normal at rest."""
    bodyset = model.geom_bodyid
    n = len(bids)
    motion = np.full(n, -1, np.int8); creep = np.zeros(n, bool)
    tilt_a = np.full(n, np.nan, np.float32); rise_a = np.full(n, np.nan, np.float32)
    drop_a = np.full(n, np.nan, np.float32); disp_a = np.full(n, np.nan, np.float32)
    sup_a = np.full(n, np.nan, np.float32)
    f6 = np.zeros(6)
    best = {}
    for i in range(d0.ncon):                                    # support tilt at rest
        c = d0.contact[i]
        b1, b2 = int(bodyset[c.geom1]), int(bodyset[c.geom2])
        mujoco.mj_contactForce(model, d0, i, f6)
        nrm = np.array(c.frame[:3])
        for b, sgn in ((b1, 1.0), (b2, -1.0)):                 # normal points from geom1 to geom2
            up = -sgn * nrm                                     # normal pushing on body b
            if up[2] > 0 and f6[0] > best.get(b, (0, None))[0]:
                best[b] = (f6[0], up)
    hi4 = fmin[:, :4]
    d = mujoco.MjData(model)
    nsteps = int(cfg.obj_T / model.opt.timestep)
    for k, b in enumerate(bids):
        if b in best:
            sup_a[k] = np.degrees(np.arccos(np.clip(best[b][1][2], -1, 1)))
        F = float(hi4[k].min())
        if not is_free[k] or not np.isfinite(F):
            continue
        j = int(hi4[k].argmin())
        mujoco.mj_copyData(d, model, d0)
        d.xfrc_applied[b, :3] = F * HORIZ_DIRS[j]
        # tilt = change of the world vertical seen from the body (row 2 of xmat), i.e. any rotation about a horizontal
        # axis; the body's own z axis (column 2) misses an object lying on its side that rolls about that axis
        p0 = d0.xipos[b].copy(); up0 = d0.xmat[b].reshape(3, 3)[2, :].copy()
        tilt = rise = drop = 0.0
        for _ in range(nsteps):
            mujoco.mj_step(model, d)
            up = d.xmat[b].reshape(3, 3)[2, :]
            tilt = max(tilt, float(np.degrees(np.arccos(np.clip(up @ up0, -1, 1)))))
            dz = float(d.xipos[b][2] - p0[2])
            rise, drop = max(rise, dz), min(drop, dz)
        tilt_a[k], rise_a[k], drop_a[k] = tilt, rise, drop
        disp_a[k] = float(np.linalg.norm(d.xipos[b] - p0))
        motion[k] = 3 if drop < -DROP_M else 0 if tilt <= FLAT_DEG else 1 if rise > RISE_M else 2
        th = np.radians(sup_a[k]) if np.isfinite(sup_a[k]) else 0.0
        f_static = model.body_mass[b] * 9.81 * max(mu[k] * np.cos(th) - np.sin(th), 0.0)
        creep[k] = bool(motion[k] == 0 and F < CREEP_RATIO * f_static)
    return dict(motion=motion, creep=creep, tilt_deg=tilt_a, rise_m=rise_a, drop_m=drop_a, disp_m=disp_a,
                support_tilt_deg=sup_a)


def pixel_probes(model, d0, K, T_wc, W, H, geom2inst, bids, is_free, cfg: LabelConfig):
    s = cfg.probe_stride
    us, vs = np.meshgrid(np.arange(s // 2, W, s), np.arange(s // 2, H, s))
    uv = np.stack([us.ravel(), vs.ravel()], 1)
    P, D, L = len(uv), 5, len(cfg.probe_levels)
    R, o = T_wc[:3, :3], T_wc[:3, 3]
    Kinv = np.linalg.inv(K)

    def ray(u, v):
        dcam = Kinv @ np.array([u + 0.5, v + 0.5, 1.0])
        dw = R @ dcam
        return dw / np.linalg.norm(dw)

    gid = np.array([-1], dtype=np.int32)

    def cast(u, v):
        dw = ray(u, v)
        dist = mujoco.mj_ray(model, d0, o, dw, None, 1, -1, gid)
        return (dist, int(gid[0]), dw)

    out = dict(
        uv=uv.astype(np.int16), inst=np.full(P, -1, np.int16),
        point=np.full((P, 3), np.nan, np.float32), normal=np.full((P, 3), np.nan, np.float32),
        dirs=np.full((P, D, 3), np.nan, np.float32),
        disp=np.full((P, D, L), np.nan, np.float32), rot=np.full((P, D, L), np.nan, np.float32),
        coll=np.full((P, D, L), np.nan, np.float32),
    )
    d = mujoco.MjData(model)
    nsteps = int(cfg.probe_T / model.opt.timestep)
    free_bids = bids[is_free]
    n_sims = 0
    for p, (u, v) in enumerate(uv):
        dist, g, dw = cast(u, v)
        if g < 0 or dist < 0:
            continue
        inst = int(geom2inst[g])
        out["inst"][p] = inst
        pt = o + dist * dw
        out["point"][p] = pt
        if inst <= 0 or not is_free[inst - 1]:
            out["disp"][p] = out["rot"][p] = out["coll"][p] = 0.0   # static / anchored: never moves
            continue
        # surface normal from two neighbouring rays (fallback: facing the camera)
        n = -dw
        d1, g1, w1 = cast(u + 0.3, v)
        d2, g2, w2 = cast(u, v + 0.3)
        if g1 == g and g2 == g:
            c = np.cross(o + d1 * w1 - pt, o + d2 * w2 - pt)
            if np.linalg.norm(c) > 1e-12:
                n = c / np.linalg.norm(c)
                if np.dot(n, dw) > 0:
                    n = -n
        out["normal"][p] = n
        dirs = np.vstack([-n, HORIZ_DIRS])
        out["dirs"][p] = dirs
        b = bids[inst - 1]
        others = free_bids[free_bids != b]
        for j, dv in enumerate(dirs):
            for k, f in enumerate(cfg.probe_levels):
                out["disp"][p, j, k], out["rot"][p, j, k], out["coll"][p, j, k] = _push(
                    model, d, d0, b, f * dv, pt, nsteps, others)
                n_sims += 1
    return out, n_sims


def simulate_scene(spec: dict, xml: str, cfg: LabelConfig) -> dict:
    t0 = time.time()
    W, H = spec["cfg"]["width"], spec["cfg"]["height"]
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    n_obj = len(spec["objects"])
    bids, is_free = free_object_bodies(model, n_obj)
    st = settle(model, data, cfg, bids[is_free])
    t_settle = time.time()

    # geom id -> instance: -1 none, 0 static (furniture/floor), k+1 object k
    geom2inst = np.zeros(model.ngeom, dtype=np.int16)
    body2inst = {int(b): i + 1 for i, b in enumerate(bids)}
    for g in range(model.ngeom):
        geom2inst[g] = body2inst.get(int(model.geom_bodyid[g]), 0)

    renderer = mujoco.Renderer(model, height=H, width=W)
    views = []
    for c in range(len(spec["cameras"])):
        name = f"cam{c}"
        rgb, depth, inst = render_view(renderer, model, data, name, geom2inst)
        K, T_wc = camera_matrices(model, data, name, W, H)
        views.append(dict(rgb=rgb, depth=depth, inst=inst, K=K, T_wc=T_wc))
    renderer.close()
    t_render = time.time()

    if cfg.obj_mode == "bisect":
        fmin, fmin_lo, n_obj_sims = object_force_bisect(model, data, bids, is_free, cfg)
    else:
        fmin, n_obj_sims = object_force_sweep(model, data, bids, is_free, cfg)
        fmin_lo = None
    t_obj = time.time()
    motion = None
    n_noslip_sims = 0
    if cfg.motion_tags:
        mu = np.array([o["friction"] for o in spec["objects"]], float)
        motion = object_motion(model, data, bids, is_free, fmin, mu, cfg)
        motion["creep_first"] = motion["creep"].copy()
        motion["remeasured"] = np.zeros(len(bids), bool)
        redo = motion["creep"] & is_free
        if cfg.creep_noslip > 0 and redo.any() and fmin_lo is not None:
            # creep = soft-contact slip: measure these objects again with the noslip solver, then re-tag them
            model.opt.noslip_iterations = cfg.creep_noslip
            hi2, lo2, n_noslip_sims = object_force_bisect(model, data, bids, redo, cfg)
            fmin[redo], fmin_lo[redo] = hi2[redo], lo2[redo]
            m2 = object_motion(model, data, bids, redo, fmin, mu, cfg)
            model.opt.noslip_iterations = 0
            for k in ("motion", "tilt_deg", "rise_m", "drop_m", "disp_m"):
                motion[k][redo] = m2[k][redo]
            # their labels now come from the noslip solver, so soft-contact slip is ruled out: a label still below the
            # friction limit is a real mechanism (rocking on a rounded base, rolling), not creep. creep_first keeps the
            # original flag; creep stays True only where noslip could not be used.
            motion["creep"][redo] = False
            motion["remeasured"] = redo
    t_motion = time.time()
    probes, n_probe_sims = [], 0
    if cfg.probe_stride > 0:
        for v in views:
            pr, n = pixel_probes(model, data, v["K"], v["T_wc"], W, H, geom2inst, bids, is_free, cfg)
            probes.append(pr)
            n_probe_sims += n
    t_probe = time.time()

    mass = np.array([model.body_mass[b] for b in bids], dtype=np.float32)
    rest_pos = np.array([data.xipos[b] for b in bids], dtype=np.float32)
    timing = dict(settle=t_settle - t0, render=t_render - t_settle, obj=t_obj - t_render, motion=t_motion - t_obj,
                  probe=t_probe - t_motion, n_noslip_sims=n_noslip_sims, total=t_probe - t0, n_obj_sims=n_obj_sims, n_probe_sims=n_probe_sims)
    return dict(views=views, probes=probes, fmin=fmin, fmin_lo=fmin_lo, motion=motion, mass=mass, is_free=is_free, rest_pos=rest_pos,
                qpos=data.qpos.copy(), settle=st, timing=timing)


def portable_xml(xml: str) -> str:
    """A saved scene's MJCF with its asset paths pointed at this checkout's assets/ (the files store the absolute
    paths of the machine that generated them)."""
    import re
    repo = Path(__file__).resolve().parents[1]
    return re.sub(r'file="[^"]*?/assets/', f'file="{repo}/assets/', xml)

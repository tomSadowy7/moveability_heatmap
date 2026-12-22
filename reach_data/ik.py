"""Robot-conditioned manipulability labels (kinematic + analytic), per (scene, robot config, object).

For every object, candidate end-effector poses are solved with damped-least-squares IK on the arm joints
(with joint limits); a pose counts only if IK converges (4 mm, ~2.3 deg) and the arm + gripper proxy
penetrate nothing (furniture, floor, other objects, or the target itself). Only the final pose is checked,
not a collision-free path.

Candidate poses
  push : approach along base->object, pitched 0/30/50 deg down, TCP 1.5 cm in front of the near face
  top  : top-down grasp at 4 yaws, TCP min(0.7*finger_len, height-1cm) below the top face
  side : approach at the object's centre (pitch 0 or 30 deg down), closing axis horizontal (or vertical at pitch 0)
Labels (C configs x N objects, bool)
  reach_any  : IK converged for any candidate (collisions ignored)
  push_pose  : push pose reachable and collision-free
  push_ok    : push_pose AND free AND fmin along the push direction <= max_push
  fits       : some grasp orientation has object width <= opening - 8 mm
  grasp_ok   : some fitting grasp pose reachable and collision-free
  lift_ok    : grasp_ok AND free AND mass <= payload
  manip      : lift_ok OR push_ok        <- the main conditioned target
"""
from __future__ import annotations

import time

import mujoco
import numpy as np

from reach_data.arm_models import build_robot_scene
from force_data.physics import OBJ_DIRS

LABELS = ("reach_any", "push_pose", "push_ok", "fits", "grasp_ok", "lift_ok", "manip")
POSE_TYPES = ("none", "push", "top", "side_h", "side_v")
PUSH_PITCHES = np.deg2rad([0, 30, 50])
SIDE_PITCHES = np.deg2rad([0, 30])


def half_extent(model, data, g, d):
    """Half extent of geom g along unit world direction d."""
    R = data.geom_xmat[g].reshape(3, 3)
    sz = model.geom_size[g]
    t = model.geom_type[g]
    dl = R.T @ d
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return float(np.abs(dl) @ sz)
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(sz[0])
    a = abs(dl[2])
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(sz[0] * np.sqrt(max(0.0, 1 - a * a)) + sz[1] * a)
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(sz[0] + sz[1] * a)
    raise ValueError(t)


class ObjExtent:
    """Centre and half extents of object i: its primitive geom obj{i}_g, or (scanned meshes) the world-frame
    vertices of its collision pieces obj{i}_c*, using the AABB centre and centred support widths."""

    def __init__(self, model, data, i):
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"obj{i}_g")
        self.model, self.data, self.g, self.V = model, data, g, None
        if g >= 0:
            self.c = data.geom_xpos[g].copy()
            return
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"obj{i}")
        V = []
        for k in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b]):
            if model.geom_contype[k] == 0 and model.geom_conaffinity[k] == 0:
                continue                                   # visual-only mesh
            mid = model.geom_dataid[k]
            a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            V.append(data.geom_xpos[k] + model.mesh_vert[a:a + n] @ data.geom_xmat[k].reshape(3, 3).T)
        self.V = np.concatenate(V)
        self.c = (self.V.min(0) + self.V.max(0)) / 2

    def he(self, d):
        if self.V is None:
            return half_extent(self.model, self.data, self.g, d)
        p = self.V @ d
        return float((p.max() - p.min()) / 2)


def frame_from(approach, closing):
    z = approach / np.linalg.norm(approach)
    y = closing - np.dot(closing, z) * z
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], 1)          # columns x, y, z


class IK:
    def __init__(self, model, info, qpos0, rng):
        self.m, self.info, self.rng = model, info, rng
        self.d = mujoco.MjData(model)
        self.d.qpos[:] = qpos0
        self.qpos0 = qpos0.copy()
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        lo, hi = info["range"][:, 0], info["range"][:, 1]
        unl = ~info["limited"]
        self.lo, self.hi = np.where(unl, -np.pi, lo), np.where(unl, np.pi, hi)
        self.shoulder = None

    def tcp_pose(self, q):
        d = self.d
        d.qpos[self.info["qadr"]] = q
        mujoco.mj_kinematics(self.m, d)
        return d.site_xpos[self.info["tcp"]].copy(), d.site_xmat[self.info["tcp"]].reshape(3, 3).copy()

    def shoulder_pos(self):
        if self.shoulder is None:
            self.tcp_pose(self.info["home"])
            self.shoulder = self.d.xpos[self.info["shoulder_body"]].copy()
        return self.shoulder

    def out_of_reach(self, p_t):
        return np.linalg.norm(p_t - self.shoulder_pos()) > self.info["reach"] * 1.02

    def solve(self, p_t, R_t, restart, iters=200, tol_p=0.004, tol_r=0.04):
        """One IK run from init `restart` (0 = home, else random within limits)."""
        m, d, info = self.m, self.d, self.info
        n_it = 0
        for r in (restart,):
            q = info["home"].copy() if r == 0 else self.rng.uniform(self.lo, self.hi)
            q = np.clip(q, self.lo, self.hi)
            Rt = R_t.copy()
            _, R0 = self.tcp_pose(q)
            if np.dot(R0[:, 1], Rt[:, 1]) < 0:          # gripper is symmetric about its approach axis
                Rt[:, 0] *= -1; Rt[:, 1] *= -1
            best, stall = np.inf, 0
            for _ in range(iters):
                n_it += 1
                p, R = self.tcp_pose(q)
                ep = p_t - p
                er = 0.5 * sum(np.cross(R[:, i], Rt[:, i]) for i in range(3))
                if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                    return q, n_it
                e = np.concatenate([ep, er])
                ne = np.linalg.norm(e)
                if ne < best * 0.995:
                    best, stall = ne, 0
                else:
                    stall += 1
                    if stall > 25:
                        break
                mujoco.mj_comPos(m, d)
                mujoco.mj_jacSite(m, d, self.jacp, self.jacr, info["tcp"])
                J = np.vstack([self.jacp[:, info["dadr"]], self.jacr[:, info["dadr"]]])
                dq = J.T @ np.linalg.solve(J @ J.T + 0.05 ** 2 * np.eye(6), e)
                dq *= min(1.0, 0.3 / (np.abs(dq).max() + 1e-12))
                q = np.clip(q + dq, self.lo, self.hi)
        return None, n_it

    def collides(self, q, tol=0.001):
        d = self.d
        d.qpos[self.info["qadr"]] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_collision(self.m, d)
        rg, cg = self.info["robot_geom"], self.info["check_geom"]
        for c in d.contact[: d.ncon]:
            if c.dist < -tol and ((cg[c.geom1] and not rg[c.geom2]) or (cg[c.geom2] and not rg[c.geom1])):
                return True
        return False


def label_config(scene_xml, qpos_scene, n_obj, obj_fmin, obj_mass, obj_free, cfg, rng):
    model, info = build_robot_scene(scene_xml, cfg)
    q0 = np.zeros(model.nq)
    q0[: len(qpos_scene)] = qpos_scene        # scene joints come first; robot joints appended
    ik = IK(model, info, q0, rng)
    ik.tcp_pose(info["home"])
    d = ik.d
    base = np.asarray(cfg["base_pos"])
    out = {k: np.zeros(n_obj, bool) for k in LABELS}
    pose_type = np.zeros(n_obj, np.int8)
    q_vis = np.full((n_obj, 7), np.nan, np.float32)
    op, fl = cfg["opening"], cfg["finger_len"]
    zdir = np.array([0, 0, 1.0])
    n_ik = 0
    for i in range(n_obj):
        ob = ObjExtent(model, d, i)
        c = ob.c.copy()
        a = c - base
        a[2] = 0
        a /= np.linalg.norm(a) + 1e-9
        perp = np.cross(zdir, a)
        ez = ob.he(zdir)

        def attempt(p, R, kind, n_starts=6):
            """Up to n_starts IK runs; the first converged, collision-free solution wins."""
            nonlocal n_ik
            if ik.out_of_reach(p):
                return False, False
            reached = False
            for r in range(n_starts):
                q, n = ik.solve(p, R, r)
                n_ik += n
                if q is None:
                    continue
                reached = True
                out["reach_any"][i] = True
                if not ik.collides(q):
                    if pose_type[i] == 0:
                        pose_type[i] = POSE_TYPES.index(kind)
                        q_vis[i, : len(q)] = q
                    return True, True
            return reached, False

        # push: aim at the near face, approach pitched 0 / 30 / 50 deg downward
        ea = ob.he(a)
        face = c - ea * a
        ok = False
        for pitch in PUSH_PITCHES:
            at = np.cos(pitch) * a - np.sin(pitch) * zdir
            _, ok = attempt(face - 0.015 * at, frame_from(at, perp), "push")
            if ok:
                break
        out["push_pose"][i] = ok
        k = int(np.argmax(OBJ_DIRS[:4] @ a))
        out["push_ok"][i] = ok and obj_free[i] and obj_fmin[i, k] <= cfg["max_push"]

        # grasps (only orientations where the object fits between the fingers)
        cands = []
        for yaw in np.arange(4) * np.pi / 4:
            cl = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            w = 2 * ob.he(cl)
            depth = min(0.7 * fl, 2 * ez - 0.01)
            if w <= op - 0.008 and depth >= 0.01:
                cands.append((op - w, c + np.array([0, 0, ez - depth]), frame_from(-zdir, cl), "top"))
        for pitch in SIDE_PITCHES:
            at = np.cos(pitch) * a - np.sin(pitch) * zdir
            if 2 * ob.he(perp) <= op - 0.008:
                cands.append((-pitch, c.copy(), frame_from(at, perp), "side_h"))
            if pitch == 0 and 2 * ez <= op - 0.008:
                cands.append((-0.01, c.copy(), frame_from(a, zdir), "side_v"))
        out["fits"][i] = len(cands) > 0
        cands.sort(key=lambda t: -t[0])
        for _, p, R, kind in cands:
            _, ok = attempt(p, R, kind)
            if ok:
                out["grasp_ok"][i] = True
                break
        if not out["reach_any"][i] and not cands:      # reach label also for objects too big to grasp
            attempt(c + np.array([0, 0, ez + 0.01]), frame_from(-zdir, perp), "top")
        out["lift_ok"][i] = out["grasp_ok"][i] and obj_free[i] and obj_mass[i] <= cfg["payload"]
        out["manip"][i] = out["lift_ok"][i] or out["push_ok"][i]
    return out, pose_type, q_vis, dict(n_ik_iters=n_ik, dof=info["dof"], reach=info["reach"])

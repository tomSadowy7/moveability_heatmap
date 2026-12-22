"""Robot arms for the reachability data: 14 training arms + 3 held-out ones, each with the same simple two-finger hand.

Training arms are randomized: every link gets its own scale (0.8-1.25), joint limits are narrowed by up to 15 %, and the
hand's opening and finger length vary. A quarter keep their real shape. Test arms are always real (scale 1).

    sample_cfg(rng, family, real) -> dict (all random numbers, so the same robot can be rebuilt)
    attach(scene_xml, cfg)        -> (model, info)      info is what reach_data.ik.IK needs
    describe(model, info, cfg)    -> the robot description for the network, in the robot's base frame
    python -m reach_data.robots            # check every arm, draw them all -> figures/reach_robots.png
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import mujoco
import numpy as np

M = Path(__file__).resolve().parents[1]
MEN = M / "assets/mujoco_menagerie"
PALM = .06
# xml; payload kg; flange = signed distance from the last joint's origin along its axis to where the hand is mounted
# (None: the model's own mounting site); small = small hand
A = lambda xml, payload, flange=None, site=None, small=False: dict(xml=xml, payload=payload, flange=flange, site=site, small=small)
ARMS = {
    "panda": A("franka_emika_panda/panda_nohand.xml", 3., site="attachment_site"),
    "ur5e": A("universal_robots_ur5e/ur5e.xml", 5., site="attachment_site"),
    "ur10e": A("universal_robots_ur10e/ur10e.xml", 12.5, site="attachment_site"),
    "gen3": A("kinova_gen3/gen3.xml", 4., site="pinch_site"),
    "sawyer": A("rethink_robotics_sawyer/sawyer.xml", 4., site="attachment_site"),
    "rizon4": A("flexiv_rizon4/flexiv_rizon4.xml", 4., .081),
    "crx5ia": A("fanuc_crx5ia/crx5ia.xml", 5., -.145),
    "omy3m": A("robotis_omy_3m/omy_3m.xml", 3., -.103),
    "wx250s": A("trossen_wx250s/wx250s.xml", .25, .043, small=True),
    "vx300s": A("trossen_vx300s/vx300s.xml", .75, .043, small=True),
    "lite6": A("ufactory_lite6/lite6.xml", .6, site="attachment_site", small=True),
    "z1": A("unitree_z1/z1.xml", 3., .051, small=True),
    "piper": A("agilex_piper/piper.xml", 1.5, .005, small=True),
    "l5": A("arx_l5/arx_l5.xml", 2., .02, small=True),                # payload: the similar X5's, no official number found
    "xarm7": A("ufactory_xarm7/xarm7_nohand.xml", 3.5, site="attachment_site"),
    "iiwa14": A("kuka_iiwa_14/iiwa14.xml", 14., site="attachment_site"),
    "yam": A("i2rt_yam/yam.xml", 2., .005, small=True),
}
HELD_OUT = ("xarm7", "iiwa14", "yam")
TRAIN = tuple(k for k in ARMS if k not in HELD_OUT)
HINGE = mujoco.mjtJoint.mjJNT_HINGE
name = lambda m, t, i: mujoco.mj_id2name(m, t, i)
_cache = {}


def _plain(fam):
    """Facts about the unmodified arm: chain of hinge bodies (names), flange frame in the last body, collision geoms past it."""
    if fam in _cache:
        return _cache[fam]
    a = ARMS[fam]; m = mujoco.MjModel.from_xml_path(str(MEN / a["xml"])); d = mujoco.MjData(m)
    d.qpos[:] = m.key_qpos[0] if m.nkey else 0; mujoco.mj_forward(m, d)
    J = [j for j in range(m.njnt) if m.jnt_type[j] == HINGE]
    home = np.array([d.qpos[m.jnt_qposadr[j]] for j in J]); last = int(m.jnt_bodyid[J[-1]])
    Rb, pb = d.xmat[last].reshape(3, 3), d.xpos[last]
    if a["site"]:
        s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, a["site"]); pos = Rb.T @ (d.site_xpos[s] - pb); R = Rb.T @ d.site_xmat[s].reshape(3, 3)
        keep_last = int(m.site_bodyid[s]); drop = []
    else:
        ax = m.jnt_axis[J[-1]] / np.linalg.norm(m.jnt_axis[J[-1]]); z = ax * np.sign(a["flange"]); pos = m.jnt_pos[J[-1]] + ax * a["flange"]
        t = np.eye(3)[np.argmin(np.abs(z))]; y = np.cross(z, t); y /= np.linalg.norm(y); R = np.stack([np.cross(y, z), y, z], 1); keep_last = last
        drop = []                                                     # the arm's own gripper, if it is part of the last link
        for k, g in enumerate(range(m.body_geomadr[last], m.body_geomadr[last] + m.body_geomnum[last])):
            c = Rb.T @ (d.geom_xpos[g] - pb)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                h = m.geom_dataid[g]; V = d.geom_xpos[g] + m.mesh_vert[m.mesh_vertadr[h]:m.mesh_vertadr[h] + m.mesh_vertnum[h]] @ d.geom_xmat[g].reshape(3, 3).T
                q = (V - pb) @ Rb; c = (q.min(0) + q.max(0)) / 2
            if (c - pos) @ z > .0:
                drop.append(k)
    _cache[fam] = dict(home=home, joints=[name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in J], last=name(m, mujoco.mjtObj.mjOBJ_BODY, last),
                       pos=pos, R=R, drop=drop, has_site=bool(a["site"]), keep=name(m, mujoco.mjtObj.mjOBJ_BODY, keep_last))
    return _cache[fam]


def sample_cfg(rng, fam, real):
    n = len(_plain(fam)["joints"]); small = ARMS[fam]["small"]
    if real:
        return dict(family=fam, link=[1.] * (n + 1), lim=[[1., 1.]] * n, opening=.06 if small else .08, finger_len=.045)
    return dict(family=fam, link=np.round(rng.uniform(.8, 1.25, n + 1), 4).tolist(), lim=np.round(rng.uniform(.85, 1., (n, 2)), 4).tolist(),
                opening=round(float(rng.uniform(.05, .08) if small else rng.uniform(.06, .12)), 4), finger_len=round(float(rng.uniform(.035, .06)), 4))


def _scale_body(b, s, meshes):
    """Scale one link: its shapes, and where its children attach."""
    for g in b.geoms:
        g.pos = np.asarray(g.pos) * s; g.size = np.asarray(g.size) * s
        ft = np.asarray(g.fromto)
        if np.all(np.isfinite(ft)):
            g.fromto = ft * s
        if g.meshname:
            meshes.setdefault(g.meshname, s)
    for j in b.joints:
        j.pos = np.asarray(j.pos) * s
    for t in b.sites:
        t.pos = np.asarray(t.pos) * s
    b.ipos = np.asarray(b.ipos) * s
    for c in b.bodies:
        c.pos = np.asarray(c.pos) * s


def _arm(cfg):
    """MjSpec of the arm with the hand, scaled, without actuators, keyframes or its own gripper."""
    fam = cfg["family"]; P = _plain(fam); sp = mujoco.MjSpec.from_file(str(MEN / ARMS[fam]["xml"]))
    for k in ("keys", "actuators", "sensors", "tendons", "equalities", "lights", "cameras"):
        for e in list(getattr(sp, k)):
            sp.delete(e)
    last = sp.body(P["last"])
    if not P["has_site"]:
        for k, g in enumerate(list(last.geoms)):
            if k in P["drop"]:
                sp.delete(g)
        gone = set()
        def names(b):
            gone.add(b.name); [names(c) for c in b.bodies]
        for c in list(last.bodies):
            names(c)
        for e in list(sp.excludes):
            if e.bodyname1 in gone or e.bodyname2 in gone:
                sp.delete(e)
        for c in list(last.bodies):
            sp.delete(c)
    root = sp.worldbody.first_body(); idx = {sp.joint(j).parent.name: i + 1 for i, j in enumerate(P["joints"])}; meshes = {}; pos = P["pos"]
    def walk(b, k):
        nonlocal pos
        k = idx.get(b.name, k); _scale_body(b, cfg["link"][k], meshes)
        if b.name == P["last"]:
            pos = pos * cfg["link"][k]
        for c in list(b.bodies):
            walk(c, k)
    walk(root, 0)
    for me in sp.meshes:
        me.scale = np.asarray(me.scale) * meshes.get(me.name, 1.)
    first = sp.joint(P["joints"][0]).parent                       # base and first link always touch (MuJoCo skips this for other neighbours)
    if not any({e.bodyname1, e.bodyname2} == {first.parent.name, first.name} for e in sp.excludes):
        sp.add_exclude(bodyname1=first.parent.name, bodyname2=first.name)
    quat = np.zeros(4); mujoco.mju_mat2Quat(quat, P["R"].ravel())
    g = last.add_body(name="gripper", pos=pos, quat=quat); op, fl = cfg["opening"], cfg["finger_len"]; col = [.2, .2, .2, 1]
    g.add_geom(name="palm", type=mujoco.mjtGeom.mjGEOM_BOX, size=[.03, op / 2 + .016, PALM / 2], pos=[0, 0, PALM / 2], rgba=col)
    for sgn, nm in ((1, "finger_l"), (-1, "finger_r")):
        g.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_BOX, size=[.01, .008, fl / 2], pos=[0, sgn * (op / 2 + .008), PALM + fl / 2], rgba=col)
    g.add_site(name="tcp", pos=[0, 0, PALM + fl - .01], size=[.005] * 3)
    return sp, root


def attach(scene_xml, cfg):
    """Put the robot (prefix r_) into a scene at cfg['base_pos'] / cfg['base_yaw']; scene joints stay first in qpos."""
    P = _plain(cfg["family"]); spec = mujoco.MjSpec.from_string(scene_xml) if isinstance(scene_xml, str) else scene_xml
    arm, root = _arm(cfg); yaw = cfg["base_yaw"]; root.pos = [0, 0, float(np.asarray(root.pos)[2])]
    f = spec.worldbody.add_frame(pos=cfg["base_pos"], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]); f.attach_body(root, "r_", "")
    m = spec.compile(); m.geom_rgba[:, 3] = 1                                            # mj_ray skips transparent geoms
    J = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "r_" + j) for j in P["joints"]]); home = P["home"].copy()
    lim = m.jnt_limited[J].astype(bool); rg = np.where(lim[:, None], m.jnt_range[J], [-np.pi, np.pi]); rg = np.clip(rg, -np.pi * 2, np.pi * 2)
    f = np.asarray(cfg["lim"]); home = np.clip(home, rg[:, 0] + .01, rg[:, 1] - .01)
    rg = np.stack([home + (rg[:, 0] - home) * f[:, 0], home + (rg[:, 1] - home) * f[:, 1]], 1)
    tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "r_tcp"); rootid = m.body_rootid[m.site_bodyid[tcp]]
    isr = m.body_rootid[m.geom_bodyid] == rootid; base = {rootid}                        # fixed parts (base, pedestal): not checked
    for b in range(m.nbody):
        if m.body_rootid[b] == rootid and m.body_weldid[b] == m.body_weldid[rootid]:
            base.add(b)
    b, reach, first = m.site_bodyid[tcp], float(np.linalg.norm(m.site_pos[tcp])), m.jnt_bodyid[J[0]]
    while b != first:
        reach += float(np.linalg.norm(m.body_pos[b])); b = m.body_parentid[b]
    return m, dict(jids=J, qadr=m.jnt_qposadr[J], dadr=m.jnt_dofadr[J], range=rg, limited=np.ones(len(J), bool), tcp=tcp, root=rootid,
                   robot_geom=isr, check_geom=isr & ~np.isin(m.geom_bodyid, list(base)), shoulder_body=first, reach=reach, home=home, dof=len(J))


def describe(m, info, cfg):
    """Network input, in the base frame (z up, x = the way the robot faces), arm in its starting pose:
    joints (n, 9): position 3, axis 3, lower and upper limit relative to the start, link thickness;
    hand (11): finger-tip position 3, approach direction 3, closing direction 3, opening, finger length."""
    d = mujoco.MjData(m); d.qpos[info["qadr"]] = info["home"]; mujoco.mj_kinematics(m, d)
    y = cfg["base_yaw"]; R = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]]); p0 = np.asarray(cfg["base_pos"])
    P = [d.xanchor[j].copy() for j in info["jids"]]; tip, T = d.site_xpos[info["tcp"]].copy(), d.site_xmat[info["tcp"]].reshape(3, 3).copy(); out = []
    for i, j in enumerate(info["jids"]):
        b = m.jnt_bodyid[j]; V = []
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                h = m.geom_dataid[g]; V.append(d.geom_xpos[g] + m.mesh_vert[m.mesh_vertadr[h]:m.mesh_vertadr[h] + m.mesh_vertnum[h]] @ d.geom_xmat[g].reshape(3, 3).T)
            else:
                V.append(d.geom_xpos[g] + m.geom_size[g][0] * np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]) @ d.geom_xmat[g].reshape(3, 3).T)
        a = P[i]; e = P[i + 1] if i + 1 < len(P) else tip; rad = .04
        if V:
            V = np.concatenate(V); u = e - a; t = np.clip((V - a) @ u / max(u @ u, 1e-9), 0, 1); rad = float(np.percentile(np.linalg.norm(V - a - t[:, None] * u, axis=1), 80))
        out.append([*(R.T @ (a - p0)), *(R.T @ d.xaxis[j]), *(info["range"][i] - info["home"][i]), rad])
    return dict(joints=np.round(out, 4).tolist(), hand=np.round([*(R.T @ (tip - p0)), *(R.T @ T[:, 2]), *(R.T @ T[:, 1]), cfg["opening"], cfg["finger_len"]], 4).tolist())


def sample_ok(rng, fam, real, tries=12):
    """sample_cfg, but never a robot that hits itself in its starting pose (that can happen with unlucky link scales)."""
    for k in range(tries):
        cfg = sample_cfg(rng, fam, real or k == tries - 1); m, info = attach(EMPTY, dict(cfg, base_pos=[0, 0, .5], base_yaw=0.))
        if not self_hits(m, mujoco.MjData(m), info, info["home"]):
            break
    return cfg


EMPTY = '<mujoco><compiler angle="radian"/><visual><global offwidth="320" offheight="320"/></visual><asset><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="8" height="8"/></asset><worldbody><light pos="1 -1 3" dir="-.3 .3 -1" diffuse=".9 .9 .9"/><geom type="plane" size="3 3 .1" rgba=".9 .9 .9 1" contype="0" conaffinity="0"/></worldbody></mujoco>'


def self_hits(m, d, info, q):
    d.qpos[info["qadr"]] = q; mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d); g = d.contact.geom[:d.ncon]
    b = d.contact.dist[:d.ncon] < -.001
    return {tuple(sorted((name(m, 1, m.geom_bodyid[x]), name(m, 1, m.geom_bodyid[y])))) for (x, y), k in zip(g, b) if k and info["robot_geom"][x] and info["robot_geom"][y]}


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(0); rows = []
    for fam in ARMS:
        row = []
        for real in (True, False, False):
            cfg = sample_ok(rng, fam, real); cfg.update(base_pos=[0, 0, .3], base_yaw=0.)
            m, info = attach(EMPTY, cfg); d = mujoco.MjData(m); h = self_hits(m, d, info, info["home"])
            Q = rng.uniform(info["range"][:, 0], info["range"][:, 1], (4000, info["dof"])); sh = None; far = 0; bad = 0
            for k, q in enumerate(Q):
                d.qpos[info["qadr"]] = q; mujoco.mj_kinematics(m, d); far = max(far, np.linalg.norm(d.site_xpos[info["tcp"]] - d.xpos[info["shoulder_body"]]))
                bad += bool(self_hits(m, d, info, q)) if k < 300 else 0
            r = mujoco.Renderer(m, 320, 320); d.qpos[info["qadr"]] = info["home"]; mujoco.mj_forward(m, d); c = mujoco.MjvCamera(); c.lookat[:] = [.15, 0, .55]; c.distance, c.azimuth, c.elevation = 2.4, 130, -15
            r.update_scene(d, c); im = Image.fromarray(r.render().copy()); r.close(); ImageDraw.Draw(im).text((6, 6), f"{fam} {'real' if real else 'random'}", fill=(200, 0, 0)); row.append(np.array(im))
            if real or h:
                D = describe(m, info, cfg); print(f"{fam:8s}{'real' if real else 'rand':5s} joints {info['dof']} reach to finger tips {far:.2f} m, hits itself at start {h or 'no'}, in random poses {bad / 3:.0f} %  hand tip {D['hand'][:3]} approach {D['hand'][3:6]}")
        rows.append(np.concatenate(row, 1))
    n = -(-len(rows) // 3); rows += [np.full_like(rows[0], 255)] * (3 * n - len(rows))
    (M / "figures").mkdir(exist_ok=True); Image.fromarray(np.concatenate([np.concatenate(rows[k * n:(k + 1) * n], 0) for k in range(3)], 1)).save(M / "figures/reach_robots.png")

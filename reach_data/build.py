"""Data for the robot access ("can this arm get to it?") network. Everything goes to data/reach_v1/. Resumable.

    python -m reach_data.build build            # scenes + images (and where the robots will stand)
    python -m reach_data.build label            # IK + motion planning: which objects can each robot reach?
    python -m reach_data.build force            # true forces (val + test first; --splits train for the rest)
    python -m reach_data.build report           # tables of what is there so far
    ... --limit 5        only the first 5 % of the scenes (the order mixes levels and splits)

Scenes    1,000 low (open table + floor) / medium (crowded table at a wall) / high (shelves); per level seeds 0-799 train,
          800-899 val, 900-999 test. Train and val use only objects and furniture of the training split. Test scenes draw
          half of the objects, and every second piece of furniture, from the held-out split.
Spots     4 per train / val scene, 2 per test scene; the base stands on a pedestal (free column down to the floor) or on
          the table top. One camera above each spot + 4 others.
Robots    train / val: 2 different training arms per spot (3 of 4 randomized); test: the 3 held-out arms + 6 training arms, all
          real. Every robot goes with every view of its scene, because whether it can reach does not depend on the camera.
Labels    data/reach_v1/<level>/label_<seed>_<spot>.json, per robot and visible object: "yes", "no pose", "no path" or "far"
          (further than the arm can stretch). A "no" is attacked again by a second, random search and turned into a
          "yes" if that finds a way ("re": true). The hand must get to a SIDE of the object. Payload plays no role here.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MUJOCO_GL", "egl")
import argparse, json, re, shutil, sys, time, traceback, warnings
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
import numpy as np

M = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(M)]
sys.dont_write_bytecode = True
import mujoco
import force_data.physics as PH                          # the main repo's modules first, so access_check picks them up too
import reach_data.arm_models, reach_data.ik                          # noqa: F401,E401
import reach_data.label as AC
import reach_data.level_check as LC
import reach_data.robots as RR
from reach_data.ik import IK, ObjExtent

OUT = M / "data/reach_v1"
LEVELS = LC.LEVELS
SPLITS = dict(train=range(0, 800), val=range(800, 900), test=range(900, 1000))
MIN_PX = 20                                                  # an object counts as visible with this many pixels in a view
MAX_NEAR = 5                                                 # objects within reach that get labeled per robot (random subset)
RECHECK_S, RECHECK_N = 8., 3
KEEP_GB = 5.                                                 # stop before the disk has less than this
split_of = lambda seed: next(k for k, r in SPLITS.items() if seed in r)
Z = np.array([0, 0, 1.])


def order():
    """(level, seed) so that any prefix has all levels and about 80 / 10 / 10 % train / val / test."""
    for i in range(100):
        for s in [*range(8 * i, 8 * i + 8), 800 + i, 900 + i]:
            for lv in LEVELS:
                yield lv, s


def scene_path(lv, seed):
    return OUT / lv / f"scene_{seed:07d}.npz"


# ------------------------------------------------------------------------------------------------ scenes
_pool = {}


def pools(level, split, seed):
    from asset_curation.library import ABO_SHELF_INDEX
    from force_data import rooms as RM
    from force_data.surfaces import surfaces
    if not _pool:
        new = [a for a in json.loads(ABO_SHELF_INDEX.read_text()) if a["id"] not in CLOSED]
        for s in ("train", "test"):
            P = RM._pools(s, "v4")
            _pool[s] = dict(low=[a for a in P["main"] if max(L["area"] for L in surfaces(a)) >= .3],
                            high=[a for a in P["main"] + P["other"] if a["name"] in LC.SHELVES] + [a for a in new if a["split"] == s],
                            hh=P["hilo"] + P["textured"], w=np.array([1.] * len(P["hilo"]) + [2.] * len(P["textured"])))
    held = split == "test"
    piece = _pool["test" if held and seed % 2 else "train"]["high" if level == "high" else "low"]

    def draw(rng):
        p = _pool["test" if held and rng.random() < .5 else "train"]
        return p["hh"][int(rng.choice(len(p["hh"]), p=p["w"] / p["w"].sum()))]
    return piece, draw


# left out: doors hide the objects (first 3), and the test twin of training shelf B07V38TBKP in another color
CLOSED = {"B072ZNBWM7", "B084QWW4LR", "B074KMW499", "B07V24ZSFH"}


def find_spots(m, d, sp, bids, level, n, rng):
    """Places for a robot base: on a pedestal with a free column (24 cm wide) down to the floor, or on the table top."""
    g = np.zeros(1, np.int32); half = LC.ROOM / 2; out = []
    hh = [i for i, o in enumerate(sp["objects"]) if o["role"] == "household"]; furn = int(bids[0])
    ring = [(0, 0)] + [(r * np.cos(a), r * np.sin(a)) for r in (.06, .12) for a in np.arange(8) * np.pi / 4]
    for k in range(3000):
        if len(out) == n:
            break
        o = d.xpos[bids[hh[int(rng.integers(len(hh)))]]]; r, th = rng.uniform(.25, .95), rng.uniform(0, 2 * np.pi)
        x, y = o[0] + r * np.cos(th), o[1] + r * np.sin(th)
        if max(abs(x), abs(y)) > half - .18 or any(np.hypot(x - s["pos"][0], y - s["pos"][1]) < .25 for s in out):
            continue
        hit = []
        for dx, dy in ring:
            h = mujoco.mj_ray(m, d, np.array([x + dx, y + dy, 2.3]), -Z, None, 1, -1, g); hit.append((2.3 - h, int(m.geom_bodyid[g[0]]) if h >= 0 else -1))
        zs = np.array([h[0] for h in hit])
        if all(b == 0 for _, b in hit) and np.abs(zs).max() < .01:
            z, kind = float(rng.uniform(.35, 1.)), "pedestal"
        elif level != "high" and all(b == furn for _, b in hit) and np.ptp(zs) < .01 and sum(s["kind"] == "table" for s in out) < n // 2:
            z, kind = float(zs.mean()), "table"
        else:
            continue
        out.append(dict(pos=[float(x), float(y), z], kind=kind, yaw=float(np.arctan2(o[1] - y, o[0] - x) + rng.uniform(-.3, .3)), look=[float(v) for v in o]))
    return out


def look_at(pos, tgt):
    f = np.asarray(tgt) - pos; f /= np.linalg.norm(f); x = np.cross(f, Z); x /= np.linalg.norm(x)
    return np.stack([x, np.cross(x, f), -f], 1)


def spot_camera(s, rng):
    """Above and a little behind the base, looking at the area in front of the robot."""
    b, f = np.array(s["pos"]), np.array([np.cos(s["yaw"]), np.sin(s["yaw"]), 0]); lim = LC.ROOM / 2 - .08
    p = b - f * rng.uniform(0., .2) + np.cross(Z, f) * rng.uniform(-.12, .12); p[2] = min(2.2, b[2] + rng.uniform(.45, .8)); p[:2] = np.clip(p[:2], -lim, lim)
    t = np.array(s["look"]) + rng.uniform(-.08, .08, 3)
    if np.linalg.norm((t - p)[:2]) < .1:
        t = p + f * .3 - Z * .4
    return p, look_at(p, t)


def build(a):
    level, seed = a; path = scene_path(level, seed)
    try:
        from force_data.rooms import Room3Config, build_room3_mjcf
        split = split_of(seed); sp = None; cfg = Room3Config.v4()
        for t in range(6):
            piece, draw = pools(level, split, seed); sp = LC.make_spec(level, seed + 10000 * t, piece, draw, cfg)
            if sp is None:
                continue
            ns = 2 if split == "test" else 4; sp["seed"] = seed; sp["split"] = split; sp["cameras"] = [sp["cameras"][0]] * ns + sp["cameras"]
            xml = build_room3_mjcf(sp); m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); n = len(sp["objects"])
            bids, free = PH.free_object_bodies(m, n); PH.settle(m, d, PH.LabelConfig(settle_s=1.5, settle_max_extra=3), bids[free])
            al = m.geom_rgba[:, 3].copy(); m.geom_rgba[:, 3] = 1                                  # mj_ray skips transparent geoms
            rng = np.random.default_rng([seed, LEVELS.index(level), t, 99]); S = find_spots(m, d, sp, bids, level, ns, rng)
            if len(S) < ns:
                sp = None; continue
            sides = np.array([LC.open_sides(m, d, i, bids[i], sp["yaw"]) if o["role"] == "household" else -1 for i, o in enumerate(sp["objects"])])
            m.geom_rgba[:, 3] = al
            break
        if sp is None:
            return level, seed, "no valid layout"
        for c, s in enumerate(S):                                                        # cameras above the robots
            p, R = spot_camera(s, rng); q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel()); m.cam_pos[c], m.cam_quat[c], m.cam_fovy[c] = p, q, 65.
            sp["cameras"][c] = dict(pos=p.tolist(), xaxis=R[:, 0].tolist(), yaxis=R[:, 1].tolist(), fovy=65.)
        mujoco.mj_forward(m, d); xml = build_room3_mjcf(sp)
        moved = np.linalg.norm(d.xpos[bids] - np.array([o["pos"] for o in sp["objects"]]), axis=1) > .05
        g2i = np.zeros(m.ngeom, np.int16); b2i = {int(b): i + 1 for i, b in enumerate(bids)}
        for g in range(m.ngeom):
            g2i[g] = b2i.get(int(m.geom_bodyid[g]), 0)
        r = mujoco.Renderer(m, height=256, width=256); V = [PH.render_view(r, m, d, f"cam{c}", g2i) for c in range(len(sp["cameras"]))]; r.close()
        KT = [PH.camera_matrices(m, d, f"cam{c}", 256, 256) for c in range(len(V))]
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, rgb=np.stack([v[0] for v in V]), depth=np.stack([v[1] for v in V]).astype(np.float16), inst=np.stack([v[2] for v in V]),
                            K=np.stack([k for k, _ in KT]).astype(np.float32), T_wc=np.stack([t for _, t in KT]).astype(np.float32),
                            obj_mass=m.body_mass[bids].astype(np.float32), obj_is_free=free, obj_rest_pos=d.xipos[bids].astype(np.float32), obj_moved=moved,
                            obj_open_sides=sides.astype(np.int8), obj_role=np.array([o["role"] for o in sp["objects"]]), obj_asset=np.array([o["asset"] for o in sp["objects"]]),
                            qpos=d.qpos, spots_json=json.dumps(S), spec_json=json.dumps(sp), xml=xml)
        tmp.rename(path)
        return level, seed, "ok"
    except Exception:
        return level, seed, traceback.format_exc()[-1200:]


# ------------------------------------------------------------------------------------------------ reachability
def set_hand(m, closed):
    """Open or closed fingers, for a hand of any width (access_check's version assumes 8 cm)."""
    g = lambda s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "r_" + s); op = 2 * (m.geom_size[g("palm")][1] - .016)
    for nm, s in (("finger_l", 1), ("finger_r", -1)):
        m.geom_pos[g(nm), 1] = s * (.008 if closed else op / 2 + .008)


AC.set_hand = set_hand


class FastIK(IK):
    """IK on a model of the robot alone (the objects only slow it down); collisions on the full scene."""
    def __init__(self, m, info, q0, rng, cfg):
        super().__init__(m, info, q0, rng); mr, ir = RR.attach(RR.EMPTY, cfg); self.alone = IK(mr, ir, np.zeros(mr.nq), rng)

    def solve(self, p, R, restart, **kw):
        return self.alone.solve(p, R, restart, **kw)

    def stretch(self, n=4000):
        """Largest distance from the shoulder to the finger tips in random poses."""
        a = self.alone; s = a.shoulder_pos()
        return max(np.linalg.norm(a.tcp_pose(q)[0] - s) for q in a.rng.uniform(a.lo, a.hi, (n, len(a.lo))))


def robots_for(split, level, seed, spot):
    rng = np.random.default_rng([seed, LEVELS.index(level), 0 if split == "test" else spot, 55])
    if split == "test":                                                               # the same 9 at both spots
        return [(f, True) for f in [*RR.HELD_OUT, *rng.choice(RR.TRAIN, 6, replace=False)]]
    return [(str(f), bool(rng.random() < .25)) for f in rng.choice(RR.TRAIN, 2, replace=False)]


def label(a):
    level, seed, spot, stop = a; out = OUT / level / f"label_{seed:07d}_{spot}.json"
    if out.exists() or time.time() > stop:
        return None
    try:
        z = np.load(scene_path(level, seed)); sp = json.loads(str(z["spec_json"])); S = json.loads(str(z["spots_json"]))[spot]; split = sp["split"]
        xml = re.sub(r"<compiler ", '<compiler discardvisual="true" ', PH.portable_xml(str(z["xml"])), count=1); qpos = z["qpos"]
        px = np.stack([np.bincount(v[v > 0].ravel().astype(int), minlength=len(sp["objects"]) + 1)[1:] for v in z["inst"]])
        vis = np.flatnonzero(z["obj_is_free"] & ~z["obj_moved"] & (px >= MIN_PX).any(0)); robots = []
        for r, (fam, real) in enumerate(robots_for(split, level, seed, spot)):
            t0 = time.time(); rng = np.random.default_rng([seed, LEVELS.index(level), spot, r, 7]); cfg = RR.sample_ok(rng, fam, real); hit = True
            for dy in (0, .5, -.5, 1., -1., 1.8, -1.8, 3.1):                           # turn the base if the starting pose is blocked
                cfg.update(base_pos=S["pos"], base_yaw=S["yaw"] + dy); m, info = RR.attach(xml, cfg); AC.only_robot_collisions(m, info["robot_geom"])
                q0 = np.zeros(m.nq); q0[:len(qpos)] = qpos; ik = FastIK(m, info, q0, rng, cfg); pl = AC.Planner(ik, rng); home = info["home"].copy()
                set_hand(m, False)
                if not pl.bad(home):
                    hit = False; break
            if hit:
                robots.append(dict(cfg=cfg, skip="starting pose blocked")); continue
            far = ik.stretch(); sh = ik.shoulder_pos().copy(); ik.tcp_pose(home); near, rows, keep = [], [], {}; base = np.array(S["pos"])
            for i in vis:
                ob = ObjExtent(m, ik.d, i); dist = float(np.linalg.norm(ob.V - sh, axis=1).min())
                if dist > far * 1.03 + .02:
                    rows.append(dict(i=int(i), dist=round(dist, 3), st="far", re=None))
                else:
                    near.append((i, ob, dist))
            for k in rng.permutation(len(near))[:MAX_NEAR]:
                i, ob, dist = near[k]; ik.tcp_pose(home); st, rd, goals = AC.label(ik, pl, ob, base, home)
                row = dict(i=int(i), dist=round(dist, 3), st=st, re=None); rows.append(row); keep[int(i)] = (ob, goals, row)
            no = [v for v in keep.values() if v[2]["st"] != "yes"]
            for k in rng.permutation(len(no))[:RECHECK_N]:
                ob, goals, row = no[k]; ik.tcp_pose(home); row["re"] = bool(AC.recheck(ik, pl, row["i"], ob, goals, home, rng, RECHECK_S))
                if row["re"]:
                    row["first"], row["st"] = row["st"], "yes"
            set_hand(m, False)
            robots.append(dict(cfg=cfg, real=real, far=round(float(far), 3), shoulder=np.round(sh, 4).tolist(), desc=RR.describe(ik.alone.m, ik.alone.info, cfg),
                               n_near=len(near), rows=rows, s=round(time.time() - t0, 1)))
        tmp = out.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(json.dumps(dict(level=level, seed=seed, spot=spot, split=split, robots=robots))); tmp.rename(out)
        return level, seed, "ok"
    except Exception:
        return level, seed, traceback.format_exc()[-1200:]


# ------------------------------------------------------------------------------------------------ forces
def force(a):
    """True force per object, with the settings of room_v4, from the saved resting positions."""
    level, seed, stop = a; out = OUT / level / f"force_{seed:07d}.npz"
    if out.exists() or time.time() > stop:
        return None
    try:
        z = np.load(scene_path(level, seed)); sp = json.loads(str(z["spec_json"])); m = mujoco.MjModel.from_xml_string(PH.portable_xml(str(z["xml"]))); d = mujoco.MjData(m)
        d.qpos[:] = z["qpos"]; mujoco.mj_forward(m, d); bids, free = PH.free_object_bodies(m, len(sp["objects"]))
        c = PH.LabelConfig(obj_mode="bisect", motion_tags=True, baseline_relative=True, creep_noslip=10); hi, lo, _ = PH.object_force_bisect(m, d, bids, free, c)
        mu = np.array([o["friction"] for o in sp["objects"]], float); t = PH.object_motion(m, d, bids, free, hi, mu, c); redo = t["creep"] & free
        if redo.any():
            m.opt.noslip_iterations = c.creep_noslip; h2, l2, _ = PH.object_force_bisect(m, d, bids, redo, c); hi[redo], lo[redo] = h2[redo], l2[redo]
        tmp = out.with_suffix(f".{os.getpid()}.tmp.npz"); np.savez_compressed(tmp, obj_fmin=hi, obj_fmin_lo=lo, obj_motion=t["motion"], obj_creep=redo); tmp.rename(out)
        return level, seed, "ok"
    except Exception:
        return level, seed, traceback.format_exc()[-1200:]


# ------------------------------------------------------------------------------------------------ running
def quiet():
    warnings.filterwarnings("ignore"); f = os.open(os.devnull, os.O_WRONLY); os.dup2(f, 1); os.dup2(f, 2)
    os.chdir(os.environ["REACH_TMP"])                         # MuJoCo writes its warnings to MUJOCO_LOG.TXT in the current folder


def run(fn, jobs, workers, gb, stop, what):
    """Run the jobs in a pool that survives killed workers; prints progress every minute."""
    from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
    from concurrent.futures.process import BrokenProcessPool
    n = AC.fit_workers(workers, gb); t0 = last = time.time(); ok = bad = 0; errs = []; todo = list(reversed(jobs)); crashes = defaultdict(int)
    print(f"[{time.strftime('%H:%M')}] {what}: {len(jobs)} jobs, {n} workers", flush=True)
    while todo and time.time() < stop:
        pend = {}
        try:
            with ProcessPoolExecutor(n, mp_context=get_context("spawn"), initializer=quiet, max_tasks_per_child=40) as ex:
                while (todo or pend) and not (time.time() >= stop and not pend):
                    while todo and len(pend) < n + 4 and time.time() < stop:
                        if shutil.disk_usage(OUT).free < KEEP_GB * 1e9:
                            print("  STOPPED: the disk is almost full", flush=True); todo = []; break
                        j = todo.pop(); pend[ex.submit(fn, j)] = j
                    done, _ = wait(pend, timeout=5, return_when=FIRST_COMPLETED)
                    for f in done:
                        r = f.result(); pend.pop(f)
                        if r is not None and r[2] == "ok":
                            ok += 1
                        elif r is not None:
                            bad += 1; errs.append(r)
                            if len(errs) <= 3 and r[2] != "no valid layout":
                                print(f"  error in {r[0]} {r[1]}: {r[2]}", flush=True)
                    if time.time() - last > 60:
                        last = time.time(); dt = (last - t0) / 60; left = dt / max(ok, 1) * (len(todo) + len(pend))
                        print(f"  [{time.strftime('%H:%M')}] {ok}/{len(jobs)} done, {bad} failed, about {left / 60:.1f} h left, {shutil.disk_usage(OUT).free / 1e9:.0f} GB free", flush=True)
        except BrokenProcessPool:
            lost = list(pend.values()); n = max(2, n - 3)
            for j in lost:
                crashes[j[:3]] += 1
            todo += [j for j in lost if crashes[j[:3]] < 3]
            print(f"  a worker was killed (memory?): going on with {n} workers", flush=True)
    print(f"[{time.strftime('%H:%M')}] {what}: {ok} done, {bad} failed, {(time.time() - t0) / 60:.0f} min", flush=True)


def report():
    L = []
    for lv in LEVELS:
        n = {s: sum(scene_path(lv, k).exists() for k in r) for s, r in SPLITS.items()}; f = len(list((OUT / lv).glob("force_*.npz")))
        print(f"{lv:7s} scenes {n}, with forces {f}")
        for p in (OUT / lv).glob("label_*.json"):
            L.append(json.loads(p.read_text()))
    if not L:
        return
    R = [(q, r) for q in L for r in q["robots"]]; ok = [(q, r) for q, r in R if "skip" not in r]
    print(f"\n{len(ok)} robot placements labeled ({len(R) - len(ok)} skipped: starting pose blocked), {sum(len(r['rows']) for _, r in ok)} robot-object pairs")
    def line(nm, sel):
        T = [(q["seed"], x) for q, r in ok if sel(q, r) for x in r["rows"]]; N = [x for _, x in T if x["st"] != "far"]
        if N:
            no = [x for x in N if x["st"] != "yes"]; c = [x for x in N if x["re"] is not None]
            print(f"{nm:26s}{sum(sel(q, r) for q, r in ok):8d}{100 * (len(T) - len(N)) / len(T):9.0f} %{len(N):10d}{100 * len(no) / len(N):11.1f} %{100 * sum(x['st'] == 'no path' for x in N) / len(N):10.1f} %{100 * np.mean([x['re'] for x in c]) if c else float('nan'):13.0f} %")
    print(f"{'':26s}{'robots':>8s}{'too far':>11s}{'in reach':>10s}{'blocked':>13s}{'no path':>12s}{'no -> yes':>15s}\n(in reach = close enough for the arm; blocked = of those, can't get to a side; no -> yes = first answer changed by the second search)")
    for s in SPLITS:
        for lv in LEVELS:
            line(f"{s} {lv}", lambda q, r: q["split"] == s and q["level"] == lv)
    for f in RR.ARMS:
        line(("held out " if f in RR.HELD_OUT else "") + f, lambda q, r: r["cfg"]["family"] == f)


def pictures(n=8):
    from PIL import Image
    for lv in LEVELS:
        F = [scene_path(lv, s) for l, s in order() if l == lv and scene_path(lv, s).exists()][:n * 3]
        if F:
            ims = [np.load(f)["rgb"][k % 3 if k % 3 < 2 else -1] for k, f in enumerate(F)]; ims += [ims[0] * 0] * (-len(ims) % n)
            Image.fromarray(np.concatenate([np.concatenate(ims[i:i + n], 1) for i in range(0, len(ims), n)], 0)).save(OUT / f"pictures_{lv}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=("build", "label", "force", "report"))
    ap.add_argument("--limit", type=float, default=100, help="percent of the scenes"); ap.add_argument("--hours", type=float, default=99, help="start nothing new after this long")
    ap.add_argument("--workers", type=int, default=28); ap.add_argument("--splits", default="val,test", help="force: which splits")
    a = ap.parse_args(); os.nice(5); stop = time.time() + 3600 * a.hours; J = list(order()); J = J[:max(3, int(len(J) * a.limit / 100))]
    for lv in LEVELS:
        (OUT / lv).mkdir(parents=True, exist_ok=True)
    if a.stage != "report":
        for f in OUT.glob("*/*.tmp*"):
            f.unlink()
    import tempfile
    os.environ["REACH_TMP"] = tempfile.mkdtemp(prefix="reach_")
    if a.stage == "build":
        run(build, [j for j in J if not scene_path(*j).exists()], a.workers, 1.7, stop, "building scenes"); pictures()
    elif a.stage == "label":
        have = [j for j in J if scene_path(*j).exists()]
        run(label, [(lv, s, k, stop) for lv, s in have for k in range(2 if split_of(s) == "test" else 4) if not (OUT / lv / f"label_{s:07d}_{k}.json").exists()], a.workers, 1.6, stop, "reachability")
    elif a.stage == "force":
        want = a.splits.split(","); run(force, [(lv, s, stop) for lv, s in J if split_of(s) in want and scene_path(lv, s).exists() and not (OUT / lv / f"force_{s:07d}.npz").exists()], a.workers, 1.5, stop, f"forces ({a.splits})")
    shutil.rmtree(os.environ["REACH_TMP"], ignore_errors=True); report()

"""How often are "close enough + light enough" masks wrong, and can we trust our "can't reach" labels?

    python -m reach_data.label                 # about 20 minutes
    python -m reach_data.label --minutes 5

Places a Panda / UR5e at random free spots in the 200 test rooms. For every household object that is visible in some
view, within reach and light enough (= what the two masks call "yes"):
A pose only counts if the hand is beside the object, 1.5 cm from one of its SIDES (any side), because the force label is a
horizontal push. The arm may come down from above, but touching only the top does not count.
The fingers may be closed or open; one that works is enough.
  label  IK from a fixed list of hand poses (+ 4 wider rounds), then RRT-Connect from the home pose
  recheck every "no" (max 3 per placement) is attacked again by a different search: random contact points and hand angles
  control the same recheck on "hard yes" objects (the ones the label search only found in its wider rounds), to see how
          good the recheck is at finding hard objects. Wrong-"no" rate is corrected by that power.
Collisions: arm vs room, arm vs objects, arm vs itself. 95 % intervals resample whole rooms.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, json, pickle, re, sys, time, traceback, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np

M = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M))
sys.dont_write_bytecode = True
import mujoco
import reach_data.arm_models as LR
LR.MEN = M / "assets/mujoco_menagerie"
from reach_data.ik import IK, ObjExtent, frame_from

DATA = M / "data/room_v3"                                # collect(data=...) changes it in the worker processes
Z = np.array([0, 0, 1.0])
PAYLOAD = dict(panda=3.0, ur5e=5.0)                       # kg, rated
KIN = json.loads((Path(__file__).with_name("robot_kinematics.json")).read_text())


def poses_short(ob, base):
    a = ob.c - base; a[2] = 0; a /= np.linalg.norm(a) + 1e-9
    for yaw in np.deg2rad([0, 45, -45, 90, -90]):
        c, s = np.cos(yaw), np.sin(yaw)
        b = np.array([c * a[0] - s * a[1], s * a[0] + c * a[1], 0]); face = ob.c - ob.he(b) * b
        for p in np.deg2rad([0, 30, 60]):
            yield face - .015 * b, frame_from(np.cos(p) * b - np.sin(p) * Z, np.cross(Z, b))


def poses_wide(ob, base):
    a = ob.c - base; a[2] = 0; a /= np.linalg.norm(a) + 1e-9; hz = ob.he(Z)
    for yaw in np.linspace(0, 2 * np.pi, 17)[:-1]:
        c, s = np.cos(yaw), np.sin(yaw); b = np.array([c * a[0] - s * a[1], s * a[0] + c * a[1], 0])
        for dz in (0, .5, -.5):
            face = ob.c - ob.he(b) * b + Z * dz * hz
            for p in np.deg2rad([0, 20, 40, 60, 85]):
                yield face - .015 * b, frame_from(np.cos(p) * b - np.sin(p) * Z, np.cross(Z, b))


FAST = True
MAX_OBJ = 4


def only_robot_collisions(m, rg):
    """Skip object-object and object-room pairs: only contacts that involve the robot are ever read, and in a cluttered
    room the others are nearly all of the work. Visual geoms (0/0) stay off."""
    on = (m.geom_contype > 0) | (m.geom_conaffinity > 0)
    m.geom_contype[on & ~rg], m.geom_conaffinity[on & ~rg] = 2, 4
    m.geom_contype[on & rg], m.geom_conaffinity[on & rg] = 4, 4


class Planner:
    """RRT-Connect in joint space; edges checked every 0.05 rad."""
    def __init__(self, ik, rng):
        self.ik, self.rng = ik, rng

    def bad(self, q):
        if self.ik.collides(q):
            return True
        d, rg = self.ik.d, self.ik.info["robot_geom"]
        g = d.contact.geom[:d.ncon]
        return bool(((d.contact.dist[:d.ncon] < -.001) & rg[g[:, 0]] & rg[g[:, 1]]).any()) if d.ncon else False

    def edge(self, a, b):
        n = max(1, int(np.ceil(np.abs(b - a).max() / .05)))
        return not any(self.bad(a + (b - a) * k / n) for k in range(1, n + 1))

    def extend(self, tree, x):
        A = np.array(tree); n = A[np.argmin(((A - x) ** 2).sum(1))]; v = x - n; L = np.abs(v).max()
        if L < 1e-9:
            return x
        q = x.copy() if L <= .4 else n + v * .4 / L
        if not self.edge(n, q):
            return None
        tree.append(q)
        return q

    def path(self, start, goals, tmax):
        t = time.time()
        if any(self.edge(start, g) for g in goals):
            return True
        T, a = [[start], list(goals)], 0
        while time.time() - t < tmax:
            new = self.extend(T[a], self.rng.uniform(self.ik.lo, self.ik.hi))
            while new is not None and time.time() - t < tmax:
                y = self.extend(T[1 - a], new)
                if y is None:
                    break
                if np.abs(y - new).max() < 1e-9:
                    return True
            a = 1 - a
        return False


def set_hand(m, closed):
    """Close or open the two fingers (the palm stays 11 cm wide)."""
    for nm, sgn in (("finger_l", 1), ("finger_r", -1)):
        m.geom_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "r_" + nm), 1] = sgn * (.008 if closed else .048)


def label(ik, pl, ob, base, home):
    """(status, round in which the first pose was found, {hand closed?: goals}). Each arm pose is tried with both hands."""
    G, first, extra = {True: [], False: []}, None, 0
    for r, (gen, rs) in enumerate([(poses_short, k) for k in range(3)] + [(poses_wide, k) for k in range(4)]):
        for p, R in gen(ob, base.copy()):
            if ik.out_of_reach(p):
                continue
            ik.tcp_pose(home); x, _ = ik.solve(p, R, rs)
            extra += first is not None
            for closed in (True, False) if x is not None else ():
                set_hand(ik.m, closed)
                if len(G[closed]) < 5 and not pl.bad(x):
                    G[closed].append(x); first = r if first is None else first
            if len(G[True]) >= 5 or extra >= 60:
                break
        if len(G[True]) >= 5 or extra >= 60:
            break
    G = {c: g for c, g in G.items() if g}
    for closed, goals in G.items():
        set_hand(ik.m, closed)
        if not pl.bad(home) and pl.path(home, goals, 8.):
            return "yes", first, G
    return ("no path" if G else "no pose"), -1, G


def recheck(ik, pl, i, ob, goals, home, rng, budget):
    """Independent search: random points on the object's sides, random approach and roll. True = reachable."""
    m, d = ik.m, ik.d
    t = time.time()
    for closed, gs in goals.items():
        set_hand(m, closed)
        if pl.path(home, gs, budget / 4):
            return True
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obj{i}")
    ik.tcp_pose(home); tri = []
    for k in range(m.body_geomadr[bid], m.body_geomadr[bid] + m.body_geomnum[bid]):
        if m.geom_dataid[k] < 0 or (m.geom_contype[k] == 0 and m.geom_conaffinity[k] == 0):
            continue
        h = m.geom_dataid[k]; v0, f0 = m.mesh_vertadr[h], m.mesh_faceadr[h]
        W = d.geom_xpos[k] + m.mesh_vert[v0:v0 + m.mesh_vertnum[h]] @ d.geom_xmat[k].reshape(3, 3).T
        tri.append(W[m.mesh_face[f0:f0 + m.mesh_facenum[h]]])
    mid = np.concatenate([np.repeat(t.mean((0, 1))[None], len(t), 0) for t in tri]); tri = np.concatenate(tri)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); ar = np.linalg.norm(nrm, axis=1)
    nrm /= ar[:, None] + 1e-12; nrm *= np.sign(((tri.mean(1) - mid) * nrm).sum(1))[:, None]                # outward
    side = (np.abs(nrm[:, 2]) < .5) & (ar > 1e-10)                                  # faces within 30 deg of vertical
    if not side.any():
        return False
    tri, nrm, ar = tri[side], nrm[side], ar[side]
    cum = np.cumsum(ar / ar.sum()); g = np.zeros(1, np.int32); more = {True: [], False: []}
    while time.time() - t < budget:
        j = min(np.searchsorted(cum, rng.random()), len(tri) - 1)
        q = rng.dirichlet(np.ones(3)) @ tri[j]; b = -nrm[j] * [1, 1, 0]; b /= np.linalg.norm(b)      # b: push direction
        at = rng.normal(size=3); at /= np.linalg.norm(at)
        if at[2] > .2 or at @ b < 0:
            continue
        p = q - .015 * b
        if ik.out_of_reach(p):
            continue
        ik.tcp_pose(home); h = mujoco.mj_ray(m, d, p, b, None, 1, -1, g)
        if h < 0 or h > .03 or m.geom_bodyid[g[0]] != bid:
            continue
        x, _ = ik.solve(p, frame_from(at, np.cross(at, rng.normal(size=3))), int(rng.random() > .3))
        for closed in (True, False) if x is not None else ():
            set_hand(m, closed)
            if not pl.bad(x):
                more[closed].append(x)
                if pl.path(home, more[closed][-3:], 3.):
                    return True
    return False


def run(args):
    seed, fam, k, stop, budget = args
    if time.time() > stop:
        return None
    try:
        return _run(seed, fam, k, budget)
    except Exception:
        return traceback.format_exc()


def _run(seed, fam, k, budget):
    z = np.load(DATA / f"scene_{seed:07d}.npz", allow_pickle=True)
    rng = np.random.default_rng([seed, k, fam == "ur5e", 7])
    xml = re.sub(r'file="[^"]*?/assets/', f'file="{M}/assets/', str(z["xml"]))
    xml = re.sub(r"<compiler ", '<compiler discardvisual="true" ', xml, count=1)         # collision shapes only: far less memory
    sp = json.loads(str(z["spec_json"]))
    qpos, pos, role = z["qpos"], z["obj_rest_pos"], z["obj_role"].astype(str)
    W, D = sp["room"]["w"] / 2, sp["room"]["d"] / 2
    force = z["obj_fmin"][:, :4].min(1); inst = z["inst"]
    px = np.stack([np.bincount(v[v > 0].ravel().astype(int), minlength=len(role) + 1)[1:len(role) + 1] for v in inst])
    house = np.flatnonzero((role == "household") & z["obj_is_free"] & ((px >= 20).any(0)))
    if not len(house):
        return dict(seed=seed, skip="no object")
    m0 = mujoco.MjModel.from_xml_string(xml); m0.geom_rgba[:, 3] = 1          # mj_ray skips transparent geoms
    d0 = mujoco.MjData(m0); d0.qpos[:] = qpos; mujoco.mj_forward(m0, d0)
    g = np.zeros(1, np.int32)
    for _ in range(40):
        o = pos[rng.choice(house)]; th = rng.uniform(0, 2 * np.pi); r = rng.uniform(.3, .9)
        b = np.array([o[0] + r * np.cos(th), o[1] + r * np.sin(th), rng.uniform(.4, 1.)])
        if abs(b[0]) > W - .15 or abs(b[1]) > D - .15:
            continue
        ok = True
        for dx, dy in ((0, 0), (.1, 0), (-.1, 0), (0, .1), (0, -.1)):
            h = mujoco.mj_ray(m0, d0, np.array([b[0] + dx, b[1] + dy, b[2] + .2]), -Z, None, 1, -1, g)
            ok &= h >= 0 and b[2] + .2 - h <= .02
        if not ok:
            continue
        m, info = LR.build_robot_scene(xml, dict(family=fam, scale=1., opening=.08, finger_len=.045,
                                                 base_pos=b.tolist(), base_yaw=float(np.arctan2(*(o - b)[[1, 0]]))))
        m.geom_rgba[:, 3] = 1                                   # mj_ray skips transparent geoms (the collision meshes)
        if FAST:
            only_robot_collisions(m, info["robot_geom"])
        q0 = np.zeros(m.nq); q0[:len(qpos)] = qpos
        ik = IK(m, info, q0, rng); pl = Planner(ik, rng); home = info["home"].copy()
        if not pl.bad(home):
            break
    else:
        return dict(seed=seed, skip="no free spot")
    sh = ik.shoulder_pos().copy(); reach = KIN[fam]["fk_max"]; rows = []; keep = {}; n_yes = 0
    for i in rng.permutation(house):
        ob = ObjExtent(m, ik.d, i)
        close = np.linalg.norm(ob.V - sh, axis=1).min() <= reach; light = force[i] <= PAYLOAD[fam] * 9.81
        st, rd = "masked", -1
        if close and light:
            n_yes += 1
            if n_yes > MAX_OBJ:                        # crowded room: a random subset, so one placement can't take minutes
                continue
            st, rd, goals = label(ik, pl, ob, b, home); keep[i] = (ob, goals)
            ik.tcp_pose(home)
        rows.append(dict(i=int(i), close=bool(close), light=bool(light), st=st, round=rd, re=None))
    no = [r for r in rows if r["st"].startswith("no")]; hard = [r for r in rows if r["st"] == "yes" and r["round"] >= 3]
    for grp, cap in ((no, 3), (hard, 2)):
        for j in rng.permutation(len(grp))[:cap]:
            r = grp[j]; ob, goals = keep[r["i"]]
            r["re"] = recheck(ik, pl, r["i"], ob, goals if grp is no else {}, home, rng, budget)
            ik.tcp_pose(home)
    return dict(seed=seed, fam=fam, rows=rows)


def stats(P):
    """Counts summed over placements; rechecks are weighted up to all "no" / "hard yes" of their placement."""
    c = np.zeros(8)
    for p in P:
        R = p["rows"]; A = [r for r in R if r["st"] != "masked"]
        no = [r for r in A if r["st"] != "yes"]; hy = [r for r in A if r["st"] == "yes" and r["round"] >= 3]
        rn = [r["re"] for r in no if r["re"] is not None]; rh = [r["re"] for r in hy if r["re"] is not None]
        c += [len(R), len(A), len(no), sum(r["st"] == "no path" for r in no), len(no) * np.mean(rn) if rn else 0,
              len(hy), len(hy) * np.mean(rh) if rh else 0, 0]
    allo, yes, no, nopath, flip, hy, hyf, _ = c
    power = hyf / hy if hy else np.nan
    miss = min(flip / power, no) if power and power > 0 else np.nan
    dv = lambda a, b: a / b if b else np.nan
    return np.array([dv(no, yes), dv(no - flip, yes), dv(no - miss, yes), dv(flip, no), power, dv(miss, no),
                     dv(miss, yes - no + miss), dv(no - miss, allo)]), c


NAMES = ["masks wrong, labels as they are", "masks wrong, after removing flipped 'no's",
         "masks wrong, best estimate (*)", "'no' labels flipped by the recheck", "recheck finds this share of hard 'yes' objects",
         "'no' labels that are wrong, best estimate (*)", "reachable objects we label 'no', best estimate (*)",
         "masks wrong, out of ALL visible household objects (*)"]


def report(res, boot=2000):
    for fam in ("both", "panda", "ur5e"):
        P = [p for p in res if fam in ("both", p["fam"])]
        if not P:
            continue
        s, c = stats(P); by = {}
        for p in P:
            by.setdefault(p["seed"], []).append(p)
        S, rng = list(by), np.random.default_rng(0)
        B = np.array([stats([p for j in rng.choice(len(S), len(S)) for p in by[S[j]]])[0] for _ in range(boot)])
        nr = sum(r["re"] is not None and r["st"].startswith("no") for p in P for r in p["rows"])
        nh = sum(r["re"] is not None and r["st"] == "yes" for p in P for r in p["rows"])
        print(f"\n=== {fam}: {len(S)} rooms, {len(P)} placements, {int(c[1])} objects the masks call 'yes' "
              f"({int(c[2])} labeled 'no', {int(c[3])} of those no path) | rechecked {nr} 'no' + {nh} hard 'yes'")
        for n, v, col in zip(NAMES, s, B.T):
            col = col[np.isfinite(col)]
            lo, hi = np.percentile(col, [2.5, 97.5]) if len(col) else (np.nan, np.nan)
            print(f"  {n:58s} {100 * v:5.1f} %   95% CI {100 * lo:5.1f} to {100 * hi:5.1f}")
    print("\n(*) assumes the recheck finds wrongly labeled 'no's as often as it finds hard 'yes' objects. Objects that both\n"
          "    searches miss for the same reason (very tight gaps) are still not counted, so treat it as an estimate.\n"
          "    It holds for these rooms, robots and random placements only.")


def quiet(d, data):
    global DATA
    DATA = Path(data)
    warnings.filterwarnings("ignore")
    os.chdir(d); f = os.open(os.devnull, os.O_WRONLY); os.dup2(f, 1); os.dup2(f, 2)      # MuJoCo prints a warning per robot


def fit_workers(workers, gb_each):
    """No more workers than fit in 80 % of the free memory (Linux kills them otherwise)."""
    free = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 2 ** 20
    return max(1, min(workers, int(.8 * free / gb_each)))


def collect(seeds, minutes, workers, recheck_s, out, every=30, data=DATA):
    """Run placements over the rooms until the time is up; (results, skipped, errors). Saves <out>/results.pkl."""
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True); seeds = list(seeds)
    t0 = last = time.time(); stop = t0 + 60 * minutes - min(90, 15 * minutes)            # leave time for the last jobs
    jobs = ((s, f, k, stop, recheck_s) for k in range(1000) for s in seeds for f in ("panda", "ur5e"))
    res, skip, err, pend = [], 0, 0, set()
    with Pool(workers, quiet, (str(out), str(data))) as p:
        while True:
            while len(pend) < workers * 2 and time.time() < stop:
                pend.add(p.apply_async(run, (next(jobs),)))
            done = {q for q in pend if q.ready()}; pend -= done
            for r in (q.get() for q in done):
                if isinstance(r, str):
                    err += 1
                    if err == 1:
                        print(r, flush=True)
                elif r is not None and "skip" in r:
                    skip += 1
                elif r is not None:
                    res.append(r)
            if not pend and time.time() >= stop:
                break
            if time.time() > stop + 180:                         # a killed worker never reports back: don't wait forever
                print(f"  stopped waiting for {len(pend)} unfinished placements", flush=True)
                break
            if time.time() - last > every:
                last = time.time(); A = [r for q in res for r in q["rows"] if r["st"] != "masked"]
                print(f"  {(last - t0) / 60:4.1f} min  {len(res)} placements, {len(A)} objects, "
                      f"{sum(r['st'] != 'yes' for r in A)} labeled 'no' (reads low until the end: easy placements finish first)",
                      flush=True)
            time.sleep(.2)
    pickle.dump(res, open(out / "results.pkl", "wb"))
    return res, skip, err


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 6))
    ap.add_argument("--recheck-s", type=float, default=20, help="seconds per rechecked object")
    ap.add_argument("--rooms", type=int, default=200, help="how many of the 200 test rooms")
    ap.add_argument("--out", default=str(M / "runs/access_check"))
    a = ap.parse_args()
    os.nice(10); t0 = time.time()
    print(f"{a.rooms} test rooms, {a.workers} workers, about {a.minutes:g} min", flush=True)
    res, skip, err = collect(range(1800, 1800 + a.rooms), a.minutes, fit_workers(a.workers, 1.3), a.recheck_s, a.out)
    out = Path(a.out).resolve()
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min; skipped {skip} placements (no free spot), {err} errors")
    if res:
        report(res)
    print(f"saved {out / 'results.pkl'}")

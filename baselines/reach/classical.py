"""Reachability baselines, all from ONE camera view, on the same object / robot / view triples as the access network.

    python -m baselines.reach.classical --try 8               # a few val scenes, prints a table and the time per object
    python -m baselines.reach.classical --tune                # val scenes: pick the block size and what hidden space means
    python -m baselines.reach.classical                       # test scenes -> runs/reach_v1/baselines/{rows.jsonl, results.txt}; resumable

1 distance      closest visible point of the object / the arm's stretch < cutoff (tuned on val)
2 + IK          if in range: is there an arm pose that puts the hand at a side of the object? (joint limits, the arm against itself; no obstacles)
3 planner       the labels' own search (AC.label: IK poses, then RRT-Connect from the starting pose), but the scene is only what the depth image shows:
                points -> grid of VOX m -> one small block per occupied cell (half-size HALF). hidden = "free": space the camera can't see is empty;
                "solid": cells inside the picture but behind a surface are blocked too. Outside the picture is always empty.
Given to 2 and 3 for free: the object's true outline in the image, exact depth, exact camera and robot position, and blocks touching the arm in its
starting pose are removed. The object's shape is only its visible points. The labels come from the same search on the full scene (plus a second,
random search on every "no"), so 3 shares their hand poses. One random view per robot spot."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MUJOCO_GL", "egl")
import argparse, json, sys, time, traceback, warnings
from multiprocessing import get_context
from pathlib import Path
M = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(M)]; sys.dont_write_bytecode = True
import mujoco, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import reach_data.build as D, reach_data.robots as RR, reach_data.label as AC
OUT = M / "runs/reach_v1/baselines"; VOX, FINE, DROP, MIN_PX = .015, .008, ("omy3m",), 20
SETTINGS = [(h, hid) for h in (.002, .005) for hid in ("free", "solid")]; DEFAULT = (.005, "free")


class Seen:
    """Like ObjExtent, but from the object's visible points."""
    def __init__(self, V): self.V, self.c = V, (V.min(0) + V.max(0)) / 2
    def he(self, d): p = self.V @ d; return float((p.max() - p.min()) / 2)


def cloud(z, v):
    """Visible points in the world (n, 3), their object ids, and a test for 'inside the picture but behind a surface'."""
    d = np.where(z["inst"][v] < 0, 0, z["depth"][v].astype(float)); K, T = z["K"][v].astype(float), z["T_wc"][v].astype(float); n = len(d)
    nb = np.stack([np.roll(np.pad(d, 1, mode="edge"), (a, b), (0, 1))[1:-1, 1:-1] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    ok = (d > .05) & (d < 6) & ~((d - nb.min(0) > .015) & (nb.max(0) - d > .015))                          # pixels blended across an edge float in the air
    y, x = np.nonzero(ok); q = d[y, x]; c = np.stack([(x + .5 - K[0, 2]) * q / K[0, 0], (y + .5 - K[1, 2]) * q / K[1, 1], q], 1); far = np.where(d > .05, d, 9.)

    def hidden(p):
        c = (p - T[:3, 3]) @ T[:3, :3]; w = np.maximum(c[:, 2], 1e-6); a, b = (K[0, 0] * c[:, 0] / w + K[0, 2]).astype(int), (K[1, 1] * c[:, 1] / w + K[1, 2]).astype(int); i = (c[:, 2] > .05) & (a >= 0) & (a < n) & (b >= 0) & (b < n); o = np.zeros(len(p), bool); o[i] = c[i, 2] > far[b[i], a[i]] + .03; return o
    P = c @ T[:3, :3].T + T[:3, 3]; I = z["inst"][v].copy(); keep = np.ones(len(P), bool)
    for k in np.unique(I[y, x]):                                                                    # outline and depth disagree by a pixel at edges:
        if k <= 0: continue
        i = np.flatnonzero(I[y, x] == k); e = cKDTree(P[i]).query_pairs(.03, output_type="ndarray"); lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(i),) * 2), directed=False)[1]; cnt = np.bincount(lab)
        i = i[cnt[lab] < .25 * cnt.max()]; I[y[i], x[i]] = 0                                         # (a) "object" pixels with the depth of what is behind -> background
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):                                                                        # (b) "background" pixels with the object's depth -> dropped
            yy, xx = np.clip(y + a, 0, n - 1), np.clip(x + b, 0, n - 1); keep &= ~((I[yy, xx] > 0) & (I[y, x] == 0) & (np.abs(d[yy, xx] - q) < .01))
    return P[keep], I[y, x][keep], hidden


def cells(P, s):
    """One point per occupied cell: the mean of the points in it."""
    if not len(P): return P
    _, i, n = np.unique(np.floor(P / s).astype(int), axis=0, return_inverse=True, return_counts=True); i = i.ravel(); return np.stack([np.bincount(i, P[:, k]) for k in range(3)], 1) / n[:, None]


def shell(hidden, c, r, s=.03):
    """Centers of the hidden cells that have a non-hidden neighbour (the arm can't get inside without crossing them)."""
    g = np.arange(-r, r + s, s); n = len(g); X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + c; H = hidden(X).reshape(n, n, n); X = X.reshape(n, n, n, 3)
    inside = np.ones_like(H)
    for a in range(3):
        for k in (-1, 1): q = np.roll(H, k, a); inside &= q
    return X[H & ~inside & (X[..., 2] > .02)]


def world(cfg, B):
    """Robot + blocks [(points, half-size)], ready for AC.label."""
    sp = mujoco.MjSpec.from_string(RR.EMPTY); b = sp.worldbody.add_body(name="seen")
    for P, h in B:
        for p in P: b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[h] * 3, pos=p, mass=1e-3)
    m, info = RR.attach(sp, cfg); AC.only_robot_collisions(m, info["robot_geom"]); D.set_hand(m, False); d = mujoco.MjData(m); d.qpos[info["qadr"]] = info["home"]; rg = info["robot_geom"]
    for _ in range(5):                                                                             # the arm stands there, so that space is free
        mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d); g = d.contact.geom[:d.ncon]; hit = np.unique(g[rg[g].sum(1) == 1]); hit = hit[~rg[hit]]
        if not len(hit): break
        m.geom_contype[hit] = m.geom_conaffinity[hit] = 0
    return m, info


def ik_only(ik, pl, ob, base, home):
    for gen, rs in [(AC.poses_short, k) for k in range(3)] + [(AC.poses_wide, k) for k in range(4)]:
        for p, R in gen(ob, base.copy()):
            if ik.out_of_reach(p): continue
            x, _ = ik.solve(p, R, rs)
            if x is not None and not pl.bad(x): return True
    return False


def job(a):
    lv, seed, spot, settings = a
    try:
        z = dict(np.load(D.scene_path(lv, seed))); q = json.loads((D.OUT / lv / f"label_{seed:07d}_{spot}.json").read_text()); rng = np.random.default_rng([seed, D.LEVELS.index(lv), spot, 77]); v = int(rng.integers(len(z["rgb"]))); P, I, hid = cloud(z, v); I = np.where(np.isin(I, np.flatnonzero(z["obj_moved"]) + 1), -1, I); px = np.bincount(z["inst"][v][z["inst"][v] > 0].ravel(), minlength=len(z["obj_role"]) + 1); out = []
        for ri, r in enumerate(q["robots"]):
            if "skip" in r or r["cfg"]["family"] in DROP: continue
            rows = [x for x in r["rows"] if px[x["i"] + 1] >= MIN_PX and x["st"] != "far" and (I == x["i"] + 1).sum() >= 5]
            if not rows: continue
            sh, base = np.array(r["shoulder"]), np.array(r["cfg"]["base_pos"]); near = np.linalg.norm(P - sh, axis=1) < r["far"] + .15; H = {}
            m0, i0 = world(r["cfg"], []); k0 = D.FastIK(m0, i0, np.zeros(m0.nq), rng, r["cfg"]); p0 = AC.Planner(k0, rng); home = i0["home"].copy()
            for x in rows:
                T = P[I == x["i"] + 1]; ob = Seen(T); dist = float(np.linalg.norm(T - sh, axis=1).min()); row = dict(lv=lv, seed=seed, spot=spot, r=ri, fam=r["cfg"]["family"], view=v, i=x["i"], y=x["st"] == "yes", st=x["st"], ratio=dist / r["far"]); rg = dist <= 1.03 * r["far"] + .02
                t = time.process_time(); k0.tcp_pose(home); row["ik"] = bool(rg and ik_only(k0, p0, ob, base, home)); row["t_ik"] = time.process_time() - t
                for half, hidden in settings:
                    t = time.process_time(); got = False
                    if row["ik"]:
                        O = P[near & (I != x["i"] + 1)]; B = [(cells(O, VOX), half), (cells(T, FINE), min(half, .003))]
                        if hidden == "solid":
                            if "s" not in H: H["s"] = shell(hid, sh, r["far"] + .1)
                            s = H["s"]; s = s[np.linalg.norm(s[:, None] - cells(T, .02)[None], axis=2).min(1) > .03]; B.append((s, .015))
                        m, info = world(r["cfg"], B); ik = D.FastIK(m, info, np.zeros(m.nq), rng, r["cfg"]); pl = AC.Planner(ik, rng); ik.tcp_pose(home); got = AC.label(ik, pl, ob, base, home)[0]; row["n"] = sum(len(b[0]) for b in B)
                    row[f"mp_{half}_{hidden}"] = got == "yes"; row[f"why_{half}_{hidden}"] = got or "no IK"; row[f"t_{half}_{hidden}"] = time.process_time() - t
                out.append(row)
        return (lv, seed, spot), out
    except Exception: return (lv, seed, spot), traceback.format_exc()[-1500:]


def run(jobs, path, workers, what):
    done = set()
    if path.exists():
        for l in open(path): done.add(tuple(json.loads(l)["job"]))
    J = [j for j in jobs if tuple(j[:3]) not in done]; t0 = last = time.time(); err = 0; print(f"{what}: {len(J)} robot spots to do ({len(done)} done before), {workers} workers", flush=True)
    import tempfile; os.environ["REACH_TMP"] = tempfile.mkdtemp(prefix="reach_")
    with get_context("spawn").Pool(workers, D.quiet, maxtasksperchild=10) as p, open(path, "a") as f:
        for k, (j, r) in enumerate(p.imap_unordered(job, J, chunksize=1), 1):
            if isinstance(r, str): err += 1; print(f"  error in {j}: {r}" if err <= 3 else f"  error in {j}", flush=True); continue
            f.write(json.dumps(dict(job=j, rows=r)) + "\n"); f.flush()
            if time.time() - last > 60: last = time.time(); print(f"  [{time.strftime('%H:%M')}] {k}/{len(J)}, about {(last - t0) / k * (len(J) - k) / 60:.0f} min left", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min, {err} errors", flush=True); return [r for l in open(path) for r in json.loads(l)["rows"]]


def bal(y, p): return 100 * np.mean([(p[y == c] == c).mean() for c in (False, True) if (y == c).any()])
def grp(R): s = np.array([r["lv"] == "high" for r in R]); return dict(open=~s, shelves=s)
def both(R, p): y = np.array([r["y"] for r in R]); return np.mean([bal(y[g], p[g]) for g in grp(R).values() if g.any()])
def cutoff(R): x = np.array([r["ratio"] for r in R]); return float(max(np.linspace(.3, 1.05, 76), key=lambda c: both(R, x < c)))


def network(R, split):
    """The access network's answer for the same view, robot and object (P(reach), averaged over the object's pixels)."""
    import torch, reach_net.train as TA
    from reach_net.model import AccessNet
    W = TA.Data(M / "runs/reach_v1/force_mix", False); net = AccessNet().cuda(); net.load_state_dict(torch.load(M / "runs/reach_v1/access/best.pt")); C = TA.RC.load(False); Q = TA.score(net, W, W.views(split)); first = {int(s): int(np.flatnonzero(C["scene"] == s)[0]) for s in np.unique(C["scene"])}; sid = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(C["level"], C["seed"]))}
    P = {}
    for k in range(len(W.p_scene)): P.setdefault((int(W.p_scene[k]), int(W.p_spot[k]), str(W.fam[k])), []).append(k)
    A = {(int(q[5]), int(q[7]), int(q[6])): q[0] for q in Q}; out = []
    for r in R: s = sid[D.LEVELS.index(r["lv"]), r["seed"]]; k = P[s, r["spot"], r["fam"]]; assert len(k) == 1; out.append(A.get((k[0], first[s] + r["view"], r["i"]), np.nan))
    return np.array(out)


def table(R, M_):
    y = np.array([r["y"] for r in R]); h = np.array([r["fam"] in RR.HELD_OUT for r in R]); G = grp(R); C = [(f"{n}{t}", g & s) for n, g in G.items() for t, s in (("", np.ones(len(R), bool)), (", new arms", h)) if (g & s).any()]; L = [f"{'balanced accuracy':40s}" + "".join(f"{n:>20s}" for n, _ in C), f"{'objects (blocked)':40s}" + "".join(f"{f'{g.sum()} ({100 * (1 - y[g].mean()):.0f}%)':>20s}" for _, g in C)]
    for n, p in M_: L.append(f"{n:40s}" + "".join(f"{f'{bal(y[g], p[g]):.1f}% ({100 * (p[g] & ~y[g]).sum() / max(1, (~y[g]).sum()):.0f}/{100 * (~p[g] & y[g]).sum() / max(1, y[g].sum()):.0f})':>20s}" for _, g in C))
    return "\n".join(L + ["(in brackets: % of blocked objects called reachable / % of reachable objects called blocked)"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--try", dest="few", type=int, default=0); ap.add_argument("--tune", action="store_true"); ap.add_argument("--workers", type=int, default=28); a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True); os.nice(5); w = AC.fit_workers(a.workers, 1.2); name = lambda s: f"mp_{s[0]}_{s[1]}"
    spots = lambda seeds, n: [(lv, s, k) for s in seeds for lv in D.LEVELS for k in range(n) if (D.OUT / lv / f"label_{s:07d}_{k}.json").exists()]
    col = lambda R, k: np.array([r[k] for r in R])
    if a.few or a.tune:
        J = [(*j, SETTINGS) for j in (spots(range(800, 800 + a.few), 1) if a.few else spots(range(800, 900), 2))]; path = OUT / ("try.jsonl" if a.few else "val.jsonl")
        if a.few and path.exists(): path.unlink()
        R = run(J, path, w, "val"); c = cutoff(R); print(table(R, [(f"distance < {c:.2f} x stretch", col(R, "ratio") < c), ("+ IK, no obstacles", col(R, "ik"))] + [(f"planner, block {2000 * s[0]:.0f} mm, hidden {s[1]}", col(R, name(s))) for s in SETTINGS]))
        print("seconds per object on one CPU core (mean): IK %.2f, " % col(R, "t_ik").mean() + ", ".join(f"planner {s} {np.mean([r[name(s).replace('mp', 't')] for r in R]):.2f}" for s in SETTINGS), f"| blocks {np.mean([r.get('n', 0) for r in R]):.0f}")
        if a.tune: b = max(SETTINGS, key=lambda s: both(R, col(R, name(s)))); (OUT / "tuned.json").write_text(json.dumps(dict(setting=b, cut=c))); print("picked", b)
    else:
        t = json.loads((OUT / "tuned.json").read_text()); s = tuple(t["setting"]); R = run([(*j, [s]) for j in spots(range(900, 1000), 2)], OUT / "rows.jsonl", w, "test"); p = network(R, 2); ok = np.isfinite(p); R = [r for r, k in zip(R, ok) if k]; cut = json.loads((M / "runs/reach_v1/access/results.json").read_text())["cut_net"]
        T = table(R, [(f"1 distance < {t['cut']:.2f} x stretch", col(R, "ratio") < t["cut"]), ("2 distance + IK", col(R, "ik")), (f"3 planner on depth (hidden = {s[1]})", col(R, name(s))), ("ours", p[ok] > cut)]); e = [r[name(s).replace("mp", "t")] + r["t_ik"] for r in R]; T += f"\nseconds per object on one CPU core: IK median {np.median(col(R, 't_ik')):.2f}, mean {np.mean(col(R, 't_ik')):.2f}; planner median {np.median(e):.2f}, mean {np.mean(e):.2f}. {(~ok).sum()} rows without a network answer left out."; (OUT / "results.txt").write_text(T + "\n"); np.save(OUT / "ours.npy", p[ok]); print("\n" + T)

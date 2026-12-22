"""Low / medium / high clutter scenes: how often can the arm not get to an object that is close and light enough?

    python -m reach_data.level_check                  # about 17 minutes
    python -m reach_data.level_check --minutes 8

  low     open table: 5-10 objects, 10-30 cm apart, + 3 objects on open floor (>= 30 cm from the furniture)
  medium  the same tables, against a wall and crowded: 1-5 cm apart, until 30-50 % of the top is covered (max 40 objects)
  high    open bookcases and TV stands against a wall: the boards that have another board above them are packed from
          one side, objects aligned, 1-4 cm apart, until 40-70 % is covered (max 40 objects)
These rules were fixed before any result was seen. Same object pool, robots (Panda, UR5e) and robot placement at every level.
The hand must get to a SIDE of the object (any side): the force label is a horizontal push, so touching the top is not enough.
Each object: IK -> RRT-Connect from the home pose -> every "no" is attacked again by a second, random search (access_check.py).
Open sides (0-5) = left / right / front / back / top with >= 15 cm of free space; measured without looking at the robot.
Output: runs/level_check/ (scenes are reused by the next run; --rebuild makes new ones). data/ is not touched.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MUJOCO_GL", "egl")
import argparse, json, shutil, sys, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

M = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(M)]
sys.dont_write_bytecode = True
import reach_data.label as access_check
LEVELS = ("low", "medium", "high")
SHELVES = ("abo_B07PSZHDNK", "abo_B07DMHTGJD", "abo_B0754KHKCX", "abo_B07P7VBMKP",        # bookcases
           "abo_B07DYV7WNN", "abo_B07V38TBKP", "abo_B07P6QB29Y")        # TV stands (cabinet B07LC5TNFD has closed doors)
ROOM = 3.6
GB = 1.6                                                   # memory per worker


def footprint(ex, ey, yaw, res, pad):
    """Boolean mask (odd size, centred) of a rotated rectangle grown by pad."""
    n = int(np.ceil((np.hypot(ex, ey) / 2 + pad) / res)) + 1
    X, Y = np.meshgrid(np.arange(-n, n + 1) * res, np.arange(-n, n + 1) * res, indexing="ij")
    c, s = np.cos(yaw), np.sin(yaw)
    return (np.abs(c * X + s * Y) <= ex / 2 + pad + res / 2) & (np.abs(-s * X + c * Y) <= ey / 2 + pad + res / 2)


def stamp(occ, fp, i, j):
    n = fp.shape[0] // 2
    a, b = max(0, i - n), max(0, j - n); c, d = min(occ.shape[0], i + n + 1), min(occ.shape[1], j + n + 1)
    occ[a:c, b:d] |= fp[a - i + n:c - i + n, b - j + n:d - j + n]


def make_spec(level, seed, pieces=None, draw=None, cfg=None):
    """pieces (furniture to choose from), draw(rng) -> household asset and cfg are given by reach_data/build.py."""
    from scipy import ndimage
    from force_data import rooms as RM
    from force_data.surfaces import surfaces
    rng = np.random.default_rng([seed, 5 if level == "high" else 4]); cfg = cfg or RM.Room3Config(); P = RM._pools("all")
    if pieces:
        pool = pieces
    elif level == "high":
        pool = [a for a in P["main"] + P["other"] if a["name"] in SHELVES]
    else:
        pool = [a for a in P["main"] if max(L["area"] for L in surfaces(a)) >= .3]
    a = pool[seed % len(pool)]                              # every piece equally often
    p = RM._place_piece(rng, a, ROOM, ROOM, [], 1. if level != "low" else RM.WALL_PREF.get(a.get("kind"), .3))
    if p is None:
        return None
    R, th, at = p["R"], float(np.arctan2(p["R"][1, 0], p["R"][0, 0])), np.array([p["x"], p["y"]])
    rng = np.random.default_rng([seed, LEVELS.index(level), 77])
    o = RM._obj_entry(rng, cfg, a, "furniture"); o.update(pos=[p["x"], p["y"], .002], quat=RM._quat_from_R(R), surface="floor", furn=-1)
    objects = [o]
    new = lambda: RM._obj_entry(rng, cfg, draw(rng) if draw else (lambda q: q[int(rng.integers(len(q)))])(
        P["hilo"] if rng.random() < cfg.hilo_share else P["textured"]), "household")

    def add(e, xy, z, yaw, where):
        e.update(pos=[float(xy[0]), float(xy[1]), float(z) + .004], quat=[float(np.cos(yaw / 2)), 0, 0, float(np.sin(yaw / 2))],
                 surface=where, furn=0 if where != "floor" else -1)
        objects.append(e)

    S = surfaces(a)
    if level == "high":                                    # boards with 12-70 cm of room below the next board
        boards = [(L, L["mask"] & (L["clear"] >= .12) & (L["clear"] <= .70)) for L in S]
        boards = [(L, m) for L, m in boards if m.sum() * L["res"] ** 2 >= .06]
        target, n_max, gaps = rng.uniform(.4, .7), 40, (.01, .04)
    else:
        L = max(S, key=lambda q: q["z"] if q["area"] >= .3 else -1); boards = [(L, L["mask"] & (L["clear"] >= .9))]
        if level == "low":
            target, n_max, gaps = 1., int(rng.integers(5, 11)), (.10, .30)
        else:
            target, n_max, gaps = rng.uniform(.3, .5), 40, (.01, .05)
    per = int(np.ceil(n_max / max(1, len(boards))))
    for L, free in boards:
        res, free = L["res"], free.copy(); area = free.sum() * res ** 2; cov = n = fail = 0; side = rng.random() < .5
        while cov < target * area and n < per and fail < 40:
            e = new(); ex, ey = (float(v) * e["scale"] for v in e["_entry"]["extent"][:2])
            yaw = rng.integers(4) * np.pi / 2 + rng.uniform(-.09, .09) if level == "high" else rng.uniform(-np.pi, np.pi)
            ok = ndimage.binary_erosion(free & (L["clear"] >= e["_h"] + .02), footprint(ex, ey, yaw, res, 0.), border_value=0)
            ii, jj = np.nonzero(ok)
            if not len(ii):
                fail += 1; continue
            if level == "high":                            # pack from one side; front or back row at random
                x = ii if side else -ii; c = np.flatnonzero(x <= x.min() + max(1, int(.02 / res)))
                k = int(c[np.argmin(jj[c]) if rng.random() < .5 else np.argmax(jj[c])])
            else:
                k = int(rng.integers(len(ii)))
            occ = np.zeros_like(free); stamp(occ, footprint(ex, ey, yaw, res, rng.uniform(*gaps)), ii[k], jj[k]); free &= ~occ
            xy = at + R @ [L["x0"] + ii[k] * res, L["y0"] + jj[k] * res]
            add(e, xy, L["z"], th + yaw, "shelf" if level == "high" else "table"); cov += ex * ey; n += 1
    if level == "low":
        done = []
        for _ in range(200):
            if len(done) == 3:
                break
            e = new(); r = e["_r"]; lim = ROOM / 2 - r - .15; x, y = rng.uniform(-lim, lim, 2); b = p["box"]
            if abs(x - b[0]) < b[2] + r + .3 and abs(y - b[1]) < b[3] + r + .3:
                continue
            if any(np.hypot(x - u, y - v) < r + q + .1 for u, v, q in done):
                continue
            done.append((x, y, r)); add(e, (x, y), 0., rng.uniform(-np.pi, np.pi), "floor")
    house = [o for o in objects if o["role"] == "household"]
    if len(house) < 4:
        return None
    # ---- 4 cameras: all around a table, only from the front of a shelf
    on = [o["pos"] for o in house if o["surface"] != "floor"]; tgt = np.mean(on, 0)
    out = R @ [0., 1.]; out = out if out @ -at > 0 else -out; cams = []
    for k in range(4):
        for _ in range(200):
            ang = np.arctan2(out[1], out[0]) + np.deg2rad([-35, -10, 10, 35][k]) + rng.uniform(-.1, .1) if level == "high" else rng.uniform(-np.pi, np.pi)
            dist = rng.uniform(.9, 1.5)
            pos = np.array([tgt[0] + np.cos(ang) * dist, tgt[1] + np.sin(ang) * dist, max(.8, tgt[2] + rng.uniform(.1, .5) if level == "high" else tgt[2] + rng.uniform(.5, .9))])
            if np.abs(pos[:2]).max() < ROOM / 2 - .1:
                break
        else:
            pos = np.array([*np.clip(pos[:2], -ROOM / 2 + .1, ROOM / 2 - .1), pos[2]])
        f = tgt - pos; f /= np.linalg.norm(f); x = np.cross(f, [0, 0, 1.]); x /= np.linalg.norm(x)
        cams.append(dict(pos=pos.tolist(), xaxis=x.tolist(), yaxis=np.cross(x, f).tolist(), fovy=60.))
    for o in objects:
        for k in ("_r", "_h", "_hh", "_entry"):
            o.pop(k, None)
    col = lambda lo, hi: np.round(rng.uniform(lo, hi, 3), 3).tolist()
    return dict(seed=int(seed), kind="level_" + level, cfg=cfg.to_dict(), room=dict(w=ROOM, d=ROOM, h=2.6), objects=objects,
                cameras=cams, yaw=th, lighting=dict(ambient=.35, diffuse=.7, light_xy=[0., 0.], floor1=col(.15, .8),
                                                    floor2=col(.15, .8), floor_checker=False, wall=col(.55, .95), extra_lights=[]))


def open_sides(m, d, i, bid, yaw):
    """How many of the 5 sides of object i have >= 15 cm of free space (the hand is 11 cm wide: rays at -5 / 0 / +5 cm)."""
    import mujoco
    ob = access_check.ObjExtent(m, d, i); g = np.zeros(1, np.int32); n = 0; up = np.array([0, 0, 1.])
    for k in range(5):
        u = up if k == 4 else np.array([np.cos(yaw + k * np.pi / 2), np.sin(yaw + k * np.pi / 2), 0])
        v = np.array([1., 0, 0]) if k == 4 else np.cross(up, u); h = ob.he(u)
        n += all((lambda r: r < 0 or r - h >= .15)(mujoco.mj_ray(m, d, ob.c + s * v, u, None, 1, int(bid), g)) for s in (-.05, 0., .05))
    return n


def build(a):
    level, seed, folder = a
    path = Path(folder) / f"scene_{seed:07d}.npz"
    if path.exists():
        return level, seed, "ok"
    try:
        import mujoco
        from force_data.physics import LabelConfig, free_object_bodies, render_view, settle
        from force_data.rooms import build_room3_mjcf
        sp = make_spec(level, seed)
        if sp is None:
            return level, seed, "no valid layout"
        xml = build_room3_mjcf(sp); m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); n = len(sp["objects"])
        bids, free = free_object_bodies(m, n)
        settle(m, d, LabelConfig(settle_s=1.5, settle_max_extra=1), bids[free]); mujoco.mj_forward(m, d)
        moved = np.linalg.norm(d.xpos[bids] - np.array([o["pos"] for o in sp["objects"]]), axis=1) > .05
        g2i = np.zeros(m.ngeom, np.int16); b2i = {int(b): i + 1 for i, b in enumerate(bids)}
        for g in range(m.ngeom):
            g2i[g] = b2i.get(int(m.geom_bodyid[g]), 0)
        r = mujoco.Renderer(m, height=256, width=256)
        V = [render_view(r, m, d, f"cam{c}", g2i) for c in range(len(sp["cameras"]))]; r.close()
        sides = np.array([open_sides(m, d, i, bids[i], sp["yaw"]) if o["role"] == "household" else -1 for i, o in enumerate(sp["objects"])])
        f = np.repeat((np.array([o["friction"] for o in sp["objects"]]) * m.body_mass[bids] * 9.81)[:, None], 5, 1).astype(np.float32)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, xml=xml, spec_json=json.dumps(sp), qpos=d.qpos, obj_rest_pos=d.xpos[bids], open_sides=sides,
                            obj_is_free=free & ~moved, moved=moved, obj_role=np.array([o["role"] for o in sp["objects"]]),
                            obj_fmin=f, inst=np.stack([v[2] for v in V]), rgb=np.stack([v[0] for v in V]))
        tmp.rename(path)
        return level, seed, "ok"
    except Exception as e:
        import traceback
        return level, seed, repr(e) + traceback.format_exc()[-600:]


def sheet(folders, path, n=6):
    from PIL import Image, ImageDraw
    rows = []
    for lv, d in folders.items():
        ims = [np.load(f)["rgb"][1] for f in sorted(Path(d).glob("scene_*.npz"))[:n]]
        ims += [np.zeros((256, 256, 3), np.uint8)] * (n - len(ims))
        im = Image.fromarray(np.concatenate(ims, 1)); ImageDraw.Draw(im).text((6, 6), lv.upper(), fill=(255, 0, 0)); rows.append(np.array(im))
    Image.fromarray(np.concatenate(rows, 0)).save(path)


def line(name, v):
    """v = [(scene, status, recheck, open sides)]"""
    def rate(v):
        no = [a for a in v if a[1] != "yes"]; re = [a[2] for a in no if a[2] is not None]
        return 100 * len(no) / len(v) * (1 - (np.mean(re) if re else 0))
    if not v:
        print(f"{name:22s}   no objects"); return
    by = defaultdict(list)
    for a in v:
        by[a[0]].append(a)
    S, rng = list(by), np.random.default_rng(0)
    B = [rate([a for j in rng.choice(len(S), len(S)) for a in by[S[j]]]) for _ in range(1000)]
    pc = lambda s: 100 * np.mean([a[1] == s for a in v])
    print(f"{name:22s}{len(S):7d}{len(v):9d}{np.mean([a[3] for a in v]):12.1f}{pc('no pose'):11.1f} %{pc('no path'):9.1f} %"
          f"{rate(v):11.1f} %   {np.percentile(B, 2.5):5.1f} to {np.percentile(B, 97.5):5.1f}")


def report(out, folders):
    import pickle
    A, meta = {}, {}
    for lv, d in folders.items():
        f = out / lv / "results.pkl"
        if not f.exists():
            continue
        A[lv] = []
        for p in pickle.load(open(f, "rb")):
            k = (lv, p["seed"])
            if k not in meta:
                z = np.load(Path(d) / f"scene_{p['seed']:07d}.npz"); meta[k] = (json.loads(str(z["spec_json"]))["objects"], z["open_sides"])
            o, s = meta[k]
            A[lv] += [((lv, p["seed"]), x["st"], x["re"], int(s[x["i"]]), o[x["i"]]["surface"]) for x in p["rows"] if x["st"] != "masked"]
    print("\n\nObjects that are close and light enough for the arm (= what the two simple masks call 'reachable'):\n")
    print(f"{'':22s}{'scenes':>7s}{'objects':>9s}{'open sides':>12s}{'no pose':>13s}{'no path':>11s}{'BLOCKED':>13s}   95% CI")
    for lv, v in A.items():
        line(lv.upper(), v)
        if lv == "low":
            line("   of these: table", [a for a in v if a[4] == "table"]); line("   of these: floor", [a for a in v if a[4] == "floor"])
    print("\nThe same objects from all levels, by how many sides are open:")
    allv = [a for v in A.values() for a in v]
    for nm, lo, hi in (("4-5 open sides", 4, 5), ("2-3 open sides", 2, 3), ("0-1 open sides", 0, 1)):
        line(nm, [a for a in allv if lo <= a[3] <= hi])
    print("\nno pose = IK found no collision-free arm pose with the hand at a side of the object; no path = a pose exists but the planner found no way there in 8 s.\n"
          "BLOCKED = no pose + no path, minus the share that the second, random search could reach after all.\n"
          "Panda + UR5e at random free spots; objects that some camera sees and that did not fall over while settling.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=17)
    ap.add_argument("--scenes", type=int, default=40, help="scenes per level")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 6))
    ap.add_argument("--recheck-s", type=float, default=12)
    ap.add_argument("--out", default=str(M / "runs/level_check"))
    ap.add_argument("--rebuild", action="store_true", help="delete the scenes of the last run first")
    ap.add_argument("--report", action="store_true", help="only print the table of the last run")
    a = ap.parse_args(); os.nice(10); t0 = time.time(); out = Path(a.out).resolve()
    folders = {lv: str(out / "scenes" / lv) for lv in LEVELS}
    if a.report:
        report(out, folders); sys.exit()
    if a.rebuild:
        shutil.rmtree(out / "scenes", ignore_errors=True)
    for lv in LEVELS:
        Path(folders[lv]).mkdir(parents=True, exist_ok=True); (out / lv / "results.pkl").unlink(missing_ok=True)
    # ---- 1. scenes (at most 25 % of the time)
    jobs = [(lv, i, folders[lv]) for i in range(a.scenes) for lv in LEVELS]; bad = []; end = t0 + 15 * a.minutes
    nw = access_check.fit_workers(a.workers, GB)
    print(f"building {len(jobs)} scenes with {nw} workers ...", flush=True)
    with Pool(nw) as p:
        it = p.imap_unordered(build, jobs)
        for n in range(len(jobs)):
            try:
                r = it.next(timeout=max(.1, end - time.time()))
            except Exception as e:
                print(f"  stopped building after {n} scenes ({type(e).__name__}); going on with those", flush=True); break
            bad += [r] if r[2] != "ok" else []
        p.terminate()
    for f in (out / "scenes").glob("*/*.tmp.npz"):
        f.unlink()
    err = [b for b in bad if b[2] != "no valid layout"]
    seeds = {lv: sorted(int(f.stem[6:]) for f in Path(d).glob("scene_*.npz")) for lv, d in folders.items()}
    print(f"  {(time.time() - t0) / 60:.1f} min. Scenes: " + ", ".join(f"{lv} {len(s)}" for lv, s in seeds.items()) +
          f" ({len(bad) - len(err)} layouts did not fit, {len(err)} errors)", flush=True)
    if err:
        print("  first error:", err[0])
    for lv, d in folders.items():
        Z = [np.load(Path(d) / f"scene_{s:07d}.npz") for s in seeds[lv]]
        if Z:
            hh = [z["obj_role"] == "household" for z in Z]
            print(f"  {lv:7s} {np.mean([h.sum() for h in hh]):4.0f} objects per scene, {np.mean(np.concatenate([z['open_sides'][h] for z, h in zip(Z, hh)])):.1f}"
                  f" open sides on average, {100 * np.mean(np.concatenate([z['moved'][h] for z, h in zip(Z, hh)])):.0f} % fell or slid while settling (left out)", flush=True)
    sheet(folders, out / "scenes.png"); print(f"  pictures: {out / 'scenes.png'}", flush=True)
    # ---- 2. IK + motion planning
    for j, lv in enumerate(LEVELS):
        if not seeds[lv]:
            print(f"no {lv} scenes, skipped"); continue
        left = max(.7, (t0 + 60 * a.minutes - time.time()) / 60 / (len(LEVELS) - j))
        print(f"\nchecking {lv} ({left:.1f} min)", flush=True)
        res, skip, er = access_check.collect(seeds[lv], left, access_check.fit_workers(a.workers, GB), a.recheck_s, out / lv, every=60, data=folders[lv])
        print(f"  {len(res)} robot placements, {skip} without a free spot, {er} errors", flush=True)
    report(out, folders)
    print(f"\ntotal {(time.time() - t0) / 60:.1f} min. Print this table again: python -m reach_data.level_check --report")

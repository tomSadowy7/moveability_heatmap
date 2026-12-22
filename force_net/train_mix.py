"""Retrain the force network on the old rooms (room_v4) + the new scenes (reach_v1). Same recipe as runs/room_v4/main_j.

    python -m force_net.train_mix --smoke    # about 3 min: labels right? can it memorize 64 images? -> PASS / FAIL
    python -m force_net.train_mix            # full run -> runs/reach_v1/force_mix

Trains on the training rooms of both; the best epoch is picked on validation views of both. metrics_test.json is on the OLD
test rooms only, so it compares directly with main_j; the new test scenes are scored by reach_force_test.py afterwards."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
M = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(M)]; sys.dont_write_bytecode = True
import reach_data.cache as RC
import force_net.train as TR
from force_net.data import load as load_old
NEW = 100_000                                                   # seeds of the new scenes start here


class Cat:
    """Two arrays on disk, read as if they were one (so nothing is copied on disk)."""
    def __init__(self, a, b):
        self.a, self.b, self.shape, self.dtype = a, b, (len(a) + len(b), *a.shape[1:]), a.dtype

    def __len__(self): return self.shape[0]

    def __getitem__(self, i):
        n = len(self.a)
        if isinstance(i, slice):
            u, v, _ = i.indices(len(self)); return np.concatenate([self.a[min(u, n):min(v, n)], self.b[max(u - n, 0):max(v - n, 0)]])
        return self.a[i] if i < n else self.b[i - n]


def mixed(smoke):
    A, B = load_old(str(M / "data/room_v4")), RC.load(smoke); keep = [k for k in A if k.startswith("obj_") and k != "obj_off" and k in B]; sc = B["scene"]
    sA = np.asarray(A["seed"]); rA = np.arange(len(sA)); tr, va, te = TR.split(sA); rng = np.random.default_rng(0)
    new = dict(rgb=B["rgb"], depth=B["depth"], inst=B["inst"]); sp = B["split"][sc]; ok = B["usable"]
    if smoke:                                                   # 32 old + 32 new training views are enough
        rA = np.sort(rng.choice(tr, 32, replace=False)); pick = np.sort(rng.choice(np.flatnonzero((sp == 0) & ok), 32, replace=False)); A = {k: (np.stack([v[i] for i in rA]) if k in ("rgb", "depth", "inst") else v) for k, v in A.items()}
        new = {k: np.asarray(v[pick]) for k, v in new.items()}; sc, sp, ok = sc[pick], sp[pick], ok[pick]
        D = {k: np.concatenate([A[k], new[k]]) for k in new}
    else:
        D = {k: Cat(A[k], new[k]) for k in new}
    nA = len(A["obj_mass"]); D["seed"] = np.concatenate([sA[rA], NEW + B["level"][sc] * 1000 + B["seed"][sc]]); D["view"] = np.concatenate([np.asarray(A["view"])[rA], (B["view"] if not smoke else B["view"][pick])])
    D["obj_off"] = np.concatenate([np.asarray(A["obj_off"])[rA], nA + B["scene_off"][sc]])
    for k in keep: D[k] = np.concatenate([np.asarray(A[k]), B[k].astype(np.asarray(A[k]).dtype)])
    n = len(rA); each = np.arange(len(D["seed"]))
    idx = (each, each, each) if smoke else tuple(np.concatenate([o, n + np.flatnonzero((sp == s) & ok)]) if s < 2 else o for s, o in enumerate((tr, va, te)))
    return D, idx


def check_labels(D):
    """The force the trainer will see for an object = the force in the scene's own file (easiest of four directions)?"""
    bad = n = 0
    for r in np.flatnonzero(D["seed"] >= NEW):
        s = int(D["seed"][r]) - NEW; f = RC.OUT / RC.LEVELS[s // 1000]; F = np.load(f / f"force_{s % 1000:07d}.npz"); z = np.load(f / f"scene_{s % 1000:07d}.npz"); v = int(D["view"][r])
        bad += not np.array_equal(z["rgb"][v], D["rgb"][r])
        for k in np.unique(D["inst"][r][D["inst"][r] > 0]) - 1:
            hi = F["obj_fmin"][k, :4].min(); g = D["obj_off"][r] + k; n += 1; bad += not (np.isclose(np.exp(D["obj_log_hi"][g]), hi, rtol=1e-3) if np.isfinite(hi) else D["obj_kind"][g] > 0) or not np.isclose(D["obj_mass"][g], z["obj_mass"][k])
    return bad, n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--out", default=""); ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--max-steps", type=int, default=0); a = ap.parse_args(); t0 = time.time()
    out = a.out or str(M / ("runs/reach_v1/smoke_force" if a.smoke else "runs/reach_v1/force_mix")); D, idx = mixed(a.smoke); TR.load = lambda _: D; TR.split = lambda _: idx
    new = int((D["seed"][idx[0]] >= NEW).sum()); print(f"training views: {len(idx[0]) - new} old + {new} new; validation {len(idx[1])}; test (old rooms) {len(idx[2])}", flush=True)
    if a.smoke: bad, n = check_labels(D); print(f"label check: {n} objects compared with the scene files, {bad} wrong", flush=True)
    ep = 100 if a.smoke else a.epochs
    sys.argv = ["train_rooms", "--data", "room_v4+reach_v1", "--out", out, "--epochs", str(ep), "--bs", "16" if a.smoke else "32", "--no-depth", "--head", "experts_free", *(["--val-every", "50"] if a.smoke else ["--color-jitter"]), "--max-steps", str(a.max_steps)]
    TR.main()
    if a.smoke:
        r = json.loads((Path(out) / "metrics_test.json").read_text()); L = [json.loads(x) for x in open(Path(out) / "log.jsonl")]; h = 2 ** r["household"]["med_err_doublings"]
        T = [("labels match the scene files", bad == 0, f"{bad} of {n} wrong"), ("loss goes down", L[-1]["train_loss"] < .8 * L[0]["train_loss"] if L[0]["train_loss"] > 0 else False, f"{L[0]['train_loss']:.2f} -> {L[-1]['train_loss']:.2f}"),
             ("memorizes 64 images", h < 1.15, f"household error x{h:.2f} on the images it trained on (needs < x1.15)"), ("saves checkpoints", (Path(out) / "best.pt").exists(), "")]
        print(f"\nFORCE SMOKE TEST ({time.time() - t0:.0f} s)"); [print(f"  {'PASS' if ok else 'FAIL'}  {nm}  {x}") for nm, ok, x in T]; sys.exit(not all(t[1] for t in T))

"""Time per (image, robot): access network vs the planner on depth -> runs/reach_v1/baselines/latency.json
   python -m reach_net.latency
Ours: image, depth and robot in memory -> P(reach) for every pixel, back in memory; one at a time on the GPU, encoder included, warm-up not counted.
Planner / IK: CPU seconds on one core from the test run (rows.jsonl), summed over the objects asked about in that image (only those in range and labelled)."""
import json, sys, time; from collections import defaultdict; from pathlib import Path
M = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(M)]; sys.dont_write_bytecode = True
import numpy as np, torch, reach_net.train as TA, reach_data.build as D
from reach_net.model import MAX_J, AccessNet
B = M / "runs/reach_v1/baselines"; R = defaultdict(list)
for l in open(B / "rows.jsonl"):
    for r in json.loads(l)["rows"]: R[r["lv"], r["seed"], r["spot"], r["r"], r["view"]].append(r)
keys = sorted(R); keys = [keys[i] for i in np.random.default_rng(0).choice(len(keys), 100, replace=False)]; enc = TA.encoder(M / "runs/reach_v1/force_mix"); net = AccessNet().cuda(); net.load_state_dict(torch.load(M / "runs/reach_v1/access/best.pt")); net.eval(); X = []
for lv, seed, spot, ri, v in keys:
    z = np.load(D.scene_path(lv, seed)); r = json.loads((D.OUT / lv / f"label_{seed:07d}_{spot}.json").read_text())["robots"][ri]; j = np.array(r["desc"]["joints"], np.float32); J, A = np.zeros((1, MAX_J, 9), np.float32), np.zeros((1, MAX_J), bool); J[0, :len(j)] = j; A[0, :len(j)] = True; yaw = r["cfg"]["base_yaw"]; c, s = np.cos(yaw), np.sin(yaw)
    X.append([torch.from_numpy(np.asarray(a)) for a in (z["rgb"][v][None], np.where(z["inst"][v] < 0, 0, z["depth"][v]).astype(np.float32), z["K"][v].astype(np.float32), z["T_wc"][v].astype(np.float32), np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], np.float32), np.array(r["cfg"]["base_pos"], np.float32), J, np.array([r["desc"]["hand"]], np.float32), A)])


@torch.no_grad()
def run(x):
    rgb, d, K, T, Q, b, J, H, A = (t.cuda() for t in x); f = enc(rgb).float(); n = len(d); u = torch.arange(n, device="cuda") + .5; p = torch.stack([(u[None] - K[0, 2]) * d / K[0, 0], (u[:, None] - K[1, 2]) * d / K[1, 1], d]).flatten(1); ok = (d > 0).float()[None, None]
    w = ((Q @ (T[:3, :3] @ p + T[:3, 3:] - b[:, None])).view(1, 3, n, n)) * ok
    with torch.autocast("cuda", dtype=torch.bfloat16): o = net(f, w, ok, J, H, A)
    return torch.sigmoid(o.float()).cpu()


for _ in range(15): run(X[0])
t = []
for x in X: torch.cuda.synchronize(); a = time.perf_counter(); run(x); t.append(time.perf_counter() - a)
key = next(k for k in next(iter(R.values()))[0] if k.startswith("t_0")); pl = [sum(r["t_ik"] + r[key] for r in q) for q in R.values()]; ik = [sum(r["t_ik"] for r in q) for q in R.values()]; n = np.mean([len(q) for q in R.values()]); f = lambda a: dict(median_s=float(np.median(a)), mean_s=float(np.mean(a)), p95_s=float(np.percentile(a, 95)))
S = dict(ours=f(t), ik=f(ik), planner=f(pl), objects_per_image=float(n), images=len(R), gpu=torch.cuda.get_device_name()); (B / "latency.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))

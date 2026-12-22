"""Train the access network ("can this arm get to it?") on the reach_v1 labels, on top of the frozen encoder of a force network.

    python -m reach_net.train --smoke                                      # a few min -> PASS / FAIL
    python -m reach_net.train --force runs/reach_v1/force_mix              # full run -> runs/reach_v1/access

Groups: open surfaces (low + medium) and shelves (high), drawn 50 / 50 in training. omy3m is left out (wrong labels). Each visible object
counts the same whatever its size; objects clearly out of range ("far") count FAR_W. Scores are per object, view and robot, only for objects
within the arm's stretch, next to the distance cutoff (distance / reach, cutoff tuned on val; it uses the object's TRUE distance, so it is
a generous version). The best epoch is the one with the highest val AUROC, averaged over the two groups."""
import argparse, json, math, sys, time, warnings
from pathlib import Path
import numpy as np
M = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(M)]; sys.dont_write_bytecode = True; warnings.filterwarnings("ignore", message=".*xFormers.*")
import torch, torch.nn.functional as F
import reach_data.cache as RC
from reach_net.model import MAX_J, AccessNet
from force_net.train_tabletop import MEAN, STD
HELD_OUT, DROP, FAR_W, MIN_PX = ("xarm7", "iiwa14", "yam"), ("omy3m",), .1, 20
GROUPS = ("open surfaces", "shelves")


def encoder(run):
    """Frozen image encoder of a force network: RGB (N, H, W, 3) uint8 -> (N, 1024, 384)."""
    from force_net import heads
    from force_net.model import build_model
    a = json.loads((run / "args.json").read_text()); net = build_model(a["backbone"], in_ch=3 if a["no_depth"] else 4, n_out=heads.n_out(a["head"]), pretrained=False, vit_res=a["vit_res"]); net.load_state_dict(torch.load(run / "best.pt", map_location="cpu")); vit = net.vit.cuda().eval()

    @torch.no_grad()
    def f(rgb):
        x = (rgb.cuda().permute(0, 3, 1, 2).float() / 255 - MEAN.cuda()) / STD.cuda(); x = F.interpolate(x, size=(a["vit_res"],) * 2, mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.bfloat16): return vit.get_intermediate_layers(x, n=1)[0].half()
    return f


class Data:
    """Everything on the GPU: image features, depth, object ids, cameras, robots and labels."""
    def __init__(self, run, smoke):
        D = RC.load(smoke); t0 = time.time(); enc = encoder(run); N = len(D["scene"]); self.feat = torch.empty(N, 1024, 384, dtype=torch.half, device="cuda")
        for i in range(0, N, 128): self.feat[i:i + 128] = enc(torch.from_numpy(np.array(D["rgb"][i:i + 128])))
        up = lambda a, dt=None: torch.from_numpy(np.array(a)).cuda().to(dt)
        self.depth, self.inst = (torch.cat([up(D[k][i:i + 2048]) for i in range(0, N, 2048)]) for k in ("depth", "inst")); self.K, self.T = up(D["K"]), up(D["T_wc"])
        self.scene, self.split, self.shelf, self.level = D["scene"], D["split"], D["level"] == 2, D["level"]; nobj = int(np.diff(np.append(D["scene_off"], len(D["obj_mass"]))).max()); S = len(D["seed"]); P = []
        for s in range(S):
            for p in sorted((RC.OUT / RC.LEVELS[D["level"][s]]).glob(f"label_{D['seed'][s]:07d}_*.json")):
                q = json.loads(p.read_text())
                for r in q["robots"]:
                    if "skip" not in r and r["cfg"]["family"] not in DROP: P.append((s, q["spot"], r))
        n = len(P); J, A, H, B = np.zeros((n, MAX_J, 9), np.float32), np.zeros((n, MAX_J), bool), np.zeros((n, 11), np.float32), np.zeros((n, 4), np.float32); self.lab, self.ratio = np.full((n, nobj), -1, np.int8), np.full((n, nobj), np.nan, np.float32)
        for k, (s, _, r) in enumerate(P):
            j = r["desc"]["joints"]; J[k, :len(j)] = j; A[k, :len(j)] = True; H[k] = r["desc"]["hand"]; B[k] = [*r["cfg"]["base_pos"], r["cfg"]["base_yaw"]]
            for x in r["rows"]: self.lab[k, x["i"]] = {"yes": 1, "far": 2}.get(x["st"], 0); self.ratio[k, x["i"]] = x["dist"] / r["far"]
        self.J, self.A, self.H, self.B, self.L = up(J), up(A), up(H), up(B), up(self.lab, torch.long); self.p_scene, self.p_spot = np.array([p[0] for p in P]), np.array([p[1] for p in P]); self.fam = np.array([p[2]["cfg"]["family"] for p in P]); self.shoulder = np.array([p[2]["shoulder"] for p in P]); self.dist = self.ratio * np.array([p[2]["far"] for p in P])[:, None]
        self.of = [np.flatnonzero(self.p_scene == s) for s in range(S)]; self.n_lab = nobj; print(f"{N} views, {n} robot placements, {(self.lab == 1).sum()} yes / {(self.lab == 0).sum()} no / {(self.lab == 2).sum()} far; on the GPU in {time.time() - t0:.0f} s", flush=True)

    def views(self, split):
        return np.flatnonzero((self.split[self.scene] == split) & np.array([len(self.of[s]) > 0 for s in self.scene]))

    def world(self, v):
        d = self.depth[v].float(); K = self.K[v]; n = d.shape[-1]; u = torch.arange(n, device="cuda") + .5; f = lambda a, b: K[:, a, b].view(-1, 1, 1)
        c = torch.stack([(u.view(1, 1, n) - f(0, 2)) * d / f(0, 0), (u.view(1, n, 1) - f(1, 2)) * d / f(1, 1), d], 1); T = self.T[v]
        return torch.einsum("bij,bjhw->bihw", T[:, :3, :3], c) + T[:, :3, 3, None, None], (d > 0).float()[:, None]

    def batch(self, v, p, noise=0., robot=None):
        """Views v paired with placements p. robot: take the arm description from these placements instead (to test that it matters)."""
        v, p = torch.as_tensor(v, device="cuda"), torch.as_tensor(p, device="cuda"); w, ok = self.world(v); w = w + noise * torch.randn_like(w); b = self.B[p]; c, s = b[:, 3].cos(), b[:, 3].sin(); z, o = torch.zeros_like(c), torch.ones_like(c)
        R = torch.stack([torch.stack([c, s, z], 1), torch.stack([-s, c, z], 1), torch.stack([z, z, o], 1)], 1); x = torch.einsum("bij,bjhw->bihw", R, w - b[:, :3, None, None]) * ok
        r = p if robot is None else torch.as_tensor(robot, device="cuda"); I = self.inst[v].long(); y = torch.gather(self.L[p], 1, (I - 1).clamp(min=0).flatten(1)).view_as(I); y = torch.where(I > 0, y, -1)
        return (self.feat[v].float(), x, ok, self.J[r], self.H[r], self.A[r]), I, y


def pool(v, I, y, K):
    """Mean of v over the pixels of every object: (mean, label, pixel count), each (P, K)."""
    P = len(I); key = (torch.arange(P, device=I.device).view(-1, 1, 1) * K + (I - 1).clamp(min=0))[y >= 0]; n = torch.zeros(P * K, device=I.device).index_add_(0, key, torch.ones_like(key, dtype=torch.float)); s = torch.zeros(P * K, device=I.device).index_add_(0, key, v[y >= 0].float())
    l = torch.full((P * K,), -1, device=I.device); l[key] = y[y >= 0]; return (s / n.clamp(min=1)).view(P, K), l.view(P, K), n.view(P, K)


def loss_fn(o, I, y, K):
    e, l, n = pool(F.binary_cross_entropy_with_logits(o.float(), (y == 1).float(), reduction="none"), I, y, K); w = (n >= MIN_PX) * torch.where(l == 2, FAR_W, 1.); return (e * w).sum() / w.sum().clamp(min=1)


@torch.no_grad()
def score(net, D, views, bs=64, max_views=0, swap=None):
    """One row per (view, robot, object in range or far): prob, label, distance / reach, shelf, held-out arm, placement, object."""
    net.eval(); rng = np.random.default_rng(0); views = views if not max_views or len(views) <= max_views else np.sort(rng.choice(views, max_views, replace=False)); V = np.concatenate([np.full(len(D.of[D.scene[v]]), v) for v in views]); P = np.concatenate([D.of[D.scene[v]] for v in views]); out = []
    for i in range(0, len(V), bs):
        x, I, y = D.batch(V[i:i + bs], P[i:i + bs], robot=None if swap is None else swap[P[i:i + bs]])
        with torch.autocast("cuda", dtype=torch.bfloat16): o = net(*x)
        m, l, n = (t.cpu().numpy() for t in pool(o.float(), I, y, D.n_lab)); a, k = np.nonzero((l >= 0) & (n >= MIN_PX)); p = P[i:i + bs][a]; out.append(np.stack([1 / (1 + np.exp(-m[a, k])), l[a, k], D.ratio[p, k], D.shelf[D.p_scene[p]], np.isin(D.fam[p], HELD_OUT), p, k, V[i:i + bs][a]], 1))
    net.train(); return np.concatenate(out)


def auroc(y, s):
    from scipy.stats import rankdata
    n = y.sum(); return float((rankdata(s)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))) if 0 < n < len(y) else float("nan")


def acc(y, p):
    """Accuracy, and accuracy with yes and no counting the same."""
    return float((y == p).mean()), float(np.mean([(p[y == c] == c).mean() for c in (False, True) if (y == c).any()]))


def cutoff(R, s, grid):
    """Cutoff on s with the best balanced accuracy, mean of the two groups."""
    R = R[R[:, 1] < 2]; s = s(R); return float(max(grid, key=lambda c: np.mean([acc(R[g, 1] == 1, s[g] > c)[1] for g in (R[:, 3] == 0, R[:, 3] == 1) if g.any()])))


def table(R, c_net, c_dist):
    far = R[R[:, 1] == 2]; R = R[R[:, 1] < 2]; L, res = [f"{'':34s}{'objects':>9s}{'blocked':>9s} | {'access network: acc.':>21s}{'balanced':>10s}{'AUROC':>7s} | {'distance: acc.':>15s}{'balanced':>10s}{'AUROC':>7s}"], {}
    for g, nm in enumerate(GROUPS):
        for h, w in ((None, "all arms"), (0, "training arms"), (1, "held-out arms")):
            S = R[(R[:, 3] == g) & ((R[:, 4] == h) if h is not None else True)]
            if len(S) < 20: continue
            y = S[:, 1] == 1; n, d = acc(y, S[:, 0] > c_net), acc(y, -S[:, 2] > -c_dist); r = [len(S), 1 - y.mean(), *n, auroc(y, S[:, 0]), *d, auroc(y, -S[:, 2])]; res[f"{nm}, {w}"] = [float(q) for q in r]
            L.append(f"{nm + ', ' + w:34s}{r[0]:9d}{100 * r[1]:8.0f}% | {100 * r[2]:20.1f}%{100 * r[3]:9.1f}%{r[4]:7.3f} | {100 * r[5]:14.1f}%{100 * r[6]:9.1f}%{r[7]:7.3f}")
    if len(far): L.append(f"objects out of range that the network calls reachable: {100 * (far[:, 0] > c_net).mean():.1f} %")
    return "\n".join(L), res


def draw(D, views, B, R, rng):
    """B views, half open surfaces and half shelves, with R robots each."""
    sh = D.shelf[D.scene[views]]; G = [g for g in (views[~sh], views[sh]) if len(g)]; v = np.concatenate([rng.choice(g, B // len(G)) for g in G]); p = np.concatenate([rng.choice(D.of[D.scene[x]], R, replace=len(D.of[D.scene[x]]) < R) for x in v]); return np.repeat(v, R), p


def train(net, D, views, steps, B, R, lr, every=None, noise=.003):
    """every: function(step) called after each 'epoch'; steps = total."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.05); warm = min(500, steps // 10); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * .5 * (1 + math.cos(math.pi * min(s, steps) / steps))); rng = np.random.default_rng(0); L = []
    for s in range(steps):
        x, I, y = D.batch(*draw(D, views, B, R, rng), noise=noise)
        with torch.autocast("cuda", dtype=torch.bfloat16): o = net(*x)
        l = loss_fn(o, I, y, D.n_lab); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); L.append(l.detach())
        if every: every(s + 1, L)
    return [float(q) for q in torch.stack(L)]


def smoke(D, out):
    t0 = time.time(); T = []; tr = D.views(0); V = np.concatenate([np.full(len(D.of[D.scene[v]]), v) for v in D.views(0)]); P = np.concatenate([D.of[D.scene[v]] for v in D.views(0)])
    # 1. geometry: closest visible pixel of an object to the shoulder, from depth + camera, against the distance in the label file (true shape: never clearly larger)
    e = []; e2 = []
    for i in range(0, len(V), 64):
        v, p = V[i:i + 64], P[i:i + 64]; (_, x, ok, J, *_), I, _ = D.batch(v, p); b = D.B[torch.as_tensor(p, device="cuda")]; c, s = b[:, 3].cos(), b[:, 3].sin(); sh = torch.tensor(D.shoulder[p], device="cuda", dtype=torch.float) - b[:, :3]; sh = torch.stack([c * sh[:, 0] + s * sh[:, 1], -s * sh[:, 0] + c * sh[:, 1], sh[:, 2]], 1)
        d = (x - sh[:, :, None, None]).norm(dim=1); f = I.float()[:, None]; inner = (F.max_pool2d(f, 5, 1, 2) == -F.max_pool2d(-f, 5, 1, 2))[:, 0]      # not the outline: depth is blended there
        for a in range(len(p)):
            for k in np.flatnonzero(D.lab[p[a]] >= 0):
                m = (I[a] == k + 1) & (ok[a, 0] > 0) & inner[a]
                if m.sum() >= 50: e.append(float(d[a][m].min()) - D.dist[p[a], k])
    e = np.array(e); T.append(("3D positions agree with the labels", np.median(np.abs(e)) < .04 and (e < -.03).mean() < .02, f"visible distance - true distance: median {100 * np.median(e):+.1f} cm, {100 * (e < -.03).mean():.1f} % impossible ({len(e)} checks)"))
    # 2. memorize
    torch.manual_seed(0); net = AccessNet().cuda(); torch.cuda.reset_peak_memory_stats(); steps = 1500; t1 = time.time(); L = train(net, D, tr, steps, 16, 4, 3e-4); sec = (time.time() - t1) / steps; mem = torch.cuda.max_memory_allocated() / 1e9
    R = score(net, D, tr); n = R[:, 1] < 2; a, b = acc(R[n, 1] == 1, R[n, 0] > .5); T += [("loss goes down", np.mean(L[-50:]) < .3 * np.mean(L[:20]), f"{np.mean(L[:20]):.3f} -> {np.mean(L[-50:]):.3f}"), ("memorizes 24 scenes", b > .95, f"balanced accuracy {100 * b:.1f} % on the scenes it trained on (needs > 95 %)")]
    # 3. does it use the robot? objects on which the two robots of a spot disagree; then give each robot the other one's description
    swap = np.arange(len(D.fam)); key = {}
    for k in range(len(D.fam)): key.setdefault((D.p_scene[k], D.p_spot[k]), []).append(k)
    for g in key.values():
        if len(g) == 2: swap[g[0]], swap[g[1]] = g[1], g[0]
    dis = lambda R: R[(R[:, 1] < 2) & np.array([D.lab[swap[int(p)], int(k)] in (0, 1) and D.lab[swap[int(p)], int(k)] != D.lab[int(p), int(k)] for p, k in R[:, 5:7]])]
    q = dis(R); w = dis(score(net, D, tr, swap=swap)); g, h = ((x[:, 0] > .5) == (x[:, 1] == 1) for x in (q, w)); T.append(("uses the robot description", g.mean() > .9 and h.mean() < g.mean() - .3, f"where two robots at one spot disagree ({len(q)} cases): {100 * g.mean():.0f} % right, {100 * h.mean():.0f} % with the descriptions swapped"))
    # 4. save and load
    torch.save(net.state_dict(), out / "smoke.pt"); n2 = AccessNet().cuda(); n2.load_state_dict(torch.load(out / "smoke.pt")); T.append(("saves and loads", np.allclose(score(n2, D, tr[:16])[:, 0], score(net, D, tr[:16])[:, 0], atol=1e-3), ""))
    c1, c2 = cutoff(R, lambda r: r[:, 0], np.linspace(.1, .9, 33)), -cutoff(R, lambda r: -r[:, 2], -np.linspace(.3, 1.05, 76)); Q = score(net, D, np.concatenate([D.views(1), D.views(2)])); print("\nresult table on 6 unseen scenes (only to show that it works: far too little data to mean anything)\n" + table(Q, c1, c2)[0])
    print(f"\nACCESS SMOKE TEST ({time.time() - t0:.0f} s)"); [print(f"  {'PASS' if ok else 'FAIL'}  {nm}  {x}") for nm, ok, x in T]; print(f"  speed {1000 * sec:.0f} ms per step (16 images x 4 robots), {mem:.0f} GB on the GPU with this small set"); return all(t[1] for t in T), sec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--force", default="", help="run folder of the force network"); ap.add_argument("--out", default="runs/reach_v1/access"); ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--images", type=int, default=16); ap.add_argument("--robots", type=int, default=4); ap.add_argument("--lr", type=float, default=3e-4); a = ap.parse_args()
    torch.manual_seed(0); run = M / (a.force or ("runs/room_v4/main_j" if a.smoke else "runs/reach_v1/force_mix")); D = Data(run, a.smoke)
    if a.smoke:
        out = M / "runs/reach_v1/smoke_access"; out.mkdir(parents=True, exist_ok=True); ok, sec = smoke(D, out); print(f"  full run at this speed: about {sec * a.steps / 60:.0f} min for {a.steps} steps, plus checks"); sys.exit(not ok)
    out = M / a.out; out.mkdir(parents=True, exist_ok=True); (out / "args.json").write_text(json.dumps(dict(vars(a), force=str(run)), indent=1)); net = AccessNet().cuda(); best = [0.]; t0 = time.time(); log = open(out / "log.jsonl", "w"); va = D.views(1); E = 1000

    def every(s, L):
        if s % E and s != a.steps: return
        R = score(net, D, va, max_views=800); R = R[R[:, 1] < 2]; A = [auroc(R[g, 1] == 1, R[g, 0]) for g in (R[:, 3] == 0, R[:, 3] == 1)]; r = dict(step=s, loss=float(torch.stack(L[-E:]).mean()), val_auroc_open=A[0], val_auroc_shelves=A[1], minutes=(time.time() - t0) / 60); r["saved"] = bool(np.mean(A) > best[0])
        if r["saved"]: best[0] = np.mean(A); torch.save(net.state_dict(), out / "best.pt")
        log.write(json.dumps(r) + "\n"); log.flush(); print(f"step {s}/{a.steps}  loss {r['loss']:.3f}  val AUROC open {A[0]:.3f} shelves {A[1]:.3f}{'  saved' if r['saved'] else ''}  {r['minutes']:.0f} min", flush=True)
    train(net, D, D.views(0), a.steps, a.images, a.robots, a.lr, every); net.load_state_dict(torch.load(out / "best.pt")); R = score(net, D, va); c1, c2 = cutoff(R, lambda r: r[:, 0], np.linspace(.1, .9, 33)), -cutoff(R, lambda r: -r[:, 2], -np.linspace(.3, 1.05, 76))
    Q = score(net, D, D.views(2)); np.save(out / "test_rows.npy", Q); T, res = table(Q, c1, c2); T = f"Access network on the test scenes. Cutoffs from val: P(reach) > {c1:.2f}; distance < {c2:.2f} x reach\n\n{T}\n"; (out / "results.txt").write_text(T); (out / "results.json").write_text(json.dumps(dict(cut_net=c1, cut_dist=c2, rows=res), indent=1)); print("\n" + T + f"\ndone in {(time.time() - t0) / 60:.0f} min")

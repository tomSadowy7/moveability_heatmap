"""Force heads: how the network's per-pixel output channels encode the push-force distribution.

cum        9 logits: P(min horizontal push to move <= LEVELS[k]). Loss: BCE on each threshold (the original head).
lognormal  3 channels: mu = mean of log F (F in N), s = log sigma, a = logit P(never).
             F | it moves ~ LogNormal(mu, sigma);   P(never) = sigmoid(a)  (anchored, static, or > any force)
           The labels come from a binary search over LEVELS, so each one is an interval (L_{k-1}, L_k] or
           "did not move at 200 N". The loss is the interval-censored negative log-likelihood:
             moved at level k:  -log[(1 - p_never) * (Phi(z_k) - Phi(z_{k-1}))],   z = (log L - mu) / sigma
             never / > 200 N:   -log[p_never + (1 - p_never) * (1 - Phi(z_200))]
experts    (and experts_free, see below) range experts with a learned router (room data, interval labels): a mixture of K log-normals
             channels: a = logit P(never) | K router logits | K raw means | K raw log sigmas
             expert k is a log-normal whose median is confined to its force range EXPERT_RANGES[k] (+- a margin);
             the router gives mixture weights pi_k (softmax). The model's force distribution is
               F | it moves ~ sum_k pi_k LogNormal(mu_k, sigma_k)
             and the loss is the interval-censored NLL of that mixture (learned / soft routing):
               moved:  -log[(1 - p_never) * sum_k pi_k (Phi(z_k,hi) - Phi(z_k,lo))]
               heavy:  -log[(1 - p_never) * sum_k pi_k (1 - Phi(z_k,lo))]
               fixed:  -log p_never
             Gradients: expert k gets its share by responsibility (how much of the label's likelihood it explains),
             the router is pushed toward the experts that explain the label best; no range targets are used.
             Prediction: median of the mixture (bisection); `router_acc` = how often the largest pi_k is the range
             the label lies in (a diagnostic only).
experts_free  the same mixture with unconstrained experts (a mixture density network): the router and experts find
             their own division of the force range. Experts start at FREE_INIT (0.1 / 1 / 10 N) only to break the
             symmetry. Evaluation reports each expert's share of pixels and the median true force it handles.
All heads are followed by the 2 probe logits, always the last two channels.

Every head can be turned into the same 9-level CDF (`cdf9`), so evaluation and plots work for both.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from force_net.data_tabletop import LEVELS

# expert force ranges in N: light household | medium household | heavy household + furniture
EXPERT_RANGES = ((0.02, 1.0), (1.0, 10.0), (10.0, 200.0))
EXPERT_MARGIN = 0.35                  # an expert's median may go this far (log units, x1.4) outside its range
K_EXPERTS = len(EXPERT_RANGES)
EXPERT_HEADS = ("experts", "experts_free")
FREE_INIT = (0.1, 1.0, 10.0)          # experts_free: starting medians (N), only to break the symmetry; not limits
HEADS = ("cum", "lognormal") + EXPERT_HEADS
N_FORCE = {"cum": 9, "lognormal": 3, "experts": 1 + 3 * K_EXPERTS, "experts_free": 1 + 3 * K_EXPERTS}
SIGMA_MIN = 0.05                      # in log-force units (about +-5%)
LOG_LEVELS = np.log(LEVELS)
LOG_BOTTOM = float(np.log(1e-3))      # lower edge of the lowest bin ("moved at 0.5 N" = F in (0, 0.5])
LOG_FLOOR = float(np.log(0.25))       # cum head: CDF is taken as 0 here when interpolating quantiles


def n_out(head: str) -> int:
    return N_FORCE[head] + 2


def init_head(model, head: str, offset: int = 0):
    """Start the lognormal head near a sensible prior: median 10 N, sigma ~ 1 (x2.7).
    offset: first output channel of this head (--target both puts the mass head at n_out(head))."""
    full = model.head[-1].bias.data
    if head == "lognormal":
        b = full[offset:]
        b[0] = float(np.log(10.0))
        b[1] = 0.0
        b[2] = 0.0
    elif head == "experts":                             # router uniform, each expert at its range centre, sigma ~1
        full[offset: offset + N_FORCE[head]] = 0.0
    elif head == "experts_free":                        # router uniform, experts spread out, sigma ~1
        b = full[offset:]
        b[: N_FORCE[head]] = 0.0
        b[1 + K_EXPERTS:1 + 2 * K_EXPERTS] = torch.tensor([float(np.log(f)) for f in FREE_INIT])


def expert_params(out, head: str = "experts"):
    """experts heads -> a (B,H,W), router logits (B,K,H,W), mu (B,K,H,W), sigma (B,K,H,W).
    experts: each mu confined to its range (EXPERT_RANGES +- margin); experts_free: mu unconstrained."""
    K = K_EXPERTS
    a = out[:, 0].float()
    router = out[:, 1:1 + K].float()
    sigma = SIGMA_MIN + torch.exp(out[:, 1 + 2 * K:1 + 3 * K].float().clamp(-6.0, 4.0))
    if head == "experts_free":
        return a, router, out[:, 1 + K:1 + 2 * K].float(), sigma
    lo = torch.tensor([np.log(r[0]) for r in EXPERT_RANGES], device=out.device).view(1, K, 1, 1) - EXPERT_MARGIN
    hi = torch.tensor([np.log(r[1]) for r in EXPERT_RANGES], device=out.device).view(1, K, 1, 1) + EXPERT_MARGIN
    mu = lo + (hi - lo) * torch.sigmoid(out[:, 1 + K:1 + 2 * K].float())
    return a, router, mu, sigma


def label_range(log_lo, log_hi, kind):
    """Index of the expert range a label belongs to (by the log-middle of its interval; heavy -> last)."""
    mid = torch.where(torch.isfinite(log_lo), (log_lo + log_hi) / 2, log_hi)
    mid = torch.where(kind == 1, torch.full_like(mid, 1e4), mid)
    edges = torch.tensor([np.log(r[1]) for r in EXPERT_RANGES[:-1]], device=mid.device)
    return torch.bucketize(torch.nan_to_num(mid, nan=0.0, posinf=1e4, neginf=-1e4), edges)


def never_logit(out, head: str):
    """logit P(never) for any room head."""
    return out[:, 0].float() if head in EXPERT_HEADS else out[:, 2].float()


def _mixture_cdf(log_f, router, mu, sigma):
    """P(F <= exp(log_f) | moves) under the mixture; log_f (B,H,W) or (B,J,H,W), broadcast against the experts."""
    pi = torch.softmax(router, 1)
    if log_f.dim() == 3:
        return (pi * torch.special.ndtr((log_f.unsqueeze(1) - mu) / sigma)).sum(1)
    z = (log_f.unsqueeze(2) - mu.unsqueeze(1)) / sigma.unsqueeze(1)             # (B, J, K, H, W)
    return (pi.unsqueeze(1) * torch.special.ndtr(z)).sum(2)


def lognormal_params(out):
    mu = out[:, 0].float()
    sigma = SIGMA_MIN + torch.exp(out[:, 1].float().clamp(-6.0, 4.0))
    a = out[:, 2].float()
    return mu, sigma, a


def cdf9(out, head: str):
    """P(moves at <= LEVELS[k]) for k = 0..8, shape (B, 9, H, W), as float32."""
    if head == "cum":
        return torch.sigmoid(out[:, :9].float())
    if head in EXPERT_HEADS:
        a, router, mu, sigma = expert_params(out, head)
        L = torch.as_tensor(LOG_LEVELS, dtype=torch.float32, device=out.device).view(1, 9, 1, 1)
        return torch.sigmoid(-a).unsqueeze(1) * _mixture_cdf(L.expand(out.shape[0], 9, *out.shape[-2:]), router, mu, sigma)
    mu, sigma, a = lognormal_params(out)
    L = torch.as_tensor(LOG_LEVELS, dtype=torch.float32, device=out.device).view(1, 9, 1, 1)
    z = (L - mu.unsqueeze(1)) / sigma.unsqueeze(1)
    return torch.sigmoid(-a).unsqueeze(1) * torch.special.ndtr(z)


def _log_interval(z_lo, z_hi):
    """log(Phi(z_hi) - Phi(z_lo)), computed on the side of the distribution where it is accurate."""
    flip = z_lo > 0
    hi = torch.where(flip, -z_lo, z_hi)
    lo = torch.where(flip, -z_hi, z_lo)
    return torch.log((torch.special.ndtr(hi) - torch.special.ndtr(lo)).clamp_min(1e-12))


def force_loss(out, cls, weight, head: str):
    """Per-pixel force loss, weighted mean over pixels. cls: (B,H,W) in -1..9; weight: (B,H,W), 0 = ignore."""
    if head == "cum":
        k = torch.arange(9, device=out.device).view(1, 9, 1, 1)
        tgt = (cls.unsqueeze(1) <= k).float()
        nll = F.binary_cross_entropy_with_logits(out[:, :9].float(), tgt, reduction="none").sum(1)
    else:
        mu, sigma, a = lognormal_params(out)
        L = torch.as_tensor(LOG_LEVELS, dtype=torch.float32, device=out.device)
        c = cls.long().clamp(0, 9)                      # sky (-1) has weight 0; any finite value works
        log_hi = L[c.clamp(max=8)]
        log_lo = torch.where(c > 0, L[(c - 1).clamp(min=0)], torch.full_like(log_hi, LOG_BOTTOM))
        nll_moved = -(F.logsigmoid(-a) + _log_interval((log_lo - mu) / sigma, (log_hi - mu) / sigma))
        z_top = (L[8] - mu) / sigma
        nll_never = -torch.logaddexp(F.logsigmoid(a), F.logsigmoid(-a) + torch.special.log_ndtr(-z_top))
        nll = torch.where(c == 9, nll_never, nll_moved)
    return (nll * weight).sum() / (weight.sum() + 1e-6)


def force_loss_interval(out, log_lo, log_hi, kind, weight):
    """lognormal head with explicit labels (room_v2): kind 0 = moved in (lo, hi] (log N; lo may be -inf),
    1 = heavy (free, did not move at exp(log_lo)), 2 = fixed (furniture / anchored). Weighted mean over pixels.

      moved:  -log[(1 - p_never) * (Phi(z_hi) - Phi(z_lo))]
      heavy:  -log[(1 - p_never) * (1 - Phi(z_lo))]        the gate must not explain a free object
      fixed:  -log p_never
    """
    mu, sigma, a = lognormal_params(out)
    lo = torch.where(torch.isfinite(log_lo), log_lo, torch.full_like(log_lo, LOG_BOTTOM))
    hi = torch.where(torch.isfinite(log_hi), log_hi, torch.full_like(log_hi, float(np.log(1e4))))
    z_lo, z_hi = (lo - mu) / sigma, (hi - mu) / sigma
    nll_moved = -(F.logsigmoid(-a) + _log_interval(z_lo, z_hi))
    nll_heavy = -(F.logsigmoid(-a) + torch.special.log_ndtr(-z_lo))
    nll_fixed = -F.logsigmoid(a)
    nll = torch.where(kind == 0, nll_moved, torch.where(kind == 1, nll_heavy, nll_fixed))
    return (nll * weight).sum() / (weight.sum() + 1e-6)


def experts_loss_interval(out, log_lo, log_hi, kind, weight, head: str = "experts"):
    """experts heads, room labels: interval-censored NLL of the mixture (see module doc). Weighted mean over pixels."""
    a, router, mu, sigma = expert_params(out, head)
    log_pi = torch.log_softmax(router, 1)
    lo = torch.where(torch.isfinite(log_lo), log_lo, torch.full_like(log_lo, LOG_BOTTOM)).unsqueeze(1)
    hi = torch.where(torch.isfinite(log_hi), log_hi, torch.full_like(log_hi, float(np.log(1e4)))).unsqueeze(1)
    z_lo, z_hi = (lo - mu) / sigma, (hi - mu) / sigma
    ll_moved = torch.logsumexp(log_pi + _log_interval(z_lo, z_hi), 1)            # log sum_k pi_k P_k(lo < F <= hi)
    ll_heavy = torch.logsumexp(log_pi + torch.special.log_ndtr(-z_lo), 1)        # log sum_k pi_k P_k(F > lo)
    nll_moved = -(F.logsigmoid(-a) + ll_moved)
    nll_heavy = -(F.logsigmoid(-a) + ll_heavy)
    nll_fixed = -F.logsigmoid(a)
    nll = torch.where(kind == 0, nll_moved, torch.where(kind == 1, nll_heavy, nll_fixed))
    return (nll * weight).sum() / (weight.sum() + 1e-6)


def interval_loss(out, log_lo, log_hi, kind, weight, head: str):
    if head in EXPERT_HEADS:
        return experts_loss_interval(out, log_lo, log_hi, kind, weight, head)
    return force_loss_interval(out, log_lo, log_hi, kind, weight)


def _cum_quantile(P, q):
    """cum head: force where the 9-level CDF first reaches q, log-interpolated (numpy, P is N,9,H,W)."""
    hit = P >= q
    has = hit.any(1)
    k = hit.argmax(1)
    p_hi = np.take_along_axis(P, k[:, None], 1)[:, 0]
    km1 = np.maximum(k - 1, 0)
    p_lo = np.where(k > 0, np.take_along_axis(P, km1[:, None], 1)[:, 0], 0.0)
    l_hi = LOG_LEVELS[k]
    l_lo = np.where(k > 0, LOG_LEVELS[km1], LOG_FLOOR)
    t = np.clip((q - p_lo) / np.maximum(p_hi - p_lo, 1e-6), 0, 1)
    return np.where(has, np.exp(l_lo + t * (l_hi - l_lo)), np.nan)


@torch.no_grad()
def quantile_force(out, q: float, head: str):
    """Force (N) at which P(moves at <= F) reaches q. NaN where that is above 200 N or never.

    For the lognormal head this is exact and continuous: F_q = exp(mu + sigma * Phi^-1(q / (1 - p_never))).
    """
    if head == "cum":
        P = np.maximum.accumulate(cdf9(out, head).cpu().numpy(), axis=1)
        return _cum_quantile(P, q)
    if head in EXPERT_HEADS:
        a, router, mu, sigma = expert_params(out, head)
        r = (q / torch.sigmoid(-a)).clamp(max=1.0)
        lo = torch.full_like(a, float(np.log(1e-3)))
        hi = torch.full_like(a, float(np.log(1e4)))
        for _ in range(40):                                # mixture CDF is monotone: bisection to ~1e-11 in log F
            mid = (lo + hi) / 2
            below = _mixture_cdf(mid, router, mu, sigma) < r
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        f = torch.exp((lo + hi) / 2)
        ok = (r < 1) & (f <= float(LEVELS[-1]))
        return torch.where(ok, f, torch.full_like(f, float("nan"))).cpu().numpy()
    mu, sigma, a = lognormal_params(out)
    r = q / torch.sigmoid(-a)                           # required Phi value inside the "moves" part
    z = torch.special.ndtri(r.clamp(1e-6, 1 - 1e-6))
    f = torch.exp(mu + sigma * z)
    ok = (r < 1) & (f <= float(LEVELS[-1]))
    return torch.where(ok, f, torch.full_like(f, float("nan"))).cpu().numpy()

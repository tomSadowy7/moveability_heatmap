import torch
import torch.nn.functional as F

from . import fmha  # noqa: F401  (xops.fmha.BlockDiagonalMask)
from .fmha import BlockDiagonalMask


def _sdpa(q, k, v):
    # [B, N, H, C] -> [B, H, N, C] for torch, and back; softmax scale 1/sqrt(C) as in xformers
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2)


def memory_efficient_attention(q, k, v, attn_bias=None, p=0.0, scale=None, **kwargs):
    if p != 0.0 or scale is not None or kwargs:
        raise NotImplementedError("shim supports only plain attention (no dropout / custom scale)")
    if attn_bias is None:
        return _sdpa(q, k, v)
    if not isinstance(attn_bias, BlockDiagonalMask):
        raise NotImplementedError(f"shim does not support attn_bias {type(attn_bias)}")
    assert q.shape[0] == 1, "BlockDiagonalMask expects a single concatenated sequence (B = 1)"
    out = torch.empty(q.shape[:3] + (v.shape[-1],), dtype=q.dtype, device=q.device)
    qs = ks = 0
    for ql, kl in zip(attn_bias.q_seqlen, attn_bias.kv_seqlen):
        out[:, qs:qs + ql] = _sdpa(q[:, qs:qs + ql], k[:, ks:ks + kl], v[:, ks:ks + kl])
        qs += ql
        ks += kl
    return out

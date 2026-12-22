"""Minimal stand-in for the two xformers calls VoMP makes (third_party/vomp), implemented exactly with PyTorch's
scaled_dot_product_attention, so VoMP runs on this GPU without an xformers build for our PyTorch/CUDA. Put the parent
folder (baselines/force/vomp_shims) first on PYTHONPATH and set ATTN_BACKEND=xformers.

Covered: xformers.ops.memory_efficient_attention(q, k, v, attn_bias=None) with q, k, v as [B, N, H, C], and
xformers.ops.fmha.BlockDiagonalMask.from_seqlens(q_seqlen, kv_seqlen=None): attention only within consecutive
blocks of the (B = 1) sequence. Anything else raises NotImplementedError."""

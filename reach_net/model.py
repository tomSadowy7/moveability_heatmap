"""Access network: for one image and one robot arm, the probability per pixel that the arm can get to the object there.

Image side (once per image): patch features of the force network's DINOv2 encoder, frozen.
Robot side: one token per joint (position, axis, limits, thickness) + one for the hand, all in the robot's base frame.
Geometry (per image and robot): where every pixel lies in that base frame (from depth), through a small CNN.
Patches = image features + geometry -> 4 blocks of (attention among patches, attention to the robot tokens, MLP) -> upsampled to pixels."""
import torch, torch.nn as nn, torch.nn.functional as F
MAX_J = 7


class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h, self.q, self.kv, self.o = h, nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def forward(self, x, y=None, mask=None):
        y = x if y is None else y; B, N, D = x.shape; f = lambda t: t.view(B, -1, self.h, D // self.h).transpose(1, 2); k, v = self.kv(y).chunk(2, -1)
        return self.o(F.scaled_dot_product_attention(f(self.q(x)), f(k), f(v), attn_mask=None if mask is None else mask[:, None, None]).transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, d, h, cross=True):
        super().__init__(); self.n1, self.a = nn.LayerNorm(d), Attn(d, h); self.n3, self.m = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        if cross: self.n2, self.c = nn.LayerNorm(d), Attn(d, h)

    def forward(self, x, r=None, mask=None):
        if r is None: x = x + self.a(self.n1(x), mask=mask)
        else: x = x + self.a(self.n1(x)); x = x + self.c(self.n2(x), r, mask)
        return x + self.m(self.n3(x))


def conv(a, b, s=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, 1), nn.GroupNorm(8, b), nn.GELU())


class AccessNet(nn.Module):
    def __init__(self, d=256, heads=8, blocks=4, feat=384):
        super().__init__(); G = 5                                # x, y, z in the base frame, distance to the first joint, depth valid
        self.g1, self.g2, self.g3 = nn.Sequential(conv(G, 32, 2), conv(32, 32)), nn.Sequential(conv(32, 64, 2), conv(64, 64)), nn.Sequential(conv(64, 128, 2), conv(128, d))
        self.img = nn.Sequential(nn.LayerNorm(feat), nn.Linear(feat, d)); self.pos = nn.Sequential(nn.Linear(3 + 3 * 12, d), nn.GELU(), nn.Linear(d, d))
        self.joint, self.hand = (nn.Sequential(nn.Linear(n, d), nn.GELU(), nn.Linear(d, d)) for n in (9, 11)); self.order = nn.Parameter(.02 * torch.randn(MAX_J + 1, d))
        self.rob = nn.ModuleList([Block(d, heads, cross=False) for _ in range(2)]); self.blocks = nn.ModuleList([Block(d, heads) for _ in range(blocks)]); self.norm, self.rn = nn.LayerNorm(d), nn.LayerNorm(d)
        self.u1, self.u2, self.u3 = conv(d + 64, 128), conv(128 + 32, 64), conv(64 + G, 32); self.out = nn.Conv2d(32, 1, 1)

    def forward(self, feat, pts, valid, joints, hand, mask):
        """feat (P, 1024, 384), pts (P, 3, 256, 256) in the base frame in m, valid (P, 1, 256, 256), joints (P, 7, 9), hand (P, 11), mask (P, 7)."""
        P = len(pts); r = (pts - joints[:, 0, :3, None, None]).norm(dim=1, keepdim=True); g = torch.cat([pts, r, torch.ones_like(valid)], 1) * valid
        s1 = self.g1(g); s2 = self.g2(s1); s3 = self.g3(s2); H = s3.shape[-1]
        w = F.adaptive_avg_pool2d(valid, H); c = (F.adaptive_avg_pool2d(pts * valid, H) / w.clamp(min=1e-3)).flatten(2).transpose(1, 2); a = c[..., None] * (2. ** torch.arange(6, device=c.device)) * 2
        x = self.img(feat) + s3.flatten(2).transpose(1, 2) + self.pos(torch.cat([c, a.sin().flatten(2), a.cos().flatten(2)], -1))
        t = torch.cat([self.joint(joints), self.hand(hand)[:, None]], 1) + self.order; m = F.pad(mask, (0, 1), value=True)
        for b in self.rob: t = b(t, mask=m)
        t = self.rn(t)
        for b in self.blocks: x = b(x, t, m)
        y = self.norm(x).transpose(1, 2).reshape(P, -1, H, H); up = lambda q: F.interpolate(q, scale_factor=2, mode="bilinear", align_corners=False)
        return self.out(self.u3(torch.cat([up(self.u2(torch.cat([up(self.u1(torch.cat([up(y), s2], 1))), s1], 1))), g], 1)))[:, 0]

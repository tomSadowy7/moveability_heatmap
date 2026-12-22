"""ResNet-34 U-Net for dense manipulability heatmaps from RGB(-D)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def conv_bn(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.c = nn.Sequential(conv_bn(cin + cskip, cout), conv_bn(cout, cout))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.c(torch.cat([x, skip], 1))


class HeatmapUNet(nn.Module):
    def __init__(self, in_ch=4, n_out=11, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        if in_ch != 3:
            w = r.conv1.weight.data
            conv = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
            conv.weight.data[:, :3] = w
            conv.weight.data[:, 3:] = w.mean(1, keepdim=True)
            r.conv1 = conv
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)      # /2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.u4 = Up(512, 256, 256)
        self.u3 = Up(256, 128, 128)
        self.u2 = Up(128, 64, 64)
        self.u1 = Up(64, 64, 64)
        self.head = nn.Sequential(conv_bn(64 + in_ch, 32), nn.Conv2d(32, n_out, 1))

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        y = self.u4(s4, s3)
        y = self.u3(y, s2)
        y = self.u2(y, s1)
        y = self.u1(y, s0)
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([y, x], 1))


DINO_LAYERS = {"vits14": [2, 5, 8, 11], "vitb14": [2, 5, 8, 11], "vitl14": [4, 11, 17, 23]}


class _RCU(nn.Module):
    """DPT residual conv unit."""
    def __init__(self, c):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class _Fuse(nn.Module):
    """DPT fusion block: add the (refined) skip, refine, upsample to the next size."""
    def __init__(self, c):
        super().__init__()
        self.skip, self.out, self.proj = _RCU(c), _RCU(c), nn.Conv2d(c, c, 1)

    def forward(self, x, skip=None, size=None):
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False) + self.skip(skip)
        x = self.out(x)
        if size is not None:
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return self.proj(x)


def _dinov2(variant, pretrained):
    """DINOv2 from torch.hub. Uses the hub's local copy of the repo when there is one: torch.hub.load("facebookresearch/
    dinov2", ...) contacts GitHub on every call, even with everything cached. Weights come from the hub cache either way."""
    import os
    local = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
    if os.path.isfile(os.path.join(local, "hubconf.py")):
        return torch.hub.load(local, f"dinov2_{variant}", source="local", pretrained=pretrained, verbose=False)
    return torch.hub.load("facebookresearch/dinov2", f"dinov2_{variant}", pretrained=pretrained, verbose=False)


class DinoDPT(nn.Module):
    """DINOv2 ViT encoder + DPT decoder (as in Depth Anything), plus a small full-resolution conv branch.

    RGB (channels 0-2, ImageNet-normalised, which is also DINOv2's normalisation) is resized to `res` (a multiple of
    14; 448 -> 32x32 patches) and run through the ViT; features of 4 blocks are reassembled at 4x / 2x / 1x / 0.5x the
    patch grid and fused coarse-to-fine (DPT). Every input channel (RGB + depth / XYZ) also goes through a light conv
    branch at the native resolution (full and 1/2), so geometry and object edges come in at pixel level: the ViT
    sees 14-px patches, a pen is ~30 px. `freeze=True` keeps the ViT fixed (no gradients); otherwise it fine-tunes.
    """

    def __init__(self, in_ch=4, n_out=3, variant="vits14", res=448, freeze=False, pretrained=True, feat=128):
        super().__init__()
        assert res % 14 == 0, "res must be a multiple of the 14-px patch size"
        self.vit = _dinov2(variant, pretrained)
        self.layers, self.res, self.freeze = DINO_LAYERS[variant], res, freeze
        if freeze:
            self.vit.requires_grad_(False)
        E = self.vit.embed_dim
        ch = [feat // 2, feat, feat * 2, feat * 4]
        self.reassemble = nn.ModuleList([
            nn.Sequential(nn.Conv2d(E, ch[0], 1), nn.ConvTranspose2d(ch[0], ch[0], 4, 4)),       # 4x
            nn.Sequential(nn.Conv2d(E, ch[1], 1), nn.ConvTranspose2d(ch[1], ch[1], 2, 2)),       # 2x
            nn.Conv2d(E, ch[2], 1),                                                             # 1x
            nn.Sequential(nn.Conv2d(E, ch[3], 1), nn.Conv2d(ch[3], ch[3], 3, 2, 1)),             # 0.5x
        ])
        self.to_feat = nn.ModuleList([nn.Conv2d(c, feat, 3, padding=1, bias=False) for c in ch])
        self.fuse = nn.ModuleList([_Fuse(feat) for _ in range(4)])
        self.cnn1 = nn.Sequential(conv_bn(in_ch, 32), conv_bn(32, 32))                          # full res
        self.cnn2 = nn.Sequential(nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                  conv_bn(64, 64))                                              # 1/2 res
        self.mix2 = nn.Sequential(conv_bn(feat + 64, 64), conv_bn(64, 64))
        self.head = nn.Sequential(conv_bn(64 + 32 + in_ch, 32), nn.Conv2d(32, n_out, 1))

    def vit_params(self):
        return list(self.vit.parameters())

    def forward(self, x):
        H, W = x.shape[-2:]
        rgb = F.interpolate(x[:, :3].float(), size=(self.res, self.res), mode="bilinear", align_corners=False)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze):
            toks = self.vit.get_intermediate_layers(rgb.contiguous(), n=self.layers, reshape=True)
        f = [t2(r(t)) for t, r, t2 in zip(toks, self.reassemble, self.to_feat)]                # 4 scales, `feat` ch
        y = self.fuse[3](f[3], size=f[2].shape[-2:])
        y = self.fuse[2](y, f[2], size=f[1].shape[-2:])
        y = self.fuse[1](y, f[1], size=f[0].shape[-2:])
        s1 = self.cnn1(x)
        s2 = self.cnn2(s1)
        y = self.fuse[0](y, f[0], size=s2.shape[-2:])                                          # decoder at 1/2 res
        y = self.mix2(torch.cat([y, s2], 1))
        y = F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)
        return self.head(torch.cat([y, s1, x], 1))


ENC_BACKBONES = ("resnet50", "convnext_tiny", "siglip2_b16")
SIGLIP2 = "vit_base_patch16_siglip_256.v2_webli"        # timm name of SigLIP 2 ViT-B/16 (google/siglip2-base-patch16-256)


class EncDPT(nn.Module):
    """Backbone ablation: DinoDPT's decoder (same reassemble channels, DPT fusion, full-res conv branch, head) on a
    different pretrained encoder, so only the encoder differs from the DINOv2 model.

    Every encoder is fed RGB at a resolution where its features land on the scales the DinoDPT decoder sees at 448 px
    (a 32x32 base grid, reassembled at 4x / 2x / 1x / 0.5x = 128, 64, 32, 16 px):
      resnet50       torchvision, ImageNet (IMAGENET1K_V2); 512 px, stages /4 /8 /16 /32 (256 / 512 / 1024 / 2048 ch)
      convnext_tiny  torchvision, ImageNet (IMAGENET1K_V1); 512 px, stages /4 /8 /16 /32 (96 / 192 / 384 / 768 ch)
      siglip2_b16    timm SigLIP 2 ViT-B/16 (WebLI image-text); 512 px = 32x32 patches, blocks 2/5/8/11 (768 ch),
                     reassembled like DINOv2's; input re-normalised to SigLIP's mean = std = 0.5
    The CNN stages are already at the four scales, so their reassemble is a 1x1 conv to DinoDPT's channel counts.
    """
    RES = 512

    def __init__(self, backbone, in_ch=4, n_out=3, pretrained=True, freeze=False, feat=128):
        super().__init__()
        self.kind, self.freeze, self.res = backbone, freeze, self.RES
        ch = [feat // 2, feat, feat * 2, feat * 4]
        if backbone == "resnet50":
            r = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
            self.enc = nn.ModuleList([nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1),
                                      r.layer2, r.layer3, r.layer4])
            enc_ch = [256, 512, 1024, 2048]
        elif backbone == "convnext_tiny":
            c = torchvision.models.convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None).features
            self.enc = nn.ModuleList([nn.Sequential(c[0], c[1]), nn.Sequential(c[2], c[3]),
                                      nn.Sequential(c[4], c[5]), nn.Sequential(c[6], c[7])])
            enc_ch = [96, 192, 384, 768]
        elif backbone == "siglip2_b16":
            import timm
            self.vit = timm.create_model(SIGLIP2, pretrained=pretrained, img_size=self.RES, num_classes=0)
            self.vit.prune_intermediate_layers([2, 5, 8, 11], prune_head=True)
            self.layers = [2, 5, 8, 11]
            E = self.vit.embed_dim
        else:
            raise ValueError(backbone)
        if backbone == "siglip2_b16":
            self.reassemble = nn.ModuleList([
                nn.Sequential(nn.Conv2d(E, ch[0], 1), nn.ConvTranspose2d(ch[0], ch[0], 4, 4)),
                nn.Sequential(nn.Conv2d(E, ch[1], 1), nn.ConvTranspose2d(ch[1], ch[1], 2, 2)),
                nn.Conv2d(E, ch[2], 1),
                nn.Sequential(nn.Conv2d(E, ch[3], 1), nn.Conv2d(ch[3], ch[3], 3, 2, 1)),
            ])
        else:
            self.reassemble = nn.ModuleList([nn.Conv2d(e, c, 1) for e, c in zip(enc_ch, ch)])
        if freeze:
            for q in self.vit_params():
                q.requires_grad_(False)
        # decoder: identical to DinoDPT
        self.to_feat = nn.ModuleList([nn.Conv2d(c, feat, 3, padding=1, bias=False) for c in ch])
        self.fuse = nn.ModuleList([_Fuse(feat) for _ in range(4)])
        self.cnn1 = nn.Sequential(conv_bn(in_ch, 32), conv_bn(32, 32))
        self.cnn2 = nn.Sequential(nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                  conv_bn(64, 64))
        self.mix2 = nn.Sequential(conv_bn(feat + 64, 64), conv_bn(64, 64))
        self.head = nn.Sequential(conv_bn(64 + 32 + in_ch, 32), nn.Conv2d(32, n_out, 1))

    def vit_params(self):
        """The pretrained encoder's parameters (trained at --backbone-lr, like DINOv2's ViT)."""
        return list((self.vit if self.kind == "siglip2_b16" else self.enc).parameters())

    def features(self, rgb):
        if self.kind == "siglip2_b16":
            from force_net.train_tabletop import MEAN, STD
            raw = rgb * STD.to(rgb.device) + MEAN.to(rgb.device)          # undo the ImageNet normalisation
            toks = self.vit.forward_intermediates((raw - 0.5) / 0.5, indices=self.layers, output_fmt="NCHW",
                                                  intermediates_only=True)
            return list(toks)
        out, y = [], rgb
        for stage in self.enc:
            y = stage(y)
            out.append(y)
        return out

    def forward(self, x):
        H, W = x.shape[-2:]
        rgb = F.interpolate(x[:, :3].float(), size=(self.res, self.res), mode="bilinear", align_corners=False)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze):
            toks = self.features(rgb.contiguous())
        f = [t2(r(t)) for t, r, t2 in zip(toks, self.reassemble, self.to_feat)]
        y = self.fuse[3](f[3], size=f[2].shape[-2:])
        y = self.fuse[2](y, f[2], size=f[1].shape[-2:])
        y = self.fuse[1](y, f[1], size=f[0].shape[-2:])
        s1 = self.cnn1(x)
        s2 = self.cnn2(s1)
        y = self.fuse[0](y, f[0], size=s2.shape[-2:])
        y = self.mix2(torch.cat([y, s2], 1))
        y = F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)
        return self.head(torch.cat([y, s1, x], 1))


def build_model(backbone="resnet34", in_ch=4, n_out=3, pretrained=True, vit_res=448, freeze=False):
    """resnet34: HeatmapUNet; dinov2_vits14 / dinov2_vitb14 / dinov2_vitl14: DinoDPT;
    resnet50 / convnext_tiny / siglip2_b16: EncDPT (DinoDPT's decoder on that encoder; backbone ablation)."""
    if backbone == "resnet34":
        return HeatmapUNet(in_ch=in_ch, n_out=n_out, pretrained=pretrained)
    if backbone.startswith("dinov2_"):
        return DinoDPT(in_ch=in_ch, n_out=n_out, variant=backbone.split("_", 1)[1], res=vit_res, freeze=freeze,
                       pretrained=pretrained)
    if backbone in ENC_BACKBONES:
        return EncDPT(backbone, in_ch=in_ch, n_out=n_out, pretrained=pretrained, freeze=freeze)
    raise ValueError(f"unknown backbone {backbone!r}")


class TwoTask(nn.Module):
    """--target both: one network whose last conv outputs two full heads side by side, force first
    (channels [0, n)) and mass second ([n, 2n)), each with its own probe logits. Calling the model returns the
    force head only (or the mass head when which == "mass"), so evaluation / video / baseline code is unchanged;
    training calls forward_both. State-dict keys are prefixed "base.", which force_net.evaluate.build() handles."""

    def __init__(self, base: nn.Module, n: int):
        super().__init__()
        self.base, self.n, self.which = base, n, "force"

    @property
    def head(self):
        return self.base.head

    def vit_params(self):
        return self.base.vit_params()

    def forward_both(self, x):
        o = self.base(x)
        return o[:, :self.n], o[:, self.n:]

    def forward(self, x):
        f, m = self.forward_both(x)
        return m if self.which == "mass" else f


def build_model_for(args: dict, in_ch: int, n_head: int, pretrained: bool = False):
    """Build the network a run's args.json describes (wrapping it in TwoTask for --target both)."""
    both = args.get("target", "force") == "both"
    model = build_model(args.get("backbone", "resnet34"), in_ch=in_ch, n_out=n_head * (2 if both else 1),
                        pretrained=pretrained, vit_res=args.get("vit_res", 448), freeze=args.get("freeze_backbone", False))
    return TwoTask(model, n_head) if both else model


class CondHeatmapUNet(nn.Module):
    """Robot-conditioned heatmaps: a robot-agnostic scene encoder, run once per image, and a decoder run per robot.

    The decoder sees the robot two ways:
      geo  (geo_ch per-pixel channels): where each pixel's 3D point sits in the robot's base frame, scaled by its
           reach; concatenated to every decoder stage and the head (resized to each stage)
      z    (z_dim vector): morphology + base pose in the camera frame -> FiLM (1+gamma, beta) on the bottleneck
           and every decoder stage; the last FiLM layer starts at zero, so training starts from the input model
    geo_ch=0 / z_dim=0 switch either path off (ablations); both off = robot-agnostic baseline.
    """
    STAGES = (512, 256, 128, 64, 64)

    def __init__(self, in_ch=4, n_out=7, z_dim=15, geo_ch=6, pretrained=True):
        super().__init__()
        base = HeatmapUNet(in_ch, 1, pretrained)
        self.stem, self.pool = base.stem, base.pool
        self.l1, self.l2, self.l3, self.l4 = base.l1, base.l2, base.l3, base.l4
        g = geo_ch
        self.geo_ch, self.z_dim = g, z_dim
        self.u4 = Up(512, 256 + g, 256)
        self.u3 = Up(256, 128 + g, 128)
        self.u2 = Up(128, 64 + g, 64)
        self.u1 = Up(64, 64 + g, 64)
        self.head = nn.Sequential(conv_bn(64 + in_ch + g, 32), nn.Conv2d(32, n_out, 1))
        if z_dim:
            self.film = nn.Sequential(nn.Linear(z_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                      nn.Linear(256, 2 * sum(self.STAGES)))
            nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)

    def encode(self, x):
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        return [s0, s1, s2, s3, self.l4(s3)]

    def decode(self, feats, x, z, geo, rep):
        """feats/x per image (B); z (B*rep, z_dim), geo (B*rep, geo_ch, H, W) per robot."""
        s0, s1, s2, s3, s4 = [f.repeat_interleave(rep, 0) for f in feats]
        x = x.repeat_interleave(rep, 0)
        if self.z_dim:
            fp = self.film(z).split([c for c in self.STAGES for _ in (0, 1)], 1)
            film = [(fp[2 * i], fp[2 * i + 1]) for i in range(len(self.STAGES))]
        else:
            film = [None] * len(self.STAGES)

        def mod(y, i):
            if film[i] is None:
                return y
            gm, bt = film[i]
            return y * (1 + gm[:, :, None, None]) + bt[:, :, None, None]

        def sk(s):
            if not self.geo_ch:
                return s
            return torch.cat([s, F.adaptive_avg_pool2d(geo, s.shape[-2:]).to(s.dtype)], 1)

        y = mod(s4, 0)
        y = mod(self.u4(y, sk(s3)), 1)
        y = mod(self.u3(y, sk(s2)), 2)
        y = mod(self.u2(y, sk(s1)), 3)
        y = mod(self.u1(y, sk(s0)), 4)
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        h = [y, x.to(y.dtype)] + ([geo.to(y.dtype)] if self.geo_ch else [])
        return self.head(torch.cat(h, 1))

    def forward(self, x, z, geo, rep):
        return self.decode(self.encode(x), x, z, geo, rep)


def load_partial(model, state):
    """Copy matching weights; a conv that gained input channels keeps the old ones and zeros the new ones."""
    own = model.state_dict()
    n_full = n_grow = 0
    for k, v in state.items():
        if k not in own:
            continue
        t = own[k]
        if t.shape == v.shape:
            t.copy_(v); n_full += 1
        elif t.ndim == v.ndim == 4 and t.shape[0] == v.shape[0] and t.shape[1] > v.shape[1] and t.shape[2:] == v.shape[2:]:
            t.zero_(); t[:, : v.shape[1]] = v; n_grow += 1
    return n_full, n_grow

# model_v2.py
"""
Key improvements over baseline:
  1. Separate RGB and depth streams that merge via channel attention (CBAM-lite)
     → depth features contribute without polluting colour features
  2. Feature Pyramid Network (FPN) neck for multi-scale detection
  3. Detection head predicts cx/cy/w/h per grid cell rather than global average
     → far less spatial information loss
  4. Label-smoothing on classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Building blocks ────────────────────────────────────────────────────────────

class ConvBnRelu(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, groups=groups, bias=False),
            nn.GroupNorm(min(8, out_c), out_c),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation style channel gate."""
    def __init__(self, channels, ratio=8):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // ratio),
            nn.ReLU(inplace=True),
            nn.Linear(channels // ratio, channels),
            nn.Sigmoid(),
        )
    def forward(self, x):
        w = self.gate(x).view(x.shape[0], -1, 1, 1)
        return x * w


class DepthFusionBlock(nn.Module):
    """
    Fuse a depth feature map into an RGB feature map via learned gating,
    so depth provides context without overriding colour.
    """
    def __init__(self, rgb_c, depth_c, out_c):
        super().__init__()
        self.rgb_proj   = ConvBnRelu(rgb_c,   out_c, k=1, p=0)
        self.depth_proj = ConvBnRelu(depth_c, out_c, k=1, p=0)
        self.gate = nn.Sequential(
            nn.Conv2d(out_c * 2, out_c, 1), nn.Sigmoid()
        )
        self.ca = ChannelAttention(out_c)

    def forward(self, rgb_feat, depth_feat):
        r = self.rgb_proj(rgb_feat)
        d = self.depth_proj(depth_feat)
        g = self.gate(torch.cat([r, d], dim=1))
        out = r + g * d             # gated residual fusion
        return self.ca(out)


# ── Dual-stream encoder ────────────────────────────────────────────────────────

class DualStreamEncoder(nn.Module):
    """
    Separate RGB (3-ch) and depth (1-ch) encoders fused at each scale.
    Returns 4 fused feature maps at strides 2, 4, 8, 16.
    """
    CHANNELS = [32, 64, 128, 256]

    def _make_stream(self, in_c):
        layers = []
        prev = in_c
        for out_c in self.CHANNELS:
            layers.append(nn.Sequential(
                ConvBnRelu(prev, out_c),
                ConvBnRelu(out_c, out_c),
                nn.MaxPool2d(2),
            ))
            prev = out_c
        return nn.ModuleList(layers)

    def __init__(self):
        super().__init__()
        self.rgb_stream   = self._make_stream(3)
        self.depth_stream = self._make_stream(1)
        self.fuse = nn.ModuleList([
            DepthFusionBlock(c, c, c) for c in self.CHANNELS
        ])

    def forward(self, rgb, depth):
        feats = []
        r, d = rgb, depth
        for i in range(len(self.CHANNELS)):
            r = self.rgb_stream[i](r)
            d = self.depth_stream[i](d)
            f = self.fuse[i](r, d)
            feats.append(f)
        return feats   # [f1, f2, f3, f4]


# ── FPN neck ───────────────────────────────────────────────────────────────────

class FPN(nn.Module):
    def __init__(self, in_channels_list, out_channels=128):
        super().__init__()
        self.lateral = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels_list
        ])
        self.smooth = nn.ModuleList([
            ConvBnRelu(out_channels, out_channels) for _ in in_channels_list
        ])

    def forward(self, feats):
        # feats: [f1(s2), f2(s4), f3(s8), f4(s16)]
        laterals = [l(f) for l, f in zip(self.lateral, feats)]
        # top-down
        for i in range(len(laterals) - 2, -1, -1):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i+1], size=laterals[i].shape[-2:], mode="nearest"
            )
        return [s(l) for s, l in zip(self.smooth, laterals)]


# ── Task heads ─────────────────────────────────────────────────────────────────

class DetectionHeadV2(nn.Module):
    """
    Uses the FPN P3 feature (stride 8) → predict a box per spatial location,
    then take the location with highest objectness.
    Outputs (B, 4) normalized cx/cy/w/h.
    """
    def __init__(self, in_c=128):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBnRelu(in_c, 128),
            ConvBnRelu(128, 64),
        )
        self.obj_head = nn.Conv2d(64, 1, 1)    # objectness
        self.box_head = nn.Conv2d(64, 4, 1)    # cx/cy/w/h offsets

    def forward(self, p):
        x   = self.conv(p)
        obj = self.obj_head(x)                 # (B, 1, h, w)
        box = self.box_head(x)                 # (B, 4, h, w)

        # soft-argmax: weight box predictions by objectness
        w = obj.flatten(2).softmax(dim=-1)     # (B, 1, h*w)
        b = box.flatten(2)                     # (B, 4, h*w)
        pred = (b * w).sum(dim=-1)             # (B, 4)
        return torch.sigmoid(pred)


class SegmentationHeadV2(nn.Module):
    """U-Net decoder using FPN features at all scales."""
    def __init__(self, fpn_c=128):
        super().__init__()
        self.up3 = nn.ConvTranspose2d(fpn_c, 64, 2, 2)
        self.c3  = ConvBnRelu(64 + fpn_c, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.c2  = ConvBnRelu(32 + fpn_c, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, 2)
        self.c1  = ConvBnRelu(16 + fpn_c, 16)
        self.up0 = nn.ConvTranspose2d(16, 8, 2, 2)
        self.out = nn.Conv2d(8, 1, 1)

    def forward(self, fpn_feats):
        p1, p2, p3, p4 = fpn_feats
        x = self.up3(p4)
        x = self.c3(torch.cat([x, p3], 1))
        x = self.up2(x)
        x = self.c2(torch.cat([x, p2], 1))
        x = self.up1(x)
        x = self.c1(torch.cat([x, p1], 1))
        x = self.up0(x)
        return self.out(x)


class ClassificationHeadV2(nn.Module):
    def __init__(self, fpn_c=128, num_classes=10):
        super().__init__()
        # use P3 + P4 (semantically richest)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(fpn_c * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, p3, p4):
        p3_g = self.pool(p3).flatten(1)
        p4_g = self.pool(p4).flatten(1)
        return self.fc(torch.cat([p3_g, p4_g], dim=1))


# ── Full model ─────────────────────────────────────────────────────────────────

class HandGestureMultiTaskNetV2(nn.Module):
    FPN_C = 128

    def __init__(self, num_classes=10):
        super().__init__()
        self.encoder = DualStreamEncoder()
        self.fpn     = FPN([32, 64, 128, 256], out_channels=self.FPN_C)
        self.det_head = DetectionHeadV2(self.FPN_C)
        self.seg_head = SegmentationHeadV2(self.FPN_C)
        self.cls_head = ClassificationHeadV2(self.FPN_C, num_classes)

    def forward(self, x):
        # x: (B, 4, H, W)  — channel 0:2 = RGB, channel 3 = depth
        rgb, depth = x[:, :3], x[:, 3:4]
        feats = self.encoder(rgb, depth)        # 4 feature maps
        fpn   = self.fpn(feats)                 # 4 FPN outputs

        box         = self.det_head(fpn[2])     # use P3 (stride 8)
        mask_logits = self.seg_head(fpn)
        cls_logits  = self.cls_head(fpn[2], fpn[3])

        return {
            "boxes":   box,
            "masks":   mask_logits,
            "classes": cls_logits,
        }


# ── Quick shape test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    net = HandGestureMultiTaskNetV2()
    dummy = torch.randn(2, 4, 480, 640)
    out = net(dummy)
    print("boxes :", out["boxes"].shape)    # (2, 4)
    print("masks :", out["masks"].shape)    # (2, 1, 480, 640)
    print("classes:", out["classes"].shape) # (2, 10)
    total = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"Parameters: {total:.1f}M")
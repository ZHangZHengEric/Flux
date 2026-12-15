"""Learned grid-aligned projections shared by reconstruction and controls."""

import torch
from torch import nn
from torch.nn import functional as F


def shape_for(h, w):
    # Rare oversized inputs need an explicit rate limit, not dropped cells.
    scale = min(1.0, (2048 / (h * w)) ** 0.5)
    return max(1, int(h * scale)), max(1, int(w * scale))


class Aligned(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(256) + 0.001 * torch.randn(256, 256))

    def forward(self, z):
        h, w = shape_for(*z.shape[1:3])
        x = z.permute(0, 3, 1, 2)
        if x.shape[-2:] != (h, w):
            x = F.interpolate(x, (h, w), mode="area")
        rows = min(256, (2047 // (h * w)) + 1)
        projected = F.conv2d(x, self.weight[:rows, :, None, None]).flatten(1)
        return F.pad(projected, (0, 2048 - projected.size(1))).float()


class ImageProjection:
    def prepare_image(self, hidden, height, width, reference_grids=()):
        h, w = shape_for(height, width)
        rows = min(256, (2047 // (h * w)) + 1)
        code = F.pad(hidden, (0, rows * h * w - 2048)).reshape(len(hidden), rows, h, w)
        out = F.conv2d(code, self.image_out.weight[:rows].T[:, :, None, None])
        if (h, w) != (height, width):
            out = F.interpolate(
                out, (height, width), mode="bilinear", align_corners=False
            )
        return self.core.prepare_image(
            hidden, height, width, reference_grids
        ), out.permute(0, 2, 3, 1).float()

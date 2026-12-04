"""Parallel CBAM decomposition following the official FD attention equations."""
from torch import nn
import torch


class CBAM(nn.Module):
    def __init__(self, channels=512, reduction_ratio=16, kernel_size=7):
        super().__init__()
        if reduction_ratio <= 0 or channels // reduction_ratio < 1:
            raise ValueError('Invalid CBAM reduction ratio')
        if kernel_size not in (3, 7):
            raise ValueError('CBAM kernel must be 3 or 7')
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction_ratio, 1, bias=False),
            nn.ReLU(), nn.Conv2d(channels // reduction_ratio, channels, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, features):
        channel = self.channel_mlp(features.mean((2, 3), keepdim=True))
        channel = channel + self.channel_mlp(features.amax((2, 3), keepdim=True))
        attended = features * channel.sigmoid()
        spatial = torch.cat((attended.mean(1, keepdim=True),
                             attended.max(1, keepdim=True).values), 1)
        return attended * self.spatial(spatial).sigmoid()


class FeatureDecomposition(nn.Module):
    def __init__(self, reduction_ratio=16, kernel_size=7, common_only=False):
        super().__init__()
        self.common = CBAM(512, reduction_ratio, kernel_size)
        self.unique = None if common_only else CBAM(512, reduction_ratio, kernel_size)

    def forward(self, features, reconstruction=False):
        common = self.common(features)
        unique = self.unique(features) if reconstruction and self.unique is not None else None
        return common, unique

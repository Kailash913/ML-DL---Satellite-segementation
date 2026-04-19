"""
DeepLabV3+ (optional advanced model).

Uses a ResNet-34 backbone with Atrous Spatial Pyramid Pooling (ASPP)
and a lightweight decoder for multi-class semantic segmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ASPPModule(nn.Module):
    """Atrous Spatial Pyramid Pooling with four parallel branches + global pooling."""

    def __init__(self, in_channels: int, out_channels: int = 256):
        super().__init__()
        rates = [1, 6, 12, 18]

        self.branches = nn.ModuleList()
        for rate in rates:
            self.branches.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rate,
                          dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ))

        # Global average pooling branch
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Project concatenated features
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (len(rates) + 1), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        features = [branch(x) for branch in self.branches]
        gp = self.global_pool(x)
        gp = F.interpolate(gp, size=(h, w), mode="bilinear", align_corners=True)
        features.append(gp)
        return self.project(torch.cat(features, dim=1))


class DeepLabV3Plus(nn.Module):
    """DeepLabV3+ with ResNet-34 backbone."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True):
        super().__init__()

        resnet = models.resnet34(weights=models.ResNet34_Weights.DEFAULT if pretrained else None)

        # Low-level features (after layer1) – 64 channels, stride 4
        self.low_level = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu,
                                       resnet.maxpool, resnet.layer1)
        # High-level features (layer2 → layer4) – 512 channels, stride 32
        self.high_level = nn.Sequential(resnet.layer2, resnet.layer3, resnet.layer4)

        self.aspp = ASPPModule(512, 256)

        # Reduce low-level features
        self.low_level_proj = nn.Sequential(
            nn.Conv2d(64, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        low = self.low_level(x)           # stride 4
        high = self.high_level(low)       # stride 32 (relative to input)
        aspp_out = self.aspp(high)

        # Upsample ASPP output to low-level size
        aspp_up = F.interpolate(aspp_out, size=low.shape[2:],
                                mode="bilinear", align_corners=True)
        low_proj = self.low_level_proj(low)

        cat = torch.cat([aspp_up, low_proj], dim=1)
        out = self.decoder(cat)

        # Upsample to original input size
        return F.interpolate(out, size=input_size, mode="bilinear", align_corners=True)

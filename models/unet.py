"""
U-Net Architecture for Semantic Segmentation.

Implements three variants:
  1. Standard U-Net (64 → 128 → 256 → 512 → 1024)
  2. Attention U-Net — adds attention gates to skip connections
  3. U-Net with pretrained ResNet34 encoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ─────────────────────────────────────────────────────────────────────────────
#  Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Two consecutive Conv2d → BatchNorm → ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpConv(nn.Module):
    """Up-convolution (transpose convolution) that doubles spatial resolution."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


class AttentionGate(nn.Module):
    """Attention gate for Attention U-Net.

    Gates the skip-connection features using the gating signal from
    the decoder, letting the network focus on salient regions.
    """

    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int):
        super().__init__()
        self.W_gate = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.W_skip = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        g = self.W_gate(gate)
        s = self.W_skip(skip)
        # Align spatial sizes (gate may differ from skip after upconv)
        if g.shape[2:] != s.shape[2:]:
            g = F.interpolate(g, size=s.shape[2:], mode="bilinear", align_corners=True)
        out = self.relu(g + s)
        alpha = self.psi(out)
        return skip * alpha


# ─────────────────────────────────────────────────────────────────────────────
#  Standard U-Net
# ─────────────────────────────────────────────────────────────────────────────

class UNet(nn.Module):
    """Standard U-Net with encoder depth 64→128→256→512→1024."""

    def __init__(self, in_channels: int = 3, num_classes: int = 5):
        super().__init__()

        # Encoder
        self.enc1 = ConvBlock(in_channels, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)

        # Decoder
        self.up4 = UpConv(1024, 512)
        self.dec4 = ConvBlock(1024, 512)

        self.up3 = UpConv(512, 256)
        self.dec3 = ConvBlock(512, 256)

        self.up2 = UpConv(256, 128)
        self.dec2 = ConvBlock(256, 128)

        self.up1 = UpConv(128, 64)
        self.dec1 = ConvBlock(128, 64)

        # Final 1×1 convolution
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder path
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder path with skip connections
        d4 = self.up4(b)
        d4 = self._pad_and_cat(d4, e4)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = self._pad_and_cat(d3, e3)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = self._pad_and_cat(d2, e2)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = self._pad_and_cat(d1, e1)
        d1 = self.dec1(d1)

        return self.final_conv(d1)

    @staticmethod
    def _pad_and_cat(upsampled: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Pad the up-sampled tensor to match skip-connection size, then concatenate."""
        diff_h = skip.size(2) - upsampled.size(2)
        diff_w = skip.size(3) - upsampled.size(3)
        upsampled = F.pad(upsampled, [diff_w // 2, diff_w - diff_w // 2,
                                       diff_h // 2, diff_h - diff_h // 2])
        return torch.cat([skip, upsampled], dim=1)


# ─────────────────────────────────────────────────────────────────────────────
#  Attention U-Net
# ─────────────────────────────────────────────────────────────────────────────

class AttentionUNet(nn.Module):
    """U-Net with attention gates on skip connections."""

    def __init__(self, in_channels: int = 3, num_classes: int = 5):
        super().__init__()

        # Encoder
        self.enc1 = ConvBlock(in_channels, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)
        self.pool = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)

        # Decoder
        self.up4 = UpConv(1024, 512)
        self.att4 = AttentionGate(gate_channels=512, skip_channels=512, inter_channels=256)
        self.dec4 = ConvBlock(1024, 512)

        self.up3 = UpConv(512, 256)
        self.att3 = AttentionGate(gate_channels=256, skip_channels=256, inter_channels=128)
        self.dec3 = ConvBlock(512, 256)

        self.up2 = UpConv(256, 128)
        self.att2 = AttentionGate(gate_channels=128, skip_channels=128, inter_channels=64)
        self.dec2 = ConvBlock(256, 128)

        self.up1 = UpConv(128, 64)
        self.att1 = AttentionGate(gate_channels=64, skip_channels=64, inter_channels=32)
        self.dec1 = ConvBlock(128, 64)

        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        e4 = self.att4(gate=d4, skip=e4)
        d4 = UNet._pad_and_cat(d4, e4)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        e3 = self.att3(gate=d3, skip=e3)
        d3 = UNet._pad_and_cat(d3, e3)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        e2 = self.att2(gate=d2, skip=e2)
        d2 = UNet._pad_and_cat(d2, e2)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        e1 = self.att1(gate=d1, skip=e1)
        d1 = UNet._pad_and_cat(d1, e1)
        d1 = self.dec1(d1)

        return self.final_conv(d1)


# ─────────────────────────────────────────────────────────────────────────────
#  U-Net with pretrained ResNet34 Encoder
# ─────────────────────────────────────────────────────────────────────────────

class UNetResNet34(nn.Module):
    """U-Net that uses a pretrained ResNet-34 as the encoder backbone."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True):
        super().__init__()

        resnet = models.resnet34(weights=models.ResNet34_Weights.DEFAULT if pretrained else None)

        # Encoder stages taken from ResNet34
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # 64, H/2
        self.pool0 = resnet.maxpool                                            # 64, H/4
        self.encoder1 = resnet.layer1   # 64,  H/4
        self.encoder2 = resnet.layer2   # 128, H/8
        self.encoder3 = resnet.layer3   # 256, H/16
        self.encoder4 = resnet.layer4   # 512, H/32

        # Decoder
        self.up4 = UpConv(512, 256)
        self.dec4 = ConvBlock(512, 256)

        self.up3 = UpConv(256, 128)
        self.dec3 = ConvBlock(256, 128)

        self.up2 = UpConv(128, 64)
        self.dec2 = ConvBlock(128, 64)

        self.up1 = UpConv(64, 64)
        self.dec1 = ConvBlock(128, 64)

        self.final_up = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.final_conv = nn.Sequential(
            ConvBlock(64, 32),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e0 = self.encoder0(x)          # 64,  H/2
        e0_pool = self.pool0(e0)       # 64,  H/4
        e1 = self.encoder1(e0_pool)    # 64,  H/4
        e2 = self.encoder2(e1)         # 128, H/8
        e3 = self.encoder3(e2)         # 256, H/16
        e4 = self.encoder4(e3)         # 512, H/32

        # Decoder
        d4 = self.up4(e4)
        d4 = UNet._pad_and_cat(d4, e3)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = UNet._pad_and_cat(d3, e2)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = UNet._pad_and_cat(d2, e1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = UNet._pad_and_cat(d1, e0)
        d1 = self.dec1(d1)

        d0 = self.final_up(d1)
        # Ensure spatial dims match input
        if d0.shape[2:] != x.shape[2:]:
            d0 = F.interpolate(d0, size=x.shape[2:], mode="bilinear", align_corners=True)

        return self.final_conv(d0)

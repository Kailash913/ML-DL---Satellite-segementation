"""
SegNet Architecture for Semantic Segmentation.

Encoder mirrors VGG-16 conv layers and stores max-pooling indices.
Decoder reverses the process using max-unpooling with those indices,
followed by convolution blocks, ending in a 1×1 classification layer.
"""

import torch
import torch.nn as nn


class SegNet(nn.Module):
    """SegNet with VGG-16-style encoder and index-based max-unpooling decoder."""

    def __init__(self, in_channels: int = 3, num_classes: int = 5):
        super().__init__()

        # ── Encoder ──────────────────────────────────────────────────────────
        # Block 1:  in_channels → 64 (×2)
        self.enc1 = self._encoder_block(in_channels, 64, num_convs=2)
        # Block 2:  64 → 128 (×2)
        self.enc2 = self._encoder_block(64, 128, num_convs=2)
        # Block 3: 128 → 256 (×3)
        self.enc3 = self._encoder_block(128, 256, num_convs=3)
        # Block 4: 256 → 512 (×3)
        self.enc4 = self._encoder_block(256, 512, num_convs=3)
        # Block 5: 512 → 512 (×3)
        self.enc5 = self._encoder_block(512, 512, num_convs=3)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)
        self.unpool = nn.MaxUnpool2d(kernel_size=2, stride=2)

        # ── Decoder ──────────────────────────────────────────────────────────
        self.dec5 = self._decoder_block(512, 512, num_convs=3)
        self.dec4 = self._decoder_block(512, 256, num_convs=3)
        self.dec3 = self._decoder_block(256, 128, num_convs=3)
        self.dec2 = self._decoder_block(128, 64, num_convs=2)
        self.dec1 = self._decoder_block(64, 64, num_convs=2)

        # Final classifier
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _encoder_block(in_ch: int, out_ch: int, num_convs: int) -> nn.Sequential:
        """Stack of (Conv → BN → ReLU) layers used in the encoder."""
        layers = []
        for i in range(num_convs):
            layers.append(nn.Conv2d(in_ch if i == 0 else out_ch, out_ch,
                                    kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    @staticmethod
    def _decoder_block(in_ch: int, out_ch: int, num_convs: int) -> nn.Sequential:
        """Stack of (Conv → BN → ReLU) layers used in the decoder."""
        layers = []
        for i in range(num_convs):
            # Last conv in block maps to out_ch; others stay at in_ch
            if i == num_convs - 1:
                layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False))
                layers.append(nn.BatchNorm2d(out_ch))
            else:
                layers.append(nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False))
                layers.append(nn.BatchNorm2d(in_ch))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encode
        e1 = self.enc1(x)
        e1p, idx1 = self.pool(e1)

        e2 = self.enc2(e1p)
        e2p, idx2 = self.pool(e2)

        e3 = self.enc3(e2p)
        e3p, idx3 = self.pool(e3)

        e4 = self.enc4(e3p)
        e4p, idx4 = self.pool(e4)

        e5 = self.enc5(e4p)
        e5p, idx5 = self.pool(e5)

        # Decode (unpool with stored indices)
        d5 = self.unpool(e5p, idx5, output_size=e5.shape)
        d5 = self.dec5(d5)

        d4 = self.unpool(d5, idx4, output_size=e4.shape)
        d4 = self.dec4(d4)

        d3 = self.unpool(d4, idx3, output_size=e3.shape)
        d3 = self.dec3(d3)

        d2 = self.unpool(d3, idx2, output_size=e2.shape)
        d2 = self.dec2(d2)

        d1 = self.unpool(d2, idx1, output_size=e1.shape)
        d1 = self.dec1(d1)

        return self.final_conv(d1)

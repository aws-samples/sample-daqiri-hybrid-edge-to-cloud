"""A small, real 1-D CNN spectral classifier (PyTorch, CPU-trainable).

These models are defined here and trained from scratch. No pretrained weights are
downloaded or fine-tuned. They are small so a real training run completes on a CPU
in minutes (or seconds on a GPU), but they are genuine neural networks with a real
training loop and a real held-out metric. The layout (stacked convolutions, global
pooling, a linear head) is the standard signal-encoder shape used by spectral and
mass-spec classifiers, scaled down for the demo.

The "before" number is this model at random initialization: PyTorch fills each
layer's weights from its default random initializer when the layer is created, and
build_model() fixes the seed so that starting point is reproducible. The demo
scores that untrained model on the held-out test set, trains it, and scores it
again on the same test set.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SpectralCNN(nn.Module):
    """1-D CNN for spectrum classification. Input: (batch, 1, width)."""

    def __init__(self, num_classes: int, width: int, channels: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=7, padding=3),
            nn.GroupNorm(8, channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(channels, channels * 2, kernel_size=5, padding=2),
            nn.GroupNorm(8, channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(channels * 2, channels * 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels * 2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),  # global average pool -> (batch, channels*2, 1)
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(channels * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:  # (batch, width) -> (batch, 1, width)
            x = x.unsqueeze(1)
        return self.head(self.features(x))


class ImageCNN2D(nn.Module):
    """Small 2-D CNN for single-channel micrographs. Input: (batch, 1, H, W).

    Same shape as SpectralCNN, lifted to 2-D: three conv blocks with GroupNorm
    (stable at small batch and in eval mode), then global average pooling and a
    linear head. Global pooling makes it input-size agnostic, so 64x64 and 96x96
    crops use the same weights layout. Sized to train on CPU in minutes.
    """

    def __init__(self, num_classes: int, channels: int = 32):
        super().__init__()

        def block(c_in: int, c_out: int, k: int) -> list[nn.Module]:
            return [
                nn.Conv2d(c_in, c_out, kernel_size=k, padding=k // 2),
                nn.GroupNorm(8, c_out),
                nn.ReLU(inplace=True),
            ]

        self.features = nn.Sequential(
            *block(1, channels, 5), nn.MaxPool2d(2),
            *block(channels, channels * 2, 3), nn.MaxPool2d(2),
            *block(channels * 2, channels * 4, 3), nn.MaxPool2d(2),
            *block(channels * 4, channels * 4, 3),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(channels * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:  # (batch, H, W) -> (batch, 1, H, W)
            x = x.unsqueeze(1)
        return self.head(self.features(x))


def build_model(num_classes: int, width: int | None = None, seed: int | None = None,
                sample_shape: tuple[int, ...] | None = None) -> nn.Module:
    """Construct the model for the sample shape. A fixed seed gives a reproducible
    random-init baseline.

    1-D samples (width,) -> SpectralCNN; 2-D samples (H, W) -> ImageCNN2D.
    """
    if seed is not None:
        torch.manual_seed(seed)
    shape = tuple(sample_shape) if sample_shape is not None else (int(width),)
    if len(shape) == 1:
        return SpectralCNN(num_classes=num_classes, width=shape[0])
    if len(shape) == 2:
        return ImageCNN2D(num_classes=num_classes)
    raise ValueError(f"unsupported sample shape {shape}")

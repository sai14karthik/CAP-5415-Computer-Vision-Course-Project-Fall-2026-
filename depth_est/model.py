"""Encoder-decoder networks for single-image depth.

The encoder is an ImageNet-pretrained DenseNet-161. Two decoders share that
encoder:

* ``baseline`` upsamples the bottleneck only. This is the blurry encoder-decoder
  the proposal treats as the starting point.
* ``skips`` concatenates intermediate DenseNet stages into the decoder
  (multi-scale feature fusion).
* ``full`` adds a boundary refinement module on top of the skip decoder.
  The module mixes the coarse depth with a guided-filter sharpening of that
  depth, using the RGB image as the guide.

Depth is metric, in meters, and is constrained to ``(0, MAX_DEPTH]``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# Kinect scenes in NYU Depth V2 are indoors and almost never exceed 10 m.
MAX_DEPTH = 10.0

# ImageNet statistics expected by the pretrained DenseNet encoder.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _conv_bn_relu(in_channels: int, out_channels: int) -> nn.Sequential:
    """3x3 convolution that keeps the spatial size, followed by BN and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class DenseNetEncoder(nn.Module):
    """DenseNet-161 trunk that returns four feature maps.

    Spatial sizes, relative to the input, and channel counts:

    * 1/4,   96 channels  (after the stem pooling)
    * 1/8,  192 channels  (after the first transition)
    * 1/16, 384 channels  (after the second transition)
    * 1/32, 2208 channels (final normalized dense block)

    Those channel counts follow from growth rate 48 and block sizes
    (6, 12, 36, 24): each transition halves the channel count, and the last
    block does not pool.
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.DenseNet161_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.densenet161(weights=weights)
        # ``features`` is a Sequential: stem, then alternating dense blocks
        # and transitions, ending in a BatchNorm. See torchvision densenet.py.
        self.features = backbone.features
        # Indices collected by a one-time inspection of DenseNet-161.features.
        self._skip_indices = (3, 5, 7)  # 1/4, 1/8, 1/16
        self._bottleneck_index = 11  # 1/32

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return ``[skip_1/4, skip_1/8, skip_1/16, bottleneck]``."""
        skips: list[torch.Tensor] = []
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in self._skip_indices or index == self._bottleneck_index:
                skips.append(x)
        return skips


class UpBlock(nn.Module):
    """Double the resolution, optionally fuse a skip, then mix with two convs."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = _conv_bn_relu(in_channels + skip_channels, out_channels)
        self.conv2 = _conv_bn_relu(out_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            # DenseNet downsampling rounds spatial sizes, so the skip can be
            # off by a pixel from a pure x2 upsample. Match the skip to x.
            if skip.shape[-2:] != x.shape[-2:]:
                skip = F.interpolate(skip, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


class Decoder(nn.Module):
    """Five-stage upsampling decoder.

    When ``use_skips`` is false the skip tensors are ignored, which is the
    baseline. The 1x1 projection on the 2208-d bottleneck keeps the decoder
    small relative to the encoder.
    """

    def __init__(self, use_skips: bool) -> None:
        super().__init__()
        self.use_skips = use_skips
        self.project = nn.Sequential(
            nn.Conv2d(2208, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        # Skip channels are 0 in the baseline so the conv in-channels match.
        c16, c8, c4 = (384, 192, 96) if use_skips else (0, 0, 0)
        self.up1 = UpBlock(512, c16, 256)  # -> 1/16
        self.up2 = UpBlock(256, c8, 128)  # -> 1/8
        self.up3 = UpBlock(128, c4, 64)  # -> 1/4
        self.up4 = UpBlock(64, 0, 32)  # -> 1/2
        self.up5 = UpBlock(32, 0, 16)  # -> full resolution
        self.head = nn.Conv2d(16, 1, kernel_size=3, padding=1)

    def forward(self, features: list[torch.Tensor], full_size: tuple[int, int]) -> torch.Tensor:
        skip_4, skip_8, skip_16, bottleneck = features
        x = self.project(bottleneck)
        if self.use_skips:
            x = self.up1(x, skip_16)
            x = self.up2(x, skip_8)
            x = self.up3(x, skip_4)
        else:
            x = self.up1(x, None)
            x = self.up2(x, None)
            x = self.up3(x, None)
        x = self.up4(x, None)
        x = self.up5(x, None)
        if x.shape[-2:] != full_size:
            x = F.interpolate(x, size=full_size, mode="bilinear", align_corners=False)
        # Sigmoid keeps the prediction inside the Kinect range used at train time.
        return torch.sigmoid(self.head(x)) * MAX_DEPTH


def _box_filter(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Mean filter with an odd window. Padding keeps the input spatial size."""
    kernel = 2 * radius + 1
    return F.avg_pool2d(x, kernel_size=kernel, stride=1, padding=radius)


def guided_filter(guide: torch.Tensor, source: torch.Tensor, radius: int = 3, eps: float = 1e-3) -> torch.Tensor:
    """Edge-preserving smoothing of ``source`` using ``guide`` (He et al., 2010).

    Both tensors are ``N x 1 x H x W``. The filter is a local linear model
    ``a * guide + b`` whose coefficients come from box-filtered statistics.
    Depth edges stay sharp where the guide (the grayscale image) has edges,
    and flat regions get smoothed.
    """
    mean_g = _box_filter(guide, radius)
    mean_s = _box_filter(source, radius)
    cov_gs = _box_filter(guide * source, radius) - mean_g * mean_s
    var_g = _box_filter(guide * guide, radius) - mean_g * mean_g
    a = cov_gs / (var_g + eps)
    b = mean_s - a * mean_g
    return _box_filter(a, radius) * guide + _box_filter(b, radius)


class BoundaryRefinement(nn.Module):
    """Sharpen a coarse depth map using the RGB image.

    Steps, all differentiable:

    1. Guided-filter the coarse depth with the grayscale image as the guide.
       That produces a depth map whose discontinuities prefer image edges.
    2. A small conv net looks at RGB, the coarse depth, the guided depth, and
       the image gradient, and predicts a mixing weight alpha in (0, 1) plus
       a bounded residual.
    3. The output trusts the guided depth where alpha is high (typically at
       boundaries) and keeps the network's coarse depth elsewhere.

    The residual is passed through tanh and scaled so a randomly initialized
    module starts near the coarse prediction instead of wrecking metric scale.
    """

    def __init__(self) -> None:
        super().__init__()
        # 3 RGB + coarse + guided + gradient magnitude.
        self.net = nn.Sequential(
            _conv_bn_relu(6, 32),
            _conv_bn_relu(32, 32),
        )
        self.alpha_head = nn.Conv2d(32, 1, kernel_size=3, padding=1)
        self.residual_head = nn.Conv2d(32, 1, kernel_size=3, padding=1)

    def forward(self, rgb: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        # rgb is N x 3 x H x W in [0, 1]. Luminance is the guided-filter guide.
        gray = 0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2] + 0.1140 * rgb[:, 2:3]
        guided = guided_filter(gray, coarse)
        grad_x = gray[:, :, :, 1:] - gray[:, :, :, :-1]
        grad_y = gray[:, :, 1:, :] - gray[:, :, :-1, :]
        # Pad the forward differences back to full resolution.
        grad_x = F.pad(grad_x.abs(), (1, 0, 0, 0))
        grad_y = F.pad(grad_y.abs(), (0, 0, 1, 0))
        grad = grad_x + grad_y
        features = self.net(torch.cat([rgb, coarse, guided, grad], dim=1))
        alpha = torch.sigmoid(self.alpha_head(features))
        residual = 0.25 * torch.tanh(self.residual_head(features))
        refined = (1.0 - alpha) * coarse + alpha * guided + residual
        return refined.clamp(1e-3, MAX_DEPTH)


class DepthModel(nn.Module):
    """Full monocular depth model.

    ``variant`` is one of ``baseline``, ``skips``, or ``full``.
    The forward pass returns ``(prediction, coarse)``. For variants without
    refinement the two tensors are the same object, so a deep-supervision
    term does not change the loss.
    """

    def __init__(self, variant: str = "full", pretrained: bool = True) -> None:
        super().__init__()
        if variant not in {"baseline", "skips", "full"}:
            raise ValueError(f"Unknown variant '{variant}'. Use baseline, skips, or full.")
        self.variant = variant
        self.encoder = DenseNetEncoder(pretrained=pretrained)
        self.decoder = Decoder(use_skips=variant != "baseline")
        self.refinement = BoundaryRefinement() if variant == "full" else None
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("imagenet_mean", mean)
        self.register_buffer("imagenet_std", std)

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict metric depth from an RGB image in ``[0, 1]``."""
        normalized = (rgb - self.imagenet_mean) / self.imagenet_std
        features = self.encoder(normalized)
        coarse = self.decoder(features, full_size=rgb.shape[-2:])
        if self.refinement is None:
            return coarse, coarse
        return self.refinement(rgb, coarse), coarse


def build_model(variant: str, pretrained: bool = True) -> DepthModel:
    """Construct one of the three models compared in the report."""
    return DepthModel(variant=variant, pretrained=pretrained)

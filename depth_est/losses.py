"""Depth losses used for training.

Two terms, matching the project proposal:

* Scale-invariant loss (Eigen et al., 2014). It compares log-depth and
  cancels a global scale factor inside each image, which is the right
  objective for monocular depth even when the supervision is metric.
* An edge-aware gradient loss. It penalizes errors in the depth derivative,
  and it weighs those errors by the image gradient so object boundaries
  contribute more than flat walls.

Invalid Kinect pixels (depth <= 0) are left out of both terms.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _valid_mask(depth: torch.Tensor, min_depth: float = 1e-3) -> torch.Tensor:
    """Boolean mask of pixels that have a usable depth measurement."""
    return depth > min_depth


def scale_invariant_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, lam: float = 0.5) -> torch.Tensor:
    """Eigen scale-invariant loss, averaged over images in the batch.

    For log-residual ``d = log(pred) - log(target)`` on the valid pixels of
    one image,

        L = mean(d^2) - lam * mean(d)^2

    which is the same as ``(1/n) sum d^2 - (lam / n^2) (sum d)^2``.
    ``lam = 0.5`` is the value used by Eigen et al.
    """
    losses = []
    # Per image, because the scale cancellation is defined inside one frame.
    for pred_i, target_i, mask_i in zip(pred, target, mask):
        valid = mask_i[0]
        if int(valid.sum()) < 32:
            continue
        residual = torch.log(pred_i[0][valid].clamp(min=1e-3)) - torch.log(target_i[0][valid].clamp(min=1e-3))
        losses.append((residual ** 2).mean() - lam * residual.mean() ** 2)
    if not losses:
        return pred.sum() * 0.0
    return torch.stack(losses).mean()


def _image_gradient_weights(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Horizontal and vertical weights that are larger on image edges.

    The weights are normalized to average 1 over the image so changing the
    scene contrast does not silently rescale the whole loss.
    """
    gray = 0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2] + 0.1140 * rgb[:, 2:3]
    grad_x = (gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs()
    grad_y = (gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs()
    weight_x = 1.0 + grad_x
    weight_y = 1.0 + grad_y
    weight_x = weight_x / weight_x.mean().clamp(min=1e-6)
    weight_y = weight_y / weight_y.mean().clamp(min=1e-6)
    return weight_x, weight_y


def edge_aware_gradient_loss(pred: torch.Tensor, target: torch.Tensor, rgb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L1 error of depth derivatives, weighted by the image gradient.

    A forward difference is valid only when both pixels it touches have a
    valid target depth. Image weights are detached: the RGB frame is an
    input, not a prediction.
    """
    weight_x, weight_y = _image_gradient_weights(rgb)
    diff_x = (pred[:, :, :, 1:] - pred[:, :, :, :-1]) - (target[:, :, :, 1:] - target[:, :, :, :-1])
    diff_y = (pred[:, :, 1:, :] - pred[:, :, :-1, :]) - (target[:, :, 1:, :] - target[:, :, :-1, :])
    valid_x = mask[:, :, :, 1:] & mask[:, :, :, :-1]
    valid_y = mask[:, :, 1:, :] & mask[:, :, :-1, :]
    loss_x = (diff_x.abs() * weight_x)[valid_x].mean() if valid_x.any() else pred.sum() * 0.0
    loss_y = (diff_y.abs() * weight_y)[valid_y].mean() if valid_y.any() else pred.sum() * 0.0
    return loss_x + loss_y


def depth_loss(
    pred: torch.Tensor,
    coarse: torch.Tensor,
    target: torch.Tensor,
    rgb: torch.Tensor,
    edge_weight: float = 1.0,
    coarse_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Combine scale-invariant and edge-aware terms.

    ``coarse_weight > 0`` adds the same loss on the pre-refinement depth map.
    That deep-supervision term is used only for the full model, so the
    refinement head is not forced to recover metric scale by itself.

    Returns a dict with the total and the separate terms, for logging.
    """
    mask = _valid_mask(target)
    si = scale_invariant_loss(pred, target, mask)
    edge = edge_aware_gradient_loss(pred, target, rgb, mask) if edge_weight > 0 else pred.sum() * 0.0
    total = si + edge_weight * edge
    if coarse_weight > 0 and coarse is not pred:
        coarse_si = scale_invariant_loss(coarse, target, mask)
        coarse_edge = edge_aware_gradient_loss(coarse, target, rgb, mask) if edge_weight > 0 else pred.sum() * 0.0
        total = total + coarse_weight * (coarse_si + edge_weight * coarse_edge)
    return {"loss": total, "si": si.detach(), "edge": edge.detach()}

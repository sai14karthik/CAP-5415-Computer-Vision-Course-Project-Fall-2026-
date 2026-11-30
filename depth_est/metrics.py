"""NYU Depth V2 evaluation metrics.

Standard metrics (Eigen et al.), computed in meters on valid pixels inside
the Eigen crop:

* RMSE
* absolute relative error
* accuracy under the threshold 1.25 (and 1.25^2, 1.25^3)

Two extra metrics target the proposal's claim about boundaries:

* boundary RMSE: RMSE restricted to a band around ground-truth depth edges
* boundary F-score: precision/recall of predicted depth edges against
  ground-truth depth edges, with a small spatial tolerance
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Eigen crop on the original 480 x 640 labeled frames, as [y0, y1, x0, x1].
# Evaluation resizes the network output back to 480 x 640 before this crop.
EIGEN_CROP = (45, 471, 41, 601)


def eigen_crop_mask(height: int, width: int, device: torch.device) -> torch.Tensor:
    """Boolean mask of the Eigen crop, scaled if the map is not 480 x 640."""
    y0, y1, x0, x1 = EIGEN_CROP
    # The published crop is for the 480 x 640 Kinect frame.
    scale_y = height / 480.0
    scale_x = width / 640.0
    top = int(round(y0 * scale_y))
    bottom = int(round(y1 * scale_y))
    left = int(round(x0 * scale_x))
    right = int(round(x1 * scale_x))
    mask = torch.zeros(height, width, dtype=torch.bool, device=device)
    mask[top:bottom, left:right] = True
    return mask


def _depth_edge(depth: torch.Tensor, valid: torch.Tensor, relative_threshold: float = 0.05) -> torch.Tensor:
    """Mark pixels whose neighbor differs by more than a relative depth gap.

    A pixel is a boundary when either forward difference exceeds
    ``relative_threshold`` times the local depth. Five percent separates
    object silhouettes from Kinect noise and from slow floor ramps.
    ``depth`` and ``valid`` are ``H x W``.
    """
    edges = torch.zeros_like(depth, dtype=torch.bool)
    depth_x = depth[:, :-1]
    gap_x = (depth[:, 1:] - depth_x).abs()
    rel_x = gap_x / depth_x.clamp(min=1e-3)
    hit_x = (rel_x > relative_threshold) & valid[:, 1:] & valid[:, :-1]
    edges[:, 1:] |= hit_x
    edges[:, :-1] |= hit_x
    depth_y = depth[:-1, :]
    gap_y = (depth[1:, :] - depth_y).abs()
    rel_y = gap_y / depth_y.clamp(min=1e-3)
    hit_y = (rel_y > relative_threshold) & valid[1:, :] & valid[:-1, :]
    edges[1:, :] |= hit_y
    edges[:-1, :] |= hit_y
    return edges


def _dilate(binary: torch.Tensor, radius: int) -> torch.Tensor:
    """Binary dilation with a square window. ``binary`` is ``H x W``."""
    x = binary.float().view(1, 1, *binary.shape)
    kernel = 2 * radius + 1
    pooled = F.max_pool2d(x, kernel_size=kernel, stride=1, padding=radius)
    return pooled[0, 0] > 0.5


def boundary_scores(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    tolerance: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Boundary F-score and boundary-band RMSE for one image.

    Precision asks whether each predicted edge lies within ``tolerance``
    pixels of a ground-truth edge. Recall asks the reverse. The boundary
    band used for RMSE is the dilated ground-truth edge mask, so it measures
    depth error near real object boundaries rather than on flat walls.
    """
    gt_edge = _depth_edge(target, valid)
    pred_edge = _depth_edge(pred, valid)
    gt_band = _dilate(gt_edge, tolerance)
    pred_band = _dilate(pred_edge, tolerance)
    true_positive_pred = (pred_edge & gt_band).sum().float()
    true_positive_gt = (gt_edge & pred_band).sum().float()
    n_pred = pred_edge.sum().clamp(min=1).float()
    n_gt = gt_edge.sum().clamp(min=1).float()
    precision = true_positive_pred / n_pred
    recall = true_positive_gt / n_gt
    fscore = 2 * precision * recall / (precision + recall).clamp(min=1e-6)
    band = gt_band & valid
    if int(band.sum()) == 0:
        band_rmse = pred.sum() * 0.0
    else:
        band_rmse = torch.sqrt(((pred - target)[band] ** 2).mean())
    return fscore, band_rmse


@torch.no_grad()
def evaluate_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    tolerance: int = 2,
) -> dict[str, float]:
    """Aggregate NYU metrics over a batch of ``N x 1 x H x W`` maps.

    Predictions are compared at ``target`` resolution. Callers that ran the
    network at a lower resolution should upsample before calling this.
    """
    if pred.shape[-2:] != target.shape[-2:]:
        pred = F.interpolate(pred, size=target.shape[-2:], mode="bilinear", align_corners=False)
    device = pred.device
    crop = eigen_crop_mask(target.shape[-2], target.shape[-1], device)
    abs_rel_sum = 0.0
    rmse_sum = 0.0
    delta1_sum = 0.0
    delta2_sum = 0.0
    delta3_sum = 0.0
    f_sum = 0.0
    band_rmse_sum = 0.0
    count = 0
    for pred_i, target_i in zip(pred[:, 0], target[:, 0]):
        valid = (target_i > 1e-3) & crop
        if int(valid.sum()) < 32:
            continue
        p = pred_i[valid].clamp(min=1e-3)
        g = target_i[valid].clamp(min=1e-3)
        abs_rel_sum += torch.mean(torch.abs(p - g) / g).item()
        rmse_sum += torch.sqrt(torch.mean((p - g) ** 2)).item()
        ratio = torch.maximum(p / g, g / p)
        delta1_sum += torch.mean((ratio < 1.25).float()).item()
        delta2_sum += torch.mean((ratio < 1.25 ** 2).float()).item()
        delta3_sum += torch.mean((ratio < 1.25 ** 3).float()).item()
        fscore, band_rmse = boundary_scores(pred_i, target_i, valid, tolerance=tolerance)
        f_sum += fscore.item()
        band_rmse_sum += band_rmse.item()
        count += 1
    if count == 0:
        raise RuntimeError("No valid pixels to evaluate.")
    return {
        "rmse": rmse_sum / count,
        "abs_rel": abs_rel_sum / count,
        "delta1": delta1_sum / count,
        "delta2": delta2_sum / count,
        "delta3": delta3_sum / count,
        "boundary_f": f_sum / count,
        "boundary_rmse": band_rmse_sum / count,
        "count": float(count),
    }

"""Figures for the report: depth colorization, comparison sheets, curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def colorize_depth(depth: np.ndarray, vmax: float = 8.0) -> np.ndarray:
    """Map a metric depth image to an RGB uint8 array (near = warm)."""
    clipped = np.clip(depth, 0.0, vmax) / vmax
    colored = plt.get_cmap("magma")(clipped)[..., :3]
    return (colored * 255).astype(np.uint8)


def save_training_curves(history: list[dict], path: str | Path) -> None:
    """Plot training loss and validation delta1 / RMSE from ``history`` rows."""
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["val_rmse"] for row in history], label="val RMSE (m)")
    axes[1].plot(epochs, [row["val_delta1"] for row in history], label="val δ < 1.25")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _to_hwc_uint8(image: torch.Tensor) -> np.ndarray:
    array = image.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (array * 255).astype(np.uint8)


@torch.no_grad()
def save_comparison_grid(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    path: str | Path,
    name_a: str = "Baseline",
    name_b: str = "Full",
) -> None:
    """Save RGB, ground truth, and two predictions for every image in ``batch``.

    Both models are run in eval mode. Depth maps share one color scale so
    the sheets in the report can be compared by eye.
    """
    model_a.eval()
    model_b.eval()
    image = batch["image"].to(device)
    depth = batch["depth"].to(device)
    pred_a, _ = model_a(image)
    pred_b, _ = model_b(image)
    if pred_a.shape[-2:] != depth.shape[-2:]:
        pred_a = F.interpolate(pred_a, size=depth.shape[-2:], mode="bilinear", align_corners=False)
        pred_b = F.interpolate(pred_b, size=depth.shape[-2:], mode="bilinear", align_corners=False)
    n = image.shape[0]
    fig, axes = plt.subplots(n, 4, figsize=(8.4, 2.15 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)
    titles = ["RGB", "Ground truth", name_a, name_b]
    for row in range(n):
        panels = [
            _to_hwc_uint8(image[row]),
            colorize_depth(depth[row, 0].cpu().numpy()),
            colorize_depth(pred_a[row, 0].cpu().numpy()),
            colorize_depth(pred_b[row, 0].cpu().numpy()),
        ]
        for col, panel in enumerate(panels):
            axes[row, col].imshow(panel)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_edge_panel(
    pred: torch.Tensor,
    target: torch.Tensor,
    image: torch.Tensor,
    path: str | Path,
) -> None:
    """One figure: RGB, absolute error, ground-truth edges, predicted edges.

    Edges use the same relative-depth rule as the boundary F-score, so the
    picture matches the number in the table.
    """
    from depth_est.metrics import _depth_edge

    pred_map = pred[0, 0].detach().cpu()
    gt_map = target[0, 0].detach().cpu()
    valid = gt_map > 1e-3
    error = (pred_map - gt_map).abs()
    error = error / error.max().clamp(min=1e-6)
    gt_edge = _depth_edge(gt_map, valid).numpy()
    pred_edge = _depth_edge(pred_map, valid).numpy()
    fig, axes = plt.subplots(1, 4, figsize=(8.4, 2.4))
    axes[0].imshow(_to_hwc_uint8(image[0].cpu()))
    axes[1].imshow(error.numpy(), cmap="hot", vmin=0, vmax=1)
    axes[2].imshow(gt_edge, cmap="gray")
    axes[3].imshow(pred_edge, cmap="gray")
    for axis, title in zip(axes, ["RGB", "Abs. error", "GT edges", "Pred. edges"]):
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

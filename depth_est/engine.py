"""One training epoch and one validation pass.

Kept separate from ``train.py`` so the optimization step can be read on its
own: forward, loss, backward, clip, step. Validation is a single no-grad loop
that averages the NYU metrics.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from depth_est.losses import depth_loss
from depth_est.metrics import evaluate_batch


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    edge_weight: float,
    coarse_weight: float,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Run one pass over the training loader and return mean losses."""
    model.train()
    totals = {"loss": 0.0, "si": 0.0, "edge": 0.0}
    steps = 0
    for batch in tqdm(loader, desc="train", leave=False):
        image = batch["image"].to(device)
        depth = batch["depth"].to(device)
        optimizer.zero_grad(set_to_none=True)
        pred, coarse = model(image)
        losses = depth_loss(
            pred,
            coarse,
            depth,
            image,
            edge_weight=edge_weight,
            coarse_weight=coarse_weight,
        )
        losses["loss"].backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        totals["loss"] += float(losses["loss"].detach())
        totals["si"] += float(losses["si"])
        totals["edge"] += float(losses["edge"])
        steps += 1
    return {key: value / max(steps, 1) for key, value in totals.items()}


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Average NYU metrics over the loader. The model stays in eval mode."""
    model.eval()
    # Sum running totals, then divide by the number of images. evaluate_batch
    # already averages inside its batch, so weight by the batch's image count.
    totals: dict[str, float] = {}
    images = 0
    for batch in tqdm(loader, desc="val", leave=False):
        image = batch["image"].to(device)
        depth = batch["depth"].to(device)
        pred, _ = model(image)
        scores = evaluate_batch(pred, depth)
        n = int(scores["count"])
        for key, value in scores.items():
            if key == "count":
                continue
            totals[key] = totals.get(key, 0.0) + value * n
        images += n
    if images == 0:
        raise RuntimeError("Validation loader produced no images.")
    return {key: value / images for key, value in totals.items()}

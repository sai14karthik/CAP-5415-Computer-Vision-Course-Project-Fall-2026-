"""Train a monocular depth model on the prepared NYU archive.

Example:

    python train.py --variant full --epochs 12 --batch-size 2 --output outputs/full

Variants:

* baseline: DenseNet-161 encoder, upsampling decoder, no skip connections
* skips: the same decoder with multi-scale skip connections
* full: skip decoder plus the boundary refinement module

The best checkpoint is chosen by validation delta1 (higher is better), on a
held-out slice of the official training indices. The 654-image test split is
not read here.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from depth_est.dataset import NYUDepthDataset
from depth_est.engine import train_one_epoch, validate
from depth_est.model import build_model
from depth_est.visualize import save_training_curves


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch. MPS does not implement every CUDA flag."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    """Use Apple Metal when it is available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a NYU depth model.")
    parser.add_argument("--data", default="data/nyu_prepared.npz")
    parser.add_argument("--variant", choices=["baseline", "skips", "full"], default="full")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--edge-weight", type=float, default=1.0, help="0 disables the edge-aware term.")
    parser.add_argument(
        "--coarse-weight",
        type=float,
        default=-1.0,
        help="Deep supervision on the pre-refinement map. Negative means 0.3 for full and 0 otherwise.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", default="outputs/full")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = pick_device()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    coarse_weight = args.coarse_weight
    if coarse_weight < 0:
        coarse_weight = 0.3 if args.variant == "full" else 0.0

    train_set = NYUDepthDataset(args.data, "train", augment=True)
    val_set = NYUDepthDataset(args.data, "val", augment=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_model(args.variant, pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best_delta = -1.0
    history: list[dict] = []
    print(
        f"Device {device}, variant {args.variant}, train {len(train_set)}, val {len(val_set)}, "
        f"edge weight {args.edge_weight}, coarse weight {coarse_weight}."
    )
    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            edge_weight=args.edge_weight,
            coarse_weight=coarse_weight,
        )
        val_stats = validate(model, val_loader, device)
        schedule.step()
        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_si": train_stats["si"],
            "train_edge": train_stats["edge"],
            "val_rmse": val_stats["rmse"],
            "val_abs_rel": val_stats["abs_rel"],
            "val_delta1": val_stats["delta1"],
            "val_boundary_f": val_stats["boundary_f"],
            "val_boundary_rmse": val_stats["boundary_rmse"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}  loss {row['train_loss']:.4f}  "
            f"val RMSE {row['val_rmse']:.4f}  δ1 {row['val_delta1']:.4f}  "
            f"boundary F {row['val_boundary_f']:.4f}"
        )
        # Keep the last weights for inspection, and the best by δ < 1.25.
        checkpoint = {
            "model": model.state_dict(),
            "variant": args.variant,
            "epoch": epoch,
            "args": vars(args),
            "val_metrics": val_stats,
        }
        torch.save(checkpoint, output / "last.pt")
        if row["val_delta1"] > best_delta:
            best_delta = row["val_delta1"]
            torch.save(checkpoint, output / "best.pt")
        save_training_curves(history, output / "curves.png")
        (output / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Best validation δ1 {best_delta:.4f}. Checkpoints in {output}.")


if __name__ == "__main__":
    main()

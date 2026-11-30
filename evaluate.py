"""Evaluate a checkpoint on the official NYU test split and write figures.

The test indices inside the prepared archive are the 654 Silberman test
frames. They are not used for checkpoint selection.

Example:

    python evaluate.py --checkpoint outputs/full/best.pt --output outputs/full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from depth_est.dataset import NYUDepthDataset
from depth_est.engine import validate
from depth_est.model import build_model
from depth_est.visualize import save_comparison_grid, save_edge_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a depth checkpoint on the NYU test split.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline", default="", help="Optional second checkpoint for side-by-side figures.")
    parser.add_argument("--data", default="data/nyu_prepared.npz")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", default="outputs/eval")
    parser.add_argument("--figure-count", type=int, default=6)
    return parser.parse_args()


def load_model(path: str, device: torch.device) -> torch.nn.Module:
    """Rebuild the variant stored in the checkpoint and load its weights."""
    checkpoint = torch.load(path, map_location=device)
    variant = checkpoint.get("variant", "full")
    model = build_model(variant, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    test_set = NYUDepthDataset(args.data, "test", augment=False)
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    model = load_model(args.checkpoint, device)
    metrics = validate(model, loader, device)
    (output / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Test metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    # A fixed prefix of the test split, so the report figures do not change
    # between runs. The loader is not shuffled.
    figure_set = torch.utils.data.Subset(test_set, list(range(min(args.figure_count, len(test_set)))))
    figure_loader = DataLoader(figure_set, batch_size=args.figure_count, shuffle=False)
    batch = next(iter(figure_loader))
    if args.baseline:
        baseline = load_model(args.baseline, device)
        save_comparison_grid(baseline, model, batch, device, output / "comparison.png", "Baseline", "Full")
        image = batch["image"].to(device)
        depth = batch["depth"].to(device)
        pred, _ = model(image)
        save_edge_panel(pred[:1], depth[:1], image[:1], output / "edges.png")
        # Also record the baseline's test metrics next to the main model.
        baseline_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
        baseline_metrics = validate(baseline, baseline_loader, device)
        (output / "baseline_test_metrics.json").write_text(json.dumps(baseline_metrics, indent=2))
    else:
        # Still emit a panel using the same model twice so a single-checkpoint
        # run produces a viewable figure.
        save_comparison_grid(model, model, batch, device, output / "comparison.png", "Prediction", "Prediction")
        image = batch["image"].to(device)
        depth = batch["depth"].to(device)
        pred, _ = model(image)
        save_edge_panel(pred[:1], depth[:1], image[:1], output / "edges.png")
    print(f"Wrote metrics and figures to {output}.")


if __name__ == "__main__":
    main()

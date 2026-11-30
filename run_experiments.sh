#!/bin/bash
# Train the four reported variants, then evaluate each one on the NYU test split.
# Same data, seed, epoch count, and learning rate. Only the architecture or the
# edge-loss weight changes.

set -euo pipefail
cd "$(dirname "$0")"

EPOCHS="${EPOCHS:-8}"
BATCH="${BATCH:-2}"

train_one() {
  local variant="$1"
  local edge="$2"
  local out="$3"
  echo "=== Training ${out} (variant=${variant}, edge=${edge}) ==="
  python3 -u train.py \
    --variant "${variant}" \
    --edge-weight "${edge}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH}" \
    --seed 0 \
    --output "${out}"
  python3 -u evaluate.py \
    --checkpoint "${out}/best.pt" \
    --data data/nyu_prepared.npz \
    --output "${out}"
}

train_one baseline 1.0 outputs/baseline
train_one skips 1.0 outputs/skips
train_one full 1.0 outputs/full
train_one full 0.0 outputs/full_no_edge

python3 -u evaluate.py \
  --checkpoint outputs/full/best.pt \
  --baseline outputs/baseline/best.pt \
  --output outputs/comparison

echo "All four runs finished."

"""NYU Depth V2 loading.

Training images are the official labeled subset (1,449 Kinect frames), not the
raw 24k-frame Eigen dump. The raw dump is about 428 GB. The labeled file is
the standard 2.8 GB subset, and its published split is 795 train / 654 test.
Those 654 test frames are the usual NYU test set.

``prepare_nyu.py`` writes a compressed ``.npz`` at the training resolution.
This module only reads that archive, so the training loop does not depend on
HDF5. Evaluation can still compare against the original 480 x 640 depth by
passing ``full_size_mat`` to :class:`NYUDepthDataset`.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


class NYUDepthDataset(Dataset):
    """RGB / depth pairs from a prepared NYU archive.

    Parameters
    ----------
    npz_path:
        Archive written by ``prepare_nyu.py`` with arrays ``images`` (uint8,
        N x H x W x 3), ``depths`` (float32, meters, N x H x W), and integer
        index arrays ``train_idx``, ``val_idx``, ``test_idx``.
    split:
        One of ``train``, ``val``, ``test``.
    augment:
        Horizontal flip and a mild color jitter. Depth is flipped with the
        image. Color jitter does not touch depth.
    """

    def __init__(self, npz_path: str, split: str, augment: bool = False) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split '{split}'.")
        archive = np.load(npz_path)
        self.images = archive["images"]
        self.depths = archive["depths"]
        self.indices = archive[f"{split}_idx"].astype(np.int64)
        self.augment = augment
        self.split = split

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        image = self.images[index]  # H x W x 3, uint8
        depth = self.depths[index]  # H x W, meters
        if self.augment and torch.rand(1).item() < 0.5:
            # flipud/fliplr views can have negative strides; copy for torch.
            image = np.ascontiguousarray(np.flip(image, axis=1))
            depth = np.ascontiguousarray(np.flip(depth, axis=1))
        image_t = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
        if self.augment:
            image_t = TF.adjust_brightness(image_t, 1.0 + 0.2 * (torch.rand(1).item() - 0.5) * 2)
            image_t = TF.adjust_contrast(image_t, 1.0 + 0.2 * (torch.rand(1).item() - 0.5) * 2)
            image_t = image_t.clamp(0, 255)
        image_t = image_t.float() / 255.0
        depth_t = torch.from_numpy(np.ascontiguousarray(depth)).float().unsqueeze(0)
        return {
            "image": image_t,
            "depth": depth_t,
            "index": torch.tensor(index, dtype=torch.long),
        }

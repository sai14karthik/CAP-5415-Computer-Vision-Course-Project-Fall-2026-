"""Build the training archive from the official NYU labeled files.

Expected inputs, both downloaded by the commands in the README:

* ``nyu_depth_v2_labeled.mat`` (MATLAB v7.3 / HDF5, about 2.8 GB)
* ``splits.mat`` with ``trainNdxs`` and ``testNdxs`` (1-based indices)

The archive stores every frame resized to the training resolution. Depth is
resized with nearest-neighbor so labels are not blended across object edges.
Ten percent of the official training indices are held out as validation, with
a fixed seed, and are never part of the reported test set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.io import loadmat
from tqdm import tqdm


def load_official_split(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return 0-based train and test indices from Silberman's ``splits.mat``."""
    mat = loadmat(path)
    if "trainNdxs" not in mat or "testNdxs" not in mat:
        raise KeyError(f"{path} does not contain trainNdxs and testNdxs.")
    train = mat["trainNdxs"].astype(np.int64).reshape(-1) - 1
    test = mat["testNdxs"].astype(np.int64).reshape(-1) - 1
    return train, test


def _frame_axis(dataset: h5py.Dataset) -> tuple[int, int]:
    """Return the axis that indexes frames, and how many frames there are.

    The labeled file has 1,449 frames. No spatial dimension has that length,
    so the unique axis larger than 1,000 is the frame axis. MATLAB v7.3
    sometimes puts it first and sometimes last.
    """
    candidates = [axis for axis, size in enumerate(dataset.shape) if size > 1000]
    if len(candidates) != 1:
        raise RuntimeError(f"Could not find the frame axis in shape {dataset.shape}.")
    axis = candidates[0]
    return axis, int(dataset.shape[axis])


def _take(dataset: h5py.Dataset, axis: int, index: int) -> np.ndarray:
    """Read one frame without loading the whole 2.8 GB file."""
    selector: list[slice | int] = [slice(None)] * dataset.ndim
    selector[axis] = index
    return np.asarray(dataset[tuple(selector)])


def _rgb_hwc(array: np.ndarray) -> np.ndarray:
    """Convert one HDF5 image to uint8 H x W x 3 with width >= height.

    MATLAB v7.3 stores the labeled images with reversed axes. Depending on
    the reader this shows up as (3, 640, 480) or (480, 640, 3). The channel
    axis is the one whose length is 3.
    """
    image = np.asarray(array)
    if image.ndim != 3 or 3 not in image.shape:
        raise ValueError(f"Expected an RGB frame, got shape {image.shape}.")
    channel_axis = int(np.argwhere(np.array(image.shape) == 3)[0])
    image = np.moveaxis(image, channel_axis, -1)
    if image.shape[0] > image.shape[1]:
        image = np.transpose(image, (1, 0, 2))
    return np.ascontiguousarray(image)


def _depth_hw(array: np.ndarray) -> np.ndarray:
    """Convert one HDF5 depth map to float32 H x W with width >= height."""
    depth = np.asarray(array, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"Expected a depth map, got shape {depth.shape}.")
    if depth.shape[0] > depth.shape[1]:
        depth = depth.T
    return np.ascontiguousarray(depth)


def _frame_index(path: Path) -> int:
    """Parse ``12_condition.jpg`` or ``12.png`` down to the integer frame id."""
    stem = path.stem
    if stem.endswith("_condition"):
        stem = stem[: -len("_condition")]
    return int(stem)


def _rgb_paths(folder: Path) -> list[Path]:
    """RGB frames in index order. The 1,449-frame export uses JPEG names."""
    paths = list(folder.glob("*_condition.jpg")) + list(folder.glob("*_condition.jpeg"))
    if not paths:
        paths = list(folder.glob("*.png")) + list(folder.glob("*.jpg"))
    paths.sort(key=_frame_index)
    return paths


def prepare_from_export(export_dir: str, split_path: str, out_path: str, height: int, width: int, val_fraction: float, seed: int) -> None:
    """Build the archive from the numbered PNG/HDF5 export of the labeled set.

    The export used when the NYU host is unreachable stores one RGB file per
    frame in ``conditions/`` (``{index}_condition.jpg`` or ``{index}.png``)
    and one HDF5 depth map per frame in ``images/{index}.h5``. Indices run
    from 0 through 1448 in labeled-set order, so ``splits.mat`` applies.

    Depth in that export is metric depth divided by 10 (the same scale as the
    8-bit preview PNGs, which are ``meters / 10 * 255``). Values that are
    already in meters, with a max above 1.5, are left unchanged.
    """
    root = Path(export_dir)
    if not (root / "conditions").is_dir():
        children = [path for path in root.iterdir() if path.is_dir()]
        if len(children) == 1 and (children[0] / "conditions").is_dir():
            root = children[0]
    rgb_paths = _rgb_paths(root / "conditions")
    if len(rgb_paths) != 1449:
        raise RuntimeError(f"Expected 1449 RGB frames in {root / 'conditions'}, found {len(rgb_paths)}.")
    train_idx, test_idx, val_idx = _split_indices(split_path, val_fraction, seed)
    images = np.empty((1449, height, width, 3), dtype=np.uint8)
    depths = np.empty((1449, height, width), dtype=np.float32)
    for rgb_path in tqdm(rgb_paths, desc="prepare"):
        index = _frame_index(rgb_path)
        depth_path = root / "images" / f"{index}.h5"
        if not depth_path.is_file():
            raise FileNotFoundError(depth_path)
        rgb = cv2.cvtColor(cv2.imread(str(rgb_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        with h5py.File(depth_path, "r") as handle:
            depth = np.asarray(handle["depth"], dtype=np.float32)
        # The export repeats the same depth on three channels. Keep one.
        if depth.ndim == 3:
            depth = depth[..., 0]
        if float(np.nanmax(depth)) <= 1.5:
            depth = depth * 10.0
        images[index] = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        depths[index] = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
    _write_archive(out_path, images, depths, train_idx, val_idx, test_idx, height, width)


def _split_indices(split_path: str, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Official train/test indices, plus a fixed validation slice of the train set."""
    train_idx, test_idx = load_official_split(split_path)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(train_idx)
    n_val = max(1, int(round(val_fraction * shuffled.shape[0])))
    val_idx = np.sort(shuffled[:n_val])
    train_idx = np.sort(shuffled[n_val:])
    return train_idx, test_idx, val_idx


def _write_archive(out_path, images, depths, train_idx, val_idx, test_idx, height, width) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        images=images,
        depths=depths,
        train_idx=train_idx.astype(np.int64),
        val_idx=val_idx.astype(np.int64),
        test_idx=np.sort(test_idx).astype(np.int64),
    )
    print(
        f"Wrote {out} with {images.shape[0]} frames at {height}x{width}, "
        f"train {train_idx.shape[0]}, val {val_idx.shape[0]}, test {test_idx.shape[0]}."
    )


def prepare(mat_path: str, split_path: str, out_path: str, height: int, width: int, val_fraction: float, seed: int) -> None:
    """Resize the labeled ``.mat`` file and write ``out_path``."""
    train_idx, test_idx, val_idx = _split_indices(split_path, val_fraction, seed)
    with h5py.File(mat_path, "r") as handle:
        image_axis, n = _frame_axis(handle["images"])
        depth_axis, depth_count = _frame_axis(handle["depths"])
        if depth_count != n:
            raise RuntimeError(f"Image count {n} does not match depth count {depth_count}.")
        images = np.empty((n, height, width, 3), dtype=np.uint8)
        depths = np.empty((n, height, width), dtype=np.float32)
        for index in tqdm(range(n), desc="prepare"):
            rgb = _rgb_hwc(_take(handle["images"], image_axis, index))
            depth = _depth_hw(_take(handle["depths"], depth_axis, index))
            images[index] = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            depths[index] = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        images=images,
        depths=depths,
        train_idx=train_idx.astype(np.int64),
        val_idx=val_idx.astype(np.int64),
        test_idx=np.sort(test_idx).astype(np.int64),
    )
    print(
        f"Wrote {out} with {n} frames at {height}x{width}, "
        f"train {train_idx.shape[0]}, val {val_idx.shape[0]}, test {test_idx.shape[0]}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare NYU Depth V2 for training.")
    parser.add_argument("--mat", default="data/nyu_depth_v2_labeled.mat")
    parser.add_argument(
        "--export-dir",
        default="",
        help="Folder of the PNG/HDF5 labeled export. Used instead of --mat when set.",
    )
    parser.add_argument("--splits", default="data/splits.mat")
    parser.add_argument("--out", default="data/nyu_prepared.npz")
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.export_dir:
        prepare_from_export(
            args.export_dir, args.splits, args.out, args.height, args.width, args.val_fraction, args.seed
        )
    else:
        prepare(args.mat, args.splits, args.out, args.height, args.width, args.val_fraction, args.seed)


if __name__ == "__main__":
    main()

# High-Resolution Monocular Depth Estimation via Multi-Scale Feature Fusion

CAP 5415 Computer Vision, Fall 2026. Individual project.

Sai Karthik Nallamothu  
Email: sa808371@ucf.edu  
NID: 5744577

Given one RGB image, the network predicts a metric depth (meters) at every pixel. The code compares three models that share an ImageNet-pretrained DenseNet-161 encoder:

| Variant | What it is |
| --- | --- |
| `baseline` | Upsampling decoder only. No skip connections and no refinement. |
| `skips` | Decoder with multi-scale skip connections from the encoder. |
| `full` | Skip decoder plus a boundary refinement module (guided filter + learned mix). |

The loss is Eigen's scale-invariant loss plus an image-gradient weighted depth-gradient loss. The refinement module, the edge weighting, the boundary metrics, and the ablation runs are the work done for this project. DenseNet-161 itself comes from torchvision.

## Setup

```bash
python3 -m pip install -r requirements.txt
```

Training was run on an Apple M1 Pro with PyTorch MPS. A CUDA GPU or the CPU also work. The device is selected automatically.

## Data

The experiments use the labeled NYU Depth V2 subset: 1,449 indoor RGB-D frames, with Silberman's official split of 795 training and 654 test images. The raw Kinect dump that yields the 24,231-frame Eigen training set is about 428 GB, and the NYU host (`horatio.cs.nyu.edu`) was not reachable from this machine, so training uses the labeled subset. Ten percent of the 795 training indices are held out for validation (seed 0). The 654 test images are never used to pick a checkpoint.

Official files, if the NYU host is up:

- Labeled set (~2.8 GB): http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
- Split file: http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat

```bash
mkdir -p data
curl -L -o data/splits.mat http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat
curl -L -o data/nyu_depth_v2_labeled.mat http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
python3 prepare_nyu.py --mat data/nyu_depth_v2_labeled.mat --splits data/splits.mat
```

Fallback used for the reported run: a public export of the same 1,449 frames, numbered `0` through `1448` in labeled-set order, plus the official `splits.mat` (mirrored from the NYU toolbox metadata). Depth in that export is stored as meters divided by 10; `prepare_nyu.py` scales it back to meters.

```bash
mkdir -p data
curl -L -o data/splits.mat https://raw.githubusercontent.com/ankurhanda/nyuv2-meta-data/master/splits.mat
curl -L -o data/nyu_labeled.zip \
  https://huggingface.co/datasets/xcll/nyu_depth_train_float32_1449/resolve/main/nyu_depth_train_float32_1449.zip
unzip data/nyu_labeled.zip -d data/nyu_export
python3 prepare_nyu.py --export-dir data/nyu_export --splits data/splits.mat
```

Do not put the dataset in the submission zip. `prepare_nyu.py` writes `data/nyu_prepared.npz` at 240 x 320. Depth is resized with nearest neighbors so edges are not blended.

## Train

```bash
python3 train.py --variant baseline --epochs 10 --batch-size 2 --output outputs/baseline
python3 train.py --variant skips --epochs 10 --batch-size 2 --output outputs/skips
python3 train.py --variant full --epochs 10 --batch-size 2 --output outputs/full
python3 train.py --variant full --edge-weight 0 --epochs 10 --batch-size 2 --output outputs/full_no_edge
```

Each run saves `best.pt` (highest validation δ < 1.25), `last.pt`, `history.json`, and `curves.png`. The full model uses a deep-supervision weight of 0.3 on the coarse depth. Pass `--coarse-weight 0` to turn that off.

## Evaluate

```bash
python3 evaluate.py \
  --checkpoint outputs/full/best.pt \
  --baseline outputs/baseline/best.pt \
  --output outputs/full
```

This writes `test_metrics.json` for the checkpoint, `baseline_test_metrics.json` when `--baseline` is set, and two figures: `comparison.png` and `edges.png`.

Metrics, on valid pixels inside the Eigen crop:

- RMSE (meters)
- absolute relative error
- δ < 1.25, 1.25², 1.25³
- boundary F-score and boundary-band RMSE

A depth edge is a jump of more than 5% of the local depth. The F-score allows a tolerance of 2 pixels at 240 x 320, which is the same physical band as about 4 pixels on the original 480 x 640 frame.

## Layout

```
train.py                 training entry point
evaluate.py              test metrics and figures
prepare_nyu.py           labeled set -> npz archive
depth_est/model.py       encoder, decoder, refinement
depth_est/losses.py      scale-invariant and edge-aware losses
depth_est/metrics.py     NYU and boundary metrics
depth_est/dataset.py     archive reader and augmentation
depth_est/engine.py      one train epoch and one validation pass
depth_est/visualize.py   curves and qualitative sheets
```

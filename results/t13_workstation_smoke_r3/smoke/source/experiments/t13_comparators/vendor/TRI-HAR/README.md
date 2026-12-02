# TRI-HAR


[![arXiv](https://img.shields.io/badge/arXiv-2608.15621-b31b1b.svg)](https://arxiv.org/abs/2608.15621)
[![ACM](https://img.shields.io/badge/ACM-10.1145%2F3830727.3834824-0085CA.svg)](https://dl.acm.org/doi/10.1145/3830727.3834824)
[![Project Page](https://img.shields.io/badge/Project%20Page-Website-2ea44f.svg)](https://mbaek01.github.io/TRI-HAR/)
![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)

Code for **"Rotation-Invariant Multi-IMU Activity Recognition under Independent Per-Location Orientation Shifts"**, accepted to **UbiComp/ISWC 2026**. The paper link and final BibTeX will be added when they are available.

TRI-HAR targets human activity recognition with multiple wearable IMUs in settings where users reattach sensors across sessions. In that deployment setting, each body location can receive its own unknown orientation offset. TRI-HAR makes robustness to those independent per-location rotations a model property: it treats accelerometer and gyroscope readings as triaxial vector streams, groups streams by physical IMU location, applies a shared SO(3)-equivariant encoder to each location, projects each location to an invariant feature, and fuses only those invariant features for classification.

## Paper Highlights

- Models independent per-location SO(3) orientation shifts instead of assuming one shared global sensor rotation.
- Uses a shared equivariant-to-invariant location encoder before any cross-location fusion.
- Evaluated on PAMAP2, DSADS, Opportunity, and RealDISP against HAR baselines with and without rotation augmentation.
- The paper reports that TRI-HAR preserves macro-F1 under fixed independent per-location rotations and remains practical in live host-side latency tests for 3-IMU and 5-IMU streams.

## Repository Layout

- `main.py`: training and evaluation entry point.
- `configs/config.py`: command-line options and default training settings.
- `configs/data.yaml`: dataset URLs, sampling rates, window sizes, and class counts.
- `configs/model.yaml`: model hyperparameters.
- `dataset_download.py`: downloader for public datasets used by the repo.
- `dataloaders/`: dataset-specific preprocessing and cross-validation splits.
- `models/tri_har_locwise.py`: TRI-HAR location-wise equivariant model.
- `models/tri_har.py`: joint TRI-HAR backbone used by TRI-HAR.
- `models/location_wise.py`: shared-weight location-wise wrappers for scalar baselines.
- `train/rotation.py`: SO(3), axis, sample-level, class-level, and per-location rotation transforms.
- `train/trainer.py`: training loop, early stopping, testing, and score logging.

## Setup

Create an environment with Python 3 and PyTorch, then install the repo requirements:

```bash
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA setup if you plan to train on GPU. The profiling and plotting utilities may also require optional packages such as `thop`.

## Data

The paper evaluates TRI-HAR on four public multi-IMU HAR benchmarks:

- PAMAP2 (`pamap2`)
- DSADS (`dsads`)
- Opportunity (`oppo`)
- RealDISP (`realdisp`)

The repo also contains loaders/configuration for USC-HAD (`uschad`) and Skoda (`skodar`).

Download a dataset into `datasets/` with:

```bash
python3 dataset_download.py --dataset pamap2 --unzip
python3 dataset_download.py --dataset dsads --unzip
python3 dataset_download.py --dataset oppo --unzip
python3 dataset_download.py --dataset realdisp --unzip
```

Dataset paths and window settings come from `configs/data.yaml`. For Opportunity, `--oppo_shoe_frame` selects `body_only`, `nav_only`, or `body_and_nav`.

## Training TRI-HAR

Train and evaluate TRI-HAR on one dataset:

```bash
python3 main.py \
  --model_name tri-har_locwise \
  --data_name pamap2 \
  --gpu 0 \
  --batch_size 128 \
  --train_rot aligned \
  --test_rot aligned
```

By default, `main.py` runs the dataset cross-validation folds, saves checkpoints under `saved/<run-name>/<fold>/best_vali.pth`, and writes metrics to `saved/<run-name>/score.txt`.

## Independent Per-Location Rotation Evaluation

The key paper setting is testing under independent SO(3) orientation shifts at each physical IMU location. TRI-HAR is designed for this condition without requiring rotation augmentation during training:

```bash
python3 main.py \
  --model_name tri-har_locwise \
  --data_name pamap2 \
  --gpu 0 \
  --batch_size 128 \
  --train_rot aligned \
  --test_rot so3 \
  --test_rot_group location \
  --test_rot_fixed True
```

To evaluate an existing run without retraining:

```bash
python3 main.py \
  --model_name tri-har_locwise \
  --data_name pamap2 \
  --gpu 0 \
  --batch_size 128 \
  --train False \
  --test True \
  --test_path saved/<run-name> \
  --test_rot so3 \
  --test_rot_group location \
  --test_rot_fixed True
```

Use the same model and data options that were used for training when loading a saved checkpoint.

## Useful Options

- `--model_name tri-har_locwise`: TRI-HAR.
- `--model_name tri-har`: joint equivariant TRI-HAR baseline.
- `--model_name mlphar`, `mc_cnn`, `tinyhar`, `deepconvlstm`, `sa_har`: scalar HAR baselines.
- Add `_locwise` for location-wise wrappers where implemented, such as `mlphar_locwise`, `mc_cnn_locwise`, `tinyhar_locwise`, `deepconvlstm_locwise`, and `sa_har_locwise`.
- `--train_rot aligned|x|y|z|so3`: rotation used during training.
- `--train_rot_group sample|location`: whether training rotations are shared per sample or independently per location.
- `--test_rot aligned|x|y|z|so3`: rotation used during testing.
- `--test_rot_group class|sample|location`: how test rotations are shared.
- `--test_rot_fixed True`: reuse sampled test rotations across batches for repeatable rotated evaluation.
- `--location_fusion concat|bottleneck_concat|mean_max`: fusion after per-location features are invariant.
- `--location_groups`: custom nested list of triaxial stream indices, or raw xyz channel indices, for non-default sensor layouts.
- `--cv_start_fold` and `--cv_end_fold`: run a subset of cross-validation folds.
- `--save_path`: write a run to a specific directory.

## Citation

Please cite the UbiComp/ISWC 2026 paper when using this code. Final citation metadata will be added after the paper link is public.

```bibtex
@article{baek2026rotation,
  title={Rotation-Invariant Multi-IMU Activity Recognition under Independent Per-Location Orientation Shifts},
  author={Baek, Seungyeol and Chai, Yoonbyung and Lee, Yonghyeon and Choi, Sungjoon and Suh, Sungho},
  journal={arXiv preprint arXiv:2608.15621},
  year={2026}
}
```

Some rotation utilities are adapted from PyTorch3D; see `LICENSE-3RD-PARTY` for third-party notices.

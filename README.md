<p align="center">
  <h1 align="center"><strong>VIStream: Visual-Inertial Fusion with Streaming 3D Model for Robust Tracking and Dense Reconstruction</strong></h1>
  <p align="center">
    <a href="https://tai-z.com/">Yuantai Zhang</a><sup>1</sup>,
    Artem Voronov<sup>1</sup>,
    <a href="https://zhaihongjia.github.io/">Hongjia Zhai</a><sup>1</sup>,
    <a href="https://xingxingzuo.github.io/">Xingxing Zuo</a><sup>1,*</sup>
    <br>
    <sup>1</sup>Mohamed bin Zayed University of Artificial Intelligence (MBZUAI)
    <br>
    <sup>*</sup>Corresponding author
  </p>
</p>

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2612.04142-red)](https://arxiv.org/abs/2612.04142)
[![Project page](https://img.shields.io/badge/Project-page-blue)](https://rcl-robotics.github.io/VIStream/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

**[Paper (arXiv:2612.04142)](https://arxiv.org/abs/2612.04142)** ·
**[Project Page](https://rcl-robotics.github.io/VIStream/)**

</div>

## Overview

VIStream is a streaming monocular visual-inertial odometry and dense reconstruction system. It tightly couples a
sliding-window visual-inertial estimator with a streaming 3D model: the model's depth and pose predictions enter
the optimizer as model-derived factors, with a shared geometric alignment and a per-frame depth scale that absorb
the model's drift and scale variation. The estimator starts from a feature-free visual-inertial initializer, and an
asynchronous CPU–GPU design keeps a 1x replay in real time. The result is metric-scale odometry and a dense,
metric 3D map.

This repository contains:

- the estimator (`ov_msckf`), the feature-free initializer (`ov_init`) and the shared core (`ov_core`);
- the ROS node that serves streaming 3D model predictions ([`ff3d_ros`](ff3d_ros/README.md));
- a configuration profile for each benchmark dataset of the paper (Oxford Spires, KITTI-360, UMA-VI), and two indoor
  reconstruction profiles (TUM-VI, ScaRF);
- tools to run, evaluate, display and refine a sequence (`vistream.sh`, `ov_eval/scripts/`).

External model weights and datasets are not included; see [Installation](#installation) for setup.

The feature-free initializer alone, as published at RSS 2026, is released separately as
[FF-VIO-Init](https://github.com/Yuantai-Z/FF-VIO-Init).

<details>
<summary><b>Abstract</b></summary>

Streaming 3D models enable online dense reconstruction, but accumulated pose drift and inconsistent scale limit their
reliability in robotics. Visual-inertial estimators provide metric motion information yet remain vulnerable to
degraded visual observations. We present VIStream, a tightly coupled system that combines a streaming 3D model with a
visual-inertial estimator for robust pose estimation and real-time metric-scale dense reconstruction. VIStream
incorporates a feature-free visual-inertial initialization method that robustly and reliably estimates the minimal set
of initial states from predicted geometry and inertial measurements within short observation windows. During streaming
estimation, we introduce model-derived factors that tightly fuse model predictions with sensory measurements within a
unified graph optimization framework. To accommodate drift and scale variation in model predictions, we propose model
adaptation parameters comprising shared geometric alignment and per-frame depth-scale. A hybrid keyframe architecture
and asynchronous CPU–GPU execution enable real-time estimation alongside streaming model inference. Extensive
experiments across indoor and outdoor environments, varied motion regimes, and visually degraded conditions
demonstrate accurate odometry, robust tracking, and finely detailed metric reconstruction. Compared with baselines,
VIStream reduces ATE by 13% on Oxford Spires and mean relative translation error by 32% on KITTI-360. It also
significantly improves dense reconstruction quality on the Oxford Spires dataset, increasing the F1 score at a 10 cm
from 0.16 to 0.45. On UMA-VI, VIStream achieves the highest success rate under visually degraded conditions.

</details>

## Contents

1. [Requirements](#requirements)
2. [Installation](#installation)
3. [Data Preparation](#data-preparation)
4. [Quick Start](#quick-start)
5. [Configuration and Outputs](#configuration-and-outputs)
6. [Evaluation and Paper Reproduction](#evaluation-and-paper-reproduction)
7. [Troubleshooting](#troubleshooting)
8. [Pure Mapping Mode: Offline Refinement](#pure-mapping-mode-offline-refinement)
9. [Citation and License](#citation)

## Requirements

### C++ / ROS

- Ubuntu 20.04 with ROS 1 Noetic, `catkin_tools` (`python3-catkin-tools`) and `python3-venv`
- Ceres Solver, Eigen3, OpenCV 4 with contrib modules, Boost (system, filesystem, thread, date_time) and LAPACK
  (Ubuntu packages `libceres-dev libeigen3-dev libopencv-dev libopencv-contrib-dev libboost-system-dev libboost-filesystem-dev libboost-thread-dev libboost-date-time-dev liblapack-dev`)
- Optional: Intel MKL for a faster marginalization, selected at run time with `VISTREAM_LAPACK_LIBRARY`

### GPU / CUDA

- One NVIDIA GPU with a driver that supports CUDA 12.8 (driver ≥ 570)
- PyTorch 2.8.0 + CUDA 12.8 (`torch==2.8.0 torchvision==0.23.0`, the versions HorizonStream names) in `MODEL_PYTHON`
  and in `OFFLINE_PYTHON`

### Python environments

VIStream uses up to four interpreters, each set in `vistream.env`:

| Variable | Role | Requirements |
|---|---|---|
| `VISTREAM_PYTHON` | Packages the run output, evaluates the trajectory and builds the display cloud | Python 3.8 (the ROS Noetic one, or a venv created with `--system-site-packages`) with numpy, scipy ≥ 1.4, h5py ≥ 3.10 (both from pip), PyYAML, OpenCV ≥ 4.4, matplotlib ≥ 3.5, Pillow |
| `MODEL_PYTHON` | Runs the HorizonStream ROS node | HorizonStream's environment (Python 3.11 tested) with PyTorch 2.8.0 + CUDA 12.8, plus `pip install rospkg catkin_pkg` |
| `RENDER_PYTHON` | Renders the display figures (optional; default `VISTREAM_PYTHON`) | numpy, matplotlib, Pillow and numba, and optional aiohttp for the full-resolution web viewer |
| `OFFLINE_PYTHON` | Offline refinement of the map (on by default) | Python ≥ 3.11 with GTSAM 4.3, numpy, scipy, PyTorch 2.8, OpenCV ≥ 4.4 with SIFT |

## Installation

Clone this repository and HorizonStream, and download the HorizonStream checkpoint
(<https://huggingface.co/NicolasCC/HorizonStream>):

```bash
git clone https://github.com/RCL-Robotics/VIStream
git clone https://github.com/3DAgentWorld/HorizonStream
git -C HorizonStream checkout 9602f53
# place the checkpoint at HorizonStream/checkpoints/HorizonStream.pt (or set MODEL_CHECKPOINT)
```

### Option A — Docker (recommended for a quick setup)

[`docker/Dockerfile`](docker/Dockerfile) builds Ubuntu 20.04 with CUDA 12.8, ROS Noetic, the estimator in a catkin
workspace and the Python environments. HorizonStream (source and weights), the datasets and the outputs are mounted
when the container starts. See [`docker/README.md`](docker/README.md) for prerequisites, mounts and details.

```bash
docker build -f docker/Dockerfile -t vistream .
docker run --rm -it --gpus all --network host --shm-size 8g \
  -v /path/to/HorizonStream:/opt/HorizonStream:ro \
  -v /path/to/checkpoints:/checkpoints:ro \
  -v /path/to/datasets:/data:ro \
  -v /path/to/outputs:/outputs \
  -v vistream-cache:/root/.cache \
  vistream
# inside the container
./vistream.sh --check
```

### Option B — Native Ubuntu 20.04 / ROS 1 Noetic

1. Install the C++ dependencies above and ROS Noetic (`ros-noetic-desktop-full`), then create the Python
   environments of the table.
2. Describe your machine in `vistream.env`:

   ```bash
   cd VIStream
   cp vistream.env.example vistream.env
   ```

   | Key | Meaning |
   |---|---|
   | `VISTREAM_WS` | Catkin workspace that builds this checkout (created on the first run; must not lie inside another workspace) |
   | `HORIZONSTREAM_SOURCE_PATH` | HorizonStream clone at commit `9602f53` |
   | `MODEL_PYTHON` | Interpreter of the HorizonStream environment |
   | `MODEL_CHECKPOINT` | Checkpoint; empty: `<HORIZONSTREAM_SOURCE_PATH>/checkpoints/HorizonStream.pt` |

   See [`vistream.env.example`](vistream.env.example) for optional settings (output directory, GPU index, MKL LAPACK,
   sky mask, SALAD place recognition, `LD_PRELOAD_MODEL`). Shell environment variables take precedence over
   `vistream.env`.
3. Check the setup without running anything:

   ```bash
   ./vistream.sh --check     # add --no-offline or --offline-appearance to check for those modes
   ```

`vistream.sh` creates and builds the catkin workspace on its first run. To build by hand instead (keep conda off
`PATH` so that CMake finds the system Boost and Python; `vistream.sh` strips it for you):

```bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/catkin_ws/src && ln -s "$PWD" ~/catkin_ws/src/VIStream
cd ~/catkin_ws
rosdep install --from-paths src --ignore-src --rosdistro noetic -r -y
catkin build ov_core ov_eval ov_init ov_msckf ff3d_ros --cmake-args -DCMAKE_BUILD_TYPE=Release
```

## Data Preparation

Every dataset is played from a ROS bag holding one monocular camera and the IMU. The benchmark datasets of the paper
are Oxford Spires, KITTI-360 and UMA-VI; the indoor configurations for TUM-VI and ScaRF are
listed in [Indoor mapping configurations](#indoor-mapping-configurations-tumvi-and-scarf).

**Oxford Spires.** The rosbags of the release hold the camera images before white balance; the release ships the
white-balanced images separately in `<session>/raw/images.zip`, and the paper's runs used those.
`scripts/oxford/build_wb_bag.py` writes one white-balanced bag per session (and joins the two raw bags of
keble-college-04, keble-college-05 and christ-church-02):

```bash
scripts/oxford/build_wb_bag.py /data/OxfordSpires/sequences/2024-03-12-keble-college-02 \
  /data/OxfordSpires/wb/2024-03-12-keble-college-02.bag
```

The builder writes an lz4-compressed bag. For a real-time replay, play an uncompressed copy (for example
`rosbag decompress <bag>`, optionally after `rosbag filter` to keep only the cam0 and IMU topics); decompressing lz4
chunks during playback costs CPU time that the estimator needs.

Ground truth is found automatically only for a bag at `<session>/raw/rosbag/<bag>.bag`; for a bag elsewhere (such as
the white-balanced one), pass `--gt <session>/processed/trajectory/gt-tum.txt`.

**KITTI-360.** Convert a drive of the raw release (`data_2d_raw/` and `data_poses/`) to a bag; `--rgb` writes colour
images (for a coloured display) instead of mono8:

```bash
scripts/kitti360/kitti360_to_bag.py --root /data/KITTI-360 --seq 2013_05_28_drive_0003_sync
# -> /data/KITTI-360/bags/2013_05_28_drive_0003_sync.bag
```

Drives `0003` and `0007` find their ground truth in `ov_data/kitti360/dataset-000{3,7}.txt` without `--gt`. For other
drives, write it with `scripts/kitti360/kitti360_gt_to_tum.py --root /data/KITTI-360 --seq <drive> --out <file>` and
pass `--gt <file>`.

**UMA-VI.** Download the archives (Zenodo record 7809282) and convert one extracted sequence to a bag of the left
uEye camera (`cam2`, the default):

```bash
ov_eval/scripts/download_uma_vi.sh /data/UMA_VI/archives
ov_eval/scripts/convert_uma_vi_to_bag.py /data/UMA_VI/sequences/<sequence> /data/UMA_VI/bags/<sequence>_cam2.bag
```

With the layout `<root>/bags/<sequence>_cam2.bag` and `<root>/sequences/<sequence>/`, the ground truth
`<root>/sequences/<sequence>/imu0_trajectory.csv` is found automatically.

## Quick Start

### One command per sequence: `vistream.sh`

`./vistream.sh DATASET BAG` builds the workspace, runs the sequence with the dataset's configuration profile, evaluates the
trajectory when ground truth is given or found, and builds the display: the dense point cloud after the
[offline refinement](#pure-mapping-mode-offline-refinement), a view page and two
renders.

```bash
./vistream.sh --check
./vistream.sh oxford /data/OxfordSpires/wb/2024-03-12-keble-college-02.bag \
  --gt /data/OxfordSpires/sequences/2024-03-12-keble-college-02/processed/trajectory/gt-tum.txt
./vistream.sh kitti360 /data/KITTI-360/bags/2013_05_28_drive_0003_sync.bag
./vistream.sh uma-vi /data/UMA_VI/bags/<sequence>_cam2.bag
```

The three benchmark profiles of the paper:

| Dataset | Profile | Optimizer frames / model inference | Notes | Ground truth found automatically |
|---|---|---|---|---|
| `oxford` | `config/oxford_spires/` | 10 Hz / 5 Hz | Fisheye cam0, white-balanced images | `<session>/processed/trajectory/gt-tum.txt` for a bag in `<session>/raw/rosbag/` |
| `kitti360` | `config/kitti360/` | 5 Hz / 5 Hz | Rectified `image_00` | `ov_data/kitti360/dataset-0003.txt`, `dataset-0007.txt` |
| `uma-vi` | `config/uma_vi/` | 10 Hz / 5 Hz | Left uEye camera (`cam2`) | `<root>/sequences/<sequence>/imu0_trajectory.csv` |

The indoor mapping configurations `tumvi` and `scarf` are listed in
[Indoor mapping configurations](#indoor-mapping-configurations-tumvi-and-scarf).

Every dataset plays its bag at 1x by default.

The stages are `build`, `run`, `evaluate` and `display`. The most useful options:

| Option | Effect |
|---|---|
| `--gt FILE` | Ground-truth trajectory (default: the dataset's own file, if found) |
| `--skip STAGE [STAGE ...]` | Leave out stages, e.g. `--skip build display` |
| `--run-dir DIR` | Resume an existing run directory instead of starting a new one |
| `--no-offline` | Display the map as the run estimated it, without the offline refinement |
| `--offline-appearance` | Offline refinement also finds loops by SALAD place recognition |
| `--dry-run` | Print every command without running anything |

`./vistream.sh --help` lists the full set, including `--name`, `--output`, `--start`, `--duration`, `--rate` and
`--config`.

The first run on a new machine, and the first run of each dataset, compiles HorizonStream's GPU kernels; the first
model calls then take 20–55 s and the run fails its asynchronous-inference check. Warm up with 90 s of any bag of the
dataset first (`--duration 90 --skip evaluate display`); the compiled kernels are cached in the home directory.

### Real-time operation

The benchmark profiles run in real time at 1x replay. One reference run per dataset, on a single idle NVIDIA GPU:

| Sequence | Real-time factor (wall / data time) | Tracking accuracy |
|---|---|---|
| Oxford Spires keble-college-02 (white-balanced, uncompressed bag) | 1.00 | ATE 0.53 m |
| KITTI-360 drive 0003 | 0.98 | t_rel 1.50 % |
| UMA-VI hall1-rev-eng (`cam2`) | 0.97 | endpoint drift 0.565 m |

For the best real-time margin, optionally set `VISTREAM_LAPACK_LIBRARY=/path/to/libmkl_rt.so` (Intel MKL) in
`vistream.env`; left empty, the system LAPACK is used.

### Separate stages: `vistream_pipeline.py`

`ov_eval/scripts/vistream_pipeline.py` runs one stage at a time with the same profiles (every subcommand has `--help`):

```bash
ov_eval/scripts/vistream_pipeline.py run oxford --bag "$BAG" --run-dir "$RUN_DIR" --cuda-device 0
ov_eval/scripts/vistream_pipeline.py evaluate oxford --run-dir "$RUN_DIR" --ground-truth "$GT"
ov_eval/scripts/vistream_pipeline.py display all "$RUN_DIR/display/sequence-offline.yaml"
```

## Configuration and Outputs

### Profiles

Each dataset has a configuration file, with its Kalibr camera and IMU files beside it:

```text
config/oxford_spires/estimator_config.yaml       # paper benchmark
config/kitti360/estimator_config.yaml            # paper benchmark
config/uma_vi/estimator_config.yaml              # paper benchmark
config/tum_vi/estimator_config.yaml              # indoor reconstruction
config/scarf/estimator_config.yaml               # indoor reconstruction
```

Edit a YAML file or pass `--config FILE` to override parameters.

### Outputs

A run directory (`$VISTREAM_OUTPUT/<dataset>_<sequence>_<UTC time>/` by default) holds:

| Path | Content |
|---|---|
| `run.vistream.h5` | Canonical output: metric poses, model depth, confidence, intrinsics and camera poses |
| `estimate.txt` | The estimator's trajectory file |
| `evaluation.json`, `evaluation/tracking.tum` | Tracking metric and scored trajectory (see [Evaluation](#evaluation-and-paper-reproduction)) |
| `display/work-offline/figures/*.png` | Top-down and oblique renders |
| `display/work-offline/page/index.html` | Interactive view page, served by `vistream_display.py serve` |

The run file stores depth, not points: the display flow and `vistream_pipeline.py export-reconstruction` build point
clouds from it.

## Evaluation and Paper Reproduction

### Tracking

`vistream.sh` runs the evaluation as its `evaluate` stage. The metric is the paper's: full-trajectory ATE RMSE under
SE(3) alignment (Oxford Spires, KITTI-360) or the endpoint drift (UMA-VI, whose ground truth covers only the
start and the end of a session), with the share of the ground truth the estimate covers. For an existing run:

```bash
ov_eval/scripts/evaluate_vistream_run.py oxford --run-dir "$RUN_DIR" --ground-truth "$GT"
# or, equivalently
ov_eval/scripts/vistream_pipeline.py evaluate oxford --run-dir "$RUN_DIR" --ground-truth "$GT"
```

It writes `$RUN_DIR/evaluation.json` and `$RUN_DIR/evaluation/tracking.tum`. `--alignments se3 sim3` adds Sim(3),
the alignment the paper uses for RGB-only methods.

### KITTI-360 relative translation error

The paper's KITTI-360 metric, the relative errors over 100–800 m segments (KITTI odometry devkit):

```bash
scripts/kitti360/evaluate_rte.py --root /data/KITTI-360 --drive 0003 --estimate "$RUN_DIR/evaluation/tracking.tum"
```

### Oxford Spires reconstruction

The paper's reconstruction tables use their own map export and the Oxford Spires reconstruction benchmark (which
needs Open3D and the dataset's `oxspires_tools`):

```bash
# 1. Export the map in the ground-truth trajectory frame
scripts/oxford/export_map.py --run "$RUN_DIR/run.vistream.h5" --estimate "$RUN_DIR/evaluation/tracking.tum" \
  --ground-truth "$SESSION/processed/trajectory/gt-tum.txt" --images-zip "$SESSION/raw/images.zip" \
  --calibration "$OXFORD_SPIRES/calibration/cam0.yaml" --output maps/keble-college-02

# 2. Score it against the terrestrial laser scan
scripts/oxford/evaluate_map.py --map maps/keble-college-02.npy --session 2024-03-12-keble-college-02 \
  --gt-cloud gt/keble-college/gt_cloud_merged.pcd --gt-octomap gt/keble-college/gt_cloud.bt \
  --ground-truth "$SESSION/processed/trajectory/gt-tum.txt" --output maps/keble-college-02.metrics.json
```

The release has no reconstruction ground truth for the Bodleian Library site;
`scripts/oxford/build_bodleian_ground_truth.py <individual_cloud_e57 folder> <output folder>` builds it from the
site's terrestrial scans. Bodleian Library 02 uses `calibration/calibration-sequences-2024-06-29/cam0.yaml` of the
release in step 1.

`vistream_pipeline.py evaluate ... --reconstruction-ground-truth FILE --reconstruction-threshold 0.10` scores any run
against a reference point cloud you supply (Accuracy, Completeness, Chamfer-L1, F1).

Due to asynchronous CPU–GPU execution, single-run results may vary slightly from the multi-run medians reported in
the paper.

## Troubleshooting

- **HorizonStream node fails with a libffi / `_ctypes` / `libffi.so.7` error.** The conda Python of `MODEL_PYTHON` and
  ROS load different libffi versions. Set `LD_PRELOAD_MODEL=/usr/lib/x86_64-linux-gnu/libffi.so.7` in `vistream.env`
  (the Docker image sets it already).
- **Manual `catkin build` picks up conda's Boost, Python or CMake.** Remove conda from `PATH` (e.g. `conda deactivate`
  until no environment is active) before configuring the workspace. `vistream.sh` does this itself.
- **Resuming after a failed display stage stops with "output files already exist".** The display tools do not
  overwrite partial outputs. Delete `<run>/display/` (or only `<run>/display/work-offline/`) and resume with
  `./vistream.sh <dataset> <bag> --run-dir <run> --skip build run evaluate`.
- **The run fails its asynchronous-inference check, or drops many model predictions.** On the first run,
  HorizonStream was compiling its kernels; run the 90 s warm-up. Otherwise the CPU or GPU is shared: other GPU jobs on
  the same device, or other CPU-heavy processes, slow the model and the estimator below real time. Run on an idle GPU
  (`CUDA_DEVICE`) and keep the replay at 1x.

## Pure Mapping Mode: Offline Refinement

If your primary goal is a dense 3D map rather than online-only odometry, use the offline refinement. It
post-processes a finished run, without ground truth and without running the estimator again:

- **Loop closure:** revisits (from poses, or SALAD with `--offline-appearance`) verified by SIFT + PnP in a GTSAM pose graph.
- **Dense per-frame depth scale:** one scale correction per depth frame from the agreement of overlapping frames.
- **Multi-view depth fusion:** each pixel moves along its ray to the weighted mean of overlapping views.

The result is a clean, globally consistent metric map. The refinement is on by default in `vistream.sh`:

```bash
# Odometry and mapping: the refinement is on by default (--no-offline turns it off)
./vistream.sh <dataset> <bag>
./vistream.sh <dataset> <bag> --no-offline           # the map as the run estimated it
./vistream.sh <dataset> <bag> --offline-appearance   # also find loops by place recognition (long drives)

# Mapping only: refine the map of an existing run again, without building, replaying or evaluating
./vistream.sh <dataset> <bag> --run-dir <run_dir> --skip build run evaluate
./vistream.sh <dataset> <bag> --run-dir <run_dir> --skip build run evaluate --offline-appearance

# Interactive view of the refined map (http://127.0.0.1:8765 by default; --port to change)
"$VISTREAM_PYTHON" ov_eval/scripts/vistream_display.py serve <run_dir>/display/sequence-offline.yaml

# Loop-closed trajectory: move a TUM trajectory of the run with the refinement's corrections
"$OFFLINE_PYTHON" ov_eval/scripts/vistream_offline.py trajectory \
  --corrections <run_dir>/display/work-offline/<export>/offline/corrections.npz \
  --input <run_dir>/evaluation/tracking.tum --output <run_dir>/tracking-offline.tum
```

`<export>` is the refined export directory under `display/work-offline/`.

Caveats:

- **Keep the 1x replay in the initial run.** Do not use `--rate 0` for mapping: unpaced replay outruns HorizonStream,
  which then drops more than half of the depth frames.
- The refinement needs `OFFLINE_PYTHON` (Python ≥ 3.11, GTSAM 4.3, PyTorch 2.8, OpenCV with SIFT);
  `--offline-appearance` also needs `SALAD_BACKBONE` and `SALAD_WEIGHTS`.

`vistream.sh` automatically applies suitable outdoor or indoor point-cloud filtering and offline refinement defaults
for each dataset. For custom filter settings, edit `<run_dir>/display/sequence-offline.yaml` and rerun
`vistream_display.py all <run_dir>/display/sequence-offline.yaml`.

### Indoor mapping configurations (`tumvi` and `scarf`)

In addition to the three paper benchmarks, `config/tum_vi/` and `config/scarf/` provide ready-to-use indoor
reconstruction configurations with online calibration and indoor mapping defaults:

```bash
./vistream.sh tumvi /path/to/dataset-room1_512_16.bag
./vistream.sh scarf /path/to/r02.bag
```

## Citation

If you use VIStream, please cite:

```bibtex
@article{zhang2026vistream,
  title   = {{VIStream}: Visual-Inertial Fusion with Streaming {3D} Model for Robust Tracking and Dense
             Reconstruction},
  author  = {Zhang, Yuantai and Voronov, Artem and Zhai, Hongjia and Zuo, Xingxing},
  journal = {arXiv preprint arXiv:2612.04142},
  year    = {2026}
}
```

For the feature-free initializer, please cite:

```bibtex
@inproceedings{zhang2026ffvioinit,
  title     = {Efficient Feature-Free Initialization for Monocular Visual-Inertial
               Systems Using a Feed-Forward 3D Model},
  author    = {Zhang, Yuantai and Yang, Jiaqi and Zeng, Huajian and Chen, Changhao
               and Li, Haoang and Li, Liang and Song, Dezhen and Zuo, Xingxing},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2026},
  doi       = {10.15607/RSS.2026.XXII.047}
}
```

## License

This repository is released under the GNU General Public License v3.0. See [`LICENSE`](LICENSE) and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Acknowledgements

VIStream is built on [OpenVINS](https://github.com/rpng/open_vins) and uses the streaming 3D model
[HorizonStream](https://github.com/3DAgentWorld/HorizonStream). HorizonStream and its checkpoints are not part of this
repository and remain under their own licenses and terms; respect each upstream project's license.

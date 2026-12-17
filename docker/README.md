# VIStream in Docker

The image holds everything VIStream needs except the model and the data: Ubuntu 20.04 with CUDA 12.8, ROS Noetic,
the estimator built in a catkin workspace, and three Python environments. HorizonStream (source and checkpoint),
datasets and outputs are mounted when the container starts.

| Inside the container | What |
|---|---|
| `/opt/vistream/VIStream` | this repository (copied at build time; the working directory) |
| `/opt/vistream/ws` | its catkin workspace, built at image build time (`VISTREAM_WS`) |
| `/opt/venvs/vistream/bin/python` | Python 3.8 of ROS Noetic + numpy, scipy, h5py, OpenCV, matplotlib, numba (`VISTREAM_PYTHON`, `RENDER_PYTHON`) |
| `/opt/conda/envs/horizonstream/bin/python3` | Python 3.11 + PyTorch 2.8 (CUDA 12.8) + rospkg, catkin_pkg (`MODEL_PYTHON`) |
| `/opt/conda/envs/vistream-offline/bin/python` | Python 3.11 + GTSAM 4.3, PyTorch, OpenCV with SIFT, numba (`OFFLINE_PYTHON`) |
| `/opt/vistream/VIStream/docker/vistream.docker.env` | the settings `vistream.sh` reads (`VISTREAM_ENV` points at it) |

Mount points the settings expect:

| Mount | Holds |
|---|---|
| `/opt/HorizonStream` | the HorizonStream source tree at commit `9602f53` (the root holding `horizonstream/` and `configs/`) |
| `/checkpoints` | `HorizonStream.pt` (and, optionally, `skyseg.onnx` and the SALAD weights) |
| `/data` | the datasets (read-only is fine) |
| `/outputs` | the run directories |

## Prerequisites

- Linux with an NVIDIA GPU and a driver that supports CUDA 12.8 (driver ≥ 570).
- Docker ≥ 23 (BuildKit) and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
  Check it with `docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu20.04 nvidia-smi`.
- About 40 GB of free disk space for the build.
- A HorizonStream clone and its checkpoint (see the main README, "Requirements").

## Build

From the repository root:

```bash
docker build -f docker/Dockerfile -t vistream .
```

The repository is copied into the image and built with `catkin build`, so the image matches the checkout it was built
from; rebuild the image after changing the code (or mount the checkout over `/opt/vistream/VIStream`, see
"Developing with the image" below). Build arguments, with their defaults:

| Argument | Default |
|---|---|
| `CUDA_IMAGE` | `nvidia/cuda:12.8.1-devel-ubuntu20.04` |
| `TORCH_VERSION`, `TORCHVISION_VERSION` | `2.8.0`, `0.23.0` (the versions HorizonStream names) |
| `TORCH_INDEX_URL` | `https://download.pytorch.org/whl/cu128` |
| `MINIFORGE_VERSION` | `24.11.3-0` |

## HorizonStream's own requirements

The `horizonstream` environment comes with PyTorch, numpy, scipy, OpenCV, einops, omegaconf, huggingface_hub,
safetensors, rospkg and catkin_pkg. If the HorizonStream checkout needs more packages, install its requirements once
and keep them in a derived image:

```bash
docker run --gpus all --name vistream-hs-setup \
  -v /path/to/HorizonStream:/opt/HorizonStream:ro \
  vistream /opt/conda/envs/horizonstream/bin/pip install -r /opt/HorizonStream/requirements.txt
docker commit vistream-hs-setup vistream:hs && docker rm vistream-hs-setup
```

and use `vistream:hs` below. For a one-off container, `-e MODEL_PIP_INSTALL=1` does the same install at start.

## Run

Start a shell in the container with the GPU, the mounts and a volume for the cache (HorizonStream compiles its GPU
kernels on the first run and caches them in the home directory; the volume keeps them between containers):

```bash
docker run --rm -it --gpus all --network host --shm-size 8g \
  -v /path/to/HorizonStream:/opt/HorizonStream:ro \
  -v /path/to/checkpoints:/checkpoints:ro \
  -v /path/to/datasets:/data:ro \
  -v /path/to/outputs:/outputs \
  -v vistream-cache:/root/.cache \
  vistream
```

`--network host` lets the browser on the host reach the view page (`vistream_display.py serve` listens on
`127.0.0.1:8765`); each run starts its own ROS master inside the container. No display or X11 forwarding is needed.

Inside the container, in `/opt/vistream/VIStream`:

```bash
# Check ROS, catkin, HorizonStream, the checkpoint and the Python environments without running anything
# (add --no-offline or --offline-appearance to check for those modes).
./vistream.sh --check

# Default: build (a no-op, the image already built it), run, evaluate, display with the offline refinement.
./vistream.sh kitti360 /data/KITTI_360/<drive>.bag --gt ov_data/kitti360/dataset-0003.txt
./vistream.sh uma-vi /data/UMA_VI/bags/<sequence>_cam2.bag
./vistream.sh oxford /data/OxfordSpires/wb/<session>.bag \
  --gt /data/OxfordSpires/sequences/<session>/processed/trajectory/gt-tum.txt

# The first run of each dataset compiles HorizonStream's kernels; warm up with 90 s of any bag first.
./vistream.sh kitti360 /data/KITTI_360/<drive>.bag --duration 90 --name warmup --skip evaluate display
```

Any setting can be overridden from the host with `docker run -e KEY=VALUE` (for example `-e CUDA_DEVICE=1`), since
variables in the environment take precedence over `docker/vistream.docker.env`. A single command also works without a
shell: `docker run ... vistream ./vistream.sh --check`.

### Offline refinement and pure mapping

The display stage refines the map by default (loop closure, per-frame scale, fusion) in `OFFLINE_PYTHON`. To redo only
the mapping of a finished run, resume it and skip the other stages; this needs neither the built workspace nor
HorizonStream, only the run directory and the bag:

```bash
# Refined map again (for example after changing the display sequence file).
./vistream.sh kitti360 /data/KITTI_360/<drive>.bag --run-dir /outputs/<run> --skip build run evaluate

# The map as the run estimated it, without the refinement.
./vistream.sh kitti360 /data/KITTI_360/<drive>.bag --run-dir /outputs/<run> --skip build run evaluate --no-offline

# The refinement with appearance-based loop candidates (SALAD place recognition).
./vistream.sh kitti360 /data/KITTI_360/<drive>.bag --run-dir /outputs/<run> --skip build run evaluate \
  --offline-appearance
```

`--offline-appearance` needs the DINOv2 ViT-B/14 backbone weights (`dinov2_vitb14_pretrain.pth`) and the SALAD
checkpoint (`dino_salad.ckpt`): put them under `/checkpoints` and pass
`-e SALAD_BACKBONE=/checkpoints/dinov2_vitb14_pretrain.pth -e SALAD_WEIGHTS=/checkpoints/dino_salad.ckpt` (or set
them in `docker/vistream.docker.env`). The
DINOv2 model code is fetched through the PyTorch hub on first use (network access, or an existing hub cache in the
`vistream-cache` volume).

## Outputs

Everything lands under `/outputs` (the host folder mounted there):

| Path | Contents |
|---|---|
| `/outputs/<dataset>_<sequence>_<UTC time>/` | the run: `run.vistream.h5`, logs, trajectories, `completed.marker` |
| `/outputs/<run>.oneclick/` | the logs of each stage and `oneclick.json` (stages, outputs, commit) |
| `/outputs/<run>/display/work-offline/` | the refined display cloud; renders in `figures/` |
| `/outputs/<run>/display/work/` | the same without the refinement (`--no-offline`) |

The end-of-run summary prints the ATE, the number of active loops and the command that serves the view page, for
example `/opt/venvs/vistream/bin/python ov_eval/scripts/vistream_display.py serve /outputs/<run>/display/sequence-offline.yaml`.

Files are written as root. To own them on the host, run the container as yourself with
`--user "$(id -u):$(id -g)"` and add `--skip build` to `vistream.sh` (the workspace is already built; catkin cannot
refresh its root-owned bookkeeping as another user). The entry point moves `HOME` to `/tmp/vistream-home` when the
home directory is not writable, so mount the cache volume there instead (`-v vistream-cache:/tmp/vistream-home/.cache`).

## Developing with the image

To run a modified checkout without rebuilding the image, mount it over the copy and let the build stage rebuild the
workspace incrementally:

```bash
docker run ... -v "$PWD":/opt/vistream/VIStream vistream ./vistream.sh <dataset> <bag>
```

The workspace was configured for `/opt/vistream/VIStream`, so the mounted checkout must stay at that path.

## Troubleshooting

- **`could not select device driver "" with capabilities: [[gpu]]`** or `nvidia-smi` missing in the container: the
  NVIDIA Container Toolkit is not installed or Docker was not restarted after `nvidia-ctk runtime configure`.
- **`CUDA error: no kernel image` / `CUDA driver version is insufficient`**: the host driver is older than CUDA 12.8
  needs. Update the driver, or rebuild with an older `CUDA_IMAGE` and the matching `TORCH_INDEX_URL`.
- **Only some GPUs are wanted**: `--gpus '"device=1"'` makes that GPU index 0 inside the container, so keep
  `CUDA_DEVICE=0`.
- **HorizonStream node fails with a libffi or `_ctypes` error**: the conda Python and ROS load different libffi
  versions; the runners preload `LD_PRELOAD_MODEL` (`/usr/lib/x86_64-linux-gnu/libffi.so.7`, installed in the image).
  The image sets it by default; pass another path with `-e LD_PRELOAD_MODEL=...` only if you replace the base image.
- **`ModuleNotFoundError` in the HorizonStream node**: the checkout needs packages the image does not have; see
  "HorizonStream's own requirements".
- **The first run fails its asynchronous-inference check**: HorizonStream was compiling its kernels; run the 90 s
  warm-up above, and keep the `vistream-cache` volume.
- **Shared-memory errors from PyTorch**: raise `--shm-size`.
- **Faster marginalization**: install MKL in an environment (for example
  `/opt/conda/envs/vistream-offline/bin/pip install mkl`) and set `VISTREAM_LAPACK_LIBRARY` to its `libmkl_rt.so.2`.

# syntax=docker/dockerfile:1
#
# VIStream: ROS Noetic + CUDA image with the estimator built and the three Python environments installed.
# Build from the repository root:
#
#   docker build -f docker/Dockerfile -t vistream .
#
# HorizonStream (source and checkpoint), datasets and outputs are NOT part of the image; mount them at run time
# (see docker/README.md).

ARG CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu20.04
FROM ${CUDA_IMAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=Etc/UTC

# ---------------------------------------------------------------------------------------------------------------
# System packages, ROS Noetic and the C++ build dependencies (ov_core, ov_init, ov_msckf, ov_eval, ff3d_ros)

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg lsb-release tzdata \
 && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
        > /etc/apt/sources.list.d/ros1.list \
 && rm -rf /var/lib/apt/lists/*

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        build-essential cmake git pkg-config unzip bzip2 procps psmisc \
        python3 python3-dev python3-pip python3-venv \
        python3-catkin-tools python3-rospkg python3-catkin-pkg \
        ros-noetic-ros-base \
        ros-noetic-cmake-modules \
        ros-noetic-cv-bridge \
        ros-noetic-image-transport \
        ros-noetic-tf \
        ros-noetic-rosbag \
        ros-noetic-sensor-msgs \
        ros-noetic-geometry-msgs \
        ros-noetic-nav-msgs \
        ros-noetic-std-msgs \
        ros-noetic-visualization-msgs \
        libeigen3-dev \
        libboost-system-dev libboost-filesystem-dev libboost-thread-dev libboost-date-time-dev \
        libopencv-dev libopencv-contrib-dev \
        libceres-dev libgoogle-glog-dev libgflags-dev libsuitesparse-dev \
        libopenblas-dev liblapack-dev \
        libffi7 \
 && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------------------------------------------
# Python 1: VISTREAM_PYTHON (Python 3.8 of ROS Noetic, venv with the system site packages so rosbag and rospy import)
# Packages the run output, evaluates, builds the display cloud and renders (numba); onnxruntime for the sky mask.

ENV VISTREAM_VENV=/opt/venvs/vistream
RUN python3 -m venv --system-site-packages "${VISTREAM_VENV}" \
 && "${VISTREAM_VENV}/bin/pip" install --no-cache-dir --upgrade "pip==24.0" \
 && "${VISTREAM_VENV}/bin/pip" install --no-cache-dir \
        "numpy==1.23.5" \
        "scipy==1.10.1" \
        "h5py==3.11.0" \
        "PyYAML==6.0.1" \
        "opencv-python-headless==4.10.0.84" \
        "matplotlib==3.7.5" \
        "Pillow==10.4.0" \
        "numba==0.58.1" \
        "onnxruntime==1.16.3"

# ---------------------------------------------------------------------------------------------------------------
# Conda (Miniforge) for the two Python 3.11 environments. It lives in /opt/conda and is never put on PATH: ROS and
# catkin need the system Python, and vistream.sh calls each interpreter by its full path.

ARG MINIFORGE_VERSION=24.11.3-0
ENV CONDA_DIR=/opt/conda
RUN curl -fsSL -o /tmp/miniforge.sh \
        "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" \
 && bash /tmp/miniforge.sh -b -p "${CONDA_DIR}" \
 && rm /tmp/miniforge.sh \
 && "${CONDA_DIR}/bin/conda" clean -afy

ARG TORCH_VERSION=2.8.0
ARG TORCHVISION_VERSION=0.23.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128

# Python 2: MODEL_PYTHON, the HorizonStream environment. Its ROS node runs here, so it also gets rospkg and catkin_pkg.
# HorizonStream's own extra requirements come from the mounted source tree (docker/README.md, "HorizonStream").
RUN "${CONDA_DIR}/bin/conda" create -y -n horizonstream python=3.11 \
 && "${CONDA_DIR}/envs/horizonstream/bin/pip" install --no-cache-dir \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" --index-url "${TORCH_INDEX_URL}" \
 && "${CONDA_DIR}/envs/horizonstream/bin/pip" install --no-cache-dir \
        "numpy==1.26.4" \
        "scipy==1.13.1" \
        "PyYAML==6.0.2" \
        "opencv-python-headless==4.10.0.84" \
        "Pillow==10.4.0" \
        "einops==0.8.0" \
        "omegaconf==2.3.0" \
        "huggingface_hub==0.26.5" \
        "safetensors==0.4.5" \
        "tqdm" \
        "rospkg==1.5.1" \
        "catkin_pkg==1.0.0" \
 && "${CONDA_DIR}/bin/conda" clean -afy

# Python 3: OFFLINE_PYTHON, the offline refinement of the map (GTSAM 4.3, PyTorch, OpenCV with SIFT); it also has
# what the renders need, so it can serve as RENDER_PYTHON.
RUN "${CONDA_DIR}/bin/conda" create -y -n vistream-offline python=3.11 \
 && "${CONDA_DIR}/envs/vistream-offline/bin/pip" install --no-cache-dir \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" --index-url "${TORCH_INDEX_URL}" \
 && "${CONDA_DIR}/envs/vistream-offline/bin/pip" install --no-cache-dir \
        "numpy==1.26.4" \
        "scipy==1.13.1" \
        "gtsam==4.3.0" \
        "opencv-python-headless==4.10.0.84" \
        "numba==0.60.0" \
        "matplotlib==3.9.2" \
        "h5py==3.12.1" \
        "PyYAML==6.0.2" \
        "Pillow==10.4.0" \
 && "${CONDA_DIR}/envs/vistream-offline/bin/python" -c \
        "import numpy, scipy, gtsam, torch, cv2; cv2.SIFT_create(); gtsam.AttitudeFactorPose3" \
 && "${CONDA_DIR}/bin/conda" clean -afy

# ---------------------------------------------------------------------------------------------------------------
# The repository and its catkin workspace, configured exactly as vistream.sh's build stage would configure it, so
# that stage is an incremental no-op at run time.

ENV VISTREAM_ROOT=/opt/vistream/VIStream \
    VISTREAM_WS=/opt/vistream/ws
COPY . ${VISTREAM_ROOT}
RUN source /opt/ros/noetic/setup.bash \
 && mkdir -p "${VISTREAM_WS}" \
 && catkin config --workspace "${VISTREAM_WS}" --init --source-space "${VISTREAM_ROOT}" \
        --extend /opt/ros/noetic --cmake-args -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3 \
 && catkin build --workspace "${VISTREAM_WS}" -j "$(( $(nproc) > 1 ? $(nproc) / 2 : 1 ))" --no-status --summarize \
 && test -x "${VISTREAM_WS}/devel/lib/ov_msckf/vistream_estimator" \
 && rm -rf "${VISTREAM_WS}/logs" \
 && chmod -R a+rwX /opt/vistream

# ---------------------------------------------------------------------------------------------------------------
# Runtime: vistream.sh reads docker/vistream.docker.env; anything passed with `docker run -e` overrides it.

ENV VISTREAM_ENV=${VISTREAM_ROOT}/docker/vistream.docker.env \
    ROS_HOME=/tmp/ros \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN install -m 0755 "${VISTREAM_ROOT}/docker/entrypoint.sh" /usr/local/bin/vistream-entrypoint \
 && mkdir -p /data /outputs /checkpoints /opt/HorizonStream \
 && chmod a+rwx /outputs

WORKDIR ${VISTREAM_ROOT}
ENTRYPOINT ["/usr/local/bin/vistream-entrypoint"]
CMD ["bash"]

LABEL org.opencontainers.image.title="VIStream" \
      org.opencontainers.image.description="VIStream visual-inertial estimator with HorizonStream streaming (ROS Noetic, CUDA)"

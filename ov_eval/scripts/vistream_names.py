#!/usr/bin/env python3
"""Public names of a VIStream run, and the pre-rename names that offline readers and launchers still accept.

Runs recorded before the rename hold ``model_cloud.bag`` / ``ov_estimate.txt`` and the topics of the old node
namespaces; older ``vistream.env`` files set the old environment variable names. Every such legacy name lives in
the tables below and nowhere else.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Mapping, Optional, Tuple

# ROS namespaces of the 3D model node and of the estimator.
FF3D_NAMESPACE = "/ff3d"
ESTIMATOR_NAMESPACE = "/vistream_estimator"

FF3D_POSES_TOPIC = FF3D_NAMESPACE + "/poses"
FF3D_DEPTH_TOPIC = FF3D_NAMESPACE + "/depth"
ESTIMATOR_OUTPUT_STATE_TOPIC = ESTIMATOR_NAMESPACE + "/vistream_output_state"
ESTIMATOR_POSE_DEPTH_SCALE_TOPIC = ESTIMATOR_NAMESPACE + "/vistream_pose_depth_scale"
ESTIMATOR_DEPTH_SCALE_TOPIC = ESTIMATOR_NAMESPACE + "/vistream_depth_scale"
ESTIMATOR_POSE_IMU_TOPIC = ESTIMATOR_NAMESPACE + "/pose_imu"

# Files a runner writes into its run directory.
CAPTURE_BAG = "capture.bag"
CAPTURE_INFO = "capture.info.txt"
ESTIMATE = "estimate.txt"

# --- Legacy names (pre-rename run directories, bags and environments) ---------------------------------------------
LEGACY_NAMESPACES: Mapping[str, str] = {
    FF3D_NAMESPACE: "/vggtinitializer",
    ESTIMATOR_NAMESPACE: "/ros1_serial_msckf",
}
# Topics whose leaf name also changed; the others keep their leaf under the legacy namespace.
LEGACY_TOPICS: Mapping[str, str] = {
    FF3D_POSES_TOPIC: "/vggtinitializer/vggt_poses",
    ESTIMATOR_POSE_IMU_TOPIC: "/ros1_serial_msckf/poseimu_mean",
}
LEGACY_FILES: Mapping[str, str] = {
    CAPTURE_BAG: "model_cloud.bag",
    CAPTURE_INFO: "model_cloud.info.txt",
    ESTIMATE: "ov_estimate.txt",
}
LEGACY_ENVIRONMENT: Mapping[str, str] = {
    "MODEL_PYTHON": "HS_PYTHON",
    "LD_PRELOAD_MODEL": "LD_PRELOAD_HS",
    "MODEL_PIP_INSTALL": "HS_PIP_INSTALL",
    "VISTREAM_LAPACK_LIBRARY": "OV_MARGIN_LAPACK_LIBRARY",
    "VISTREAM_LAPACK_BACKEND": "OV_MARGIN_LAPACK_BACKEND",
}


def legacy_topic(topic: str) -> Optional[str]:
    """The pre-rename name of a current topic, or None."""
    if topic in LEGACY_TOPICS:
        return LEGACY_TOPICS[topic]
    for namespace, legacy in LEGACY_NAMESPACES.items():
        if topic.startswith(namespace + "/"):
            return legacy + topic[len(namespace):]
    return None


def current_topic(topic: str) -> str:
    """The current name of a topic given by its current or pre-rename name."""
    for current, legacy in LEGACY_TOPICS.items():
        if topic == legacy:
            return current
    for namespace, legacy in LEGACY_NAMESPACES.items():
        if topic.startswith(legacy + "/"):
            return namespace + topic[len(legacy):]
    return topic


def topic_aliases(topic: str) -> List[str]:
    """The current name of a topic followed by its pre-rename name, to read captures of either age."""
    current = current_topic(topic)
    legacy = legacy_topic(current)
    return [current] if legacy is None else [current, legacy]


def run_file(run_dir: Path, name: str) -> Path:
    """RUN_DIR/name, or its pre-rename file when only that one exists (runs recorded before the rename)."""
    path = Path(run_dir) / name
    legacy = LEGACY_FILES.get(name)
    if not path.exists() and legacy is not None and (Path(run_dir) / legacy).exists():
        return Path(run_dir) / legacy
    return path


def environment_value(name: str, environment: Optional[Mapping[str, str]] = None) -> Tuple[str, str]:
    """(value, variable that supplied it): NAME, else its pre-rename variable; ("", NAME) when neither is set."""
    environment = os.environ if environment is None else environment
    value = environment.get(name, "").strip()
    if value:
        return value, name
    legacy = LEGACY_ENVIRONMENT.get(name)
    if legacy is not None:
        value = environment.get(legacy, "").strip()
        if value:
            return value, legacy
    return "", name

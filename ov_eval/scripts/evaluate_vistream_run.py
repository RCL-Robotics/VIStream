#!/usr/bin/env python3
"""Evaluate a VIStream run against trajectory ground truth, and against a reference surface when one is given.

Tracking reports what the paper reports: the full-trajectory ATE RMSE under SE(3) alignment (Oxford Spires, TUM-VI,
KITTI-360) or the endpoint drift (UMA-VI), and the share of the ground-truth span the estimate covers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
NUMBER_PATTERN = r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"
SCHEMA_NAME = "vistream.evaluation"
SCHEMA_VERSION = 2

PROFILE_TRACKING_PROTOCOLS = {
    "oxford": "full-trajectory-ate",
    "tumvi": "full-trajectory-ate",
    "uma-vi": "uma-vi-endpoint",
    # Ground truth from scripts/kitti360/kitti360_gt_to_tum.py, in the IMU frame of the KITTI-360 bags.
    "kitti360": "full-trajectory-ate",
    # Indoor reconstruction profile; tracking is evaluated only against a ground truth given with --ground-truth.
    "scarf": "full-trajectory-ate",
}

DEFAULT_TRAJECTORY_GT = {
    "tumvi": REPO_ROOT / "ov_data/tum_vi/dataset-room1_512_16.txt",
}


def _run_command(
    command: Sequence[str], *, environment: Optional[Mapping[str, str]] = None
) -> subprocess.CompletedProcess:
    configured_environment = os.environ.copy()
    if environment is not None:
        configured_environment.update(
            {key: str(value) for key, value in environment.items()}
        )
    return subprocess.run(
        list(command),
        env=configured_environment,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def write_text_atomic(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, str(path))
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    write_text_atomic(
        path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


# Ground truth stamped on the camera clock: the estimate is compared at its camera times, not at camera time plus
# the camera-IMU time offset (KITTI-360: +0.035 s, more than the 0.02 s association window).
CAMERA_CLOCK_PROFILES = ("kitti360",)


def read_tracking_trajectory(artifact_path: Path, clock: str = "imu") -> np.ndarray:
    """Read the tracking trajectory as TUM rows, stamped on the IMU clock (canonical) or the camera clock."""
    if clock not in ("imu", "camera"):
        raise ValueError("clock must be imu or camera")

    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("unified evaluation requires h5py") from exc
    with h5py.File(str(artifact_path), "r") as handle:
        schema_name = handle.attrs.get("schema_name")
        if isinstance(schema_name, bytes):
            schema_name = schema_name.decode("utf-8")
        if (
            schema_name != "vistream.run"
            or int(handle.attrs.get("schema_version", -1)) != 1
        ):
            raise ValueError("unsupported VIStream run artifact schema")
        if "tracking" not in handle:
            raise ValueError("artifact does not contain tracking")
        tracking = handle["tracking"]
        required = (
            "timestamp_" + clock,
            "p_IinG_m",
            "q_GtoI_xyzw",
            "evaluation_eligible",
        )
        missing = [name for name in required if name not in tracking]
        if missing:
            raise ValueError(
                "artifact tracking is missing {}".format(", ".join(missing))
            )
        timestamps = np.asarray(tracking["timestamp_" + clock], dtype=np.float64).reshape(-1)
        positions = np.asarray(tracking["p_IinG_m"], dtype=np.float64)
        quaternions = np.asarray(tracking["q_GtoI_xyzw"], dtype=np.float64)
        evaluation_eligible = np.asarray(tracking["evaluation_eligible"])
    count = len(timestamps)
    if (
        positions.shape != (count, 3)
        or quaternions.shape != (count, 4)
        or evaluation_eligible.shape != (count,)
    ):
        raise ValueError("artifact tracking datasets must have matching record counts")
    if not np.all(np.isin(evaluation_eligible, (0, 1))):
        raise ValueError(
            "artifact tracking evaluation_eligible must contain only 0 or 1"
        )
    evaluation_eligible = evaluation_eligible.astype(bool)
    timestamps = timestamps[evaluation_eligible]
    positions = positions[evaluation_eligible]
    quaternions = quaternions[evaluation_eligible]
    count = len(timestamps)
    if count < 2:
        raise ValueError(
            "artifact tracking must contain at least two evaluation-eligible poses"
        )
    if (
        not np.isfinite(timestamps).all()
        or not np.isfinite(positions).all()
        or not np.isfinite(quaternions).all()
    ):
        raise ValueError("artifact tracking trajectory contains non-finite values")
    if not np.all(np.diff(timestamps) > 0.0):
        raise ValueError("artifact tracking timestamp_imu must be strictly increasing")
    quaternion_norms = np.linalg.norm(quaternions, axis=1)
    if not np.allclose(quaternion_norms, 1.0, atol=1.0e-5):
        raise ValueError("artifact tracking contains non-unit q_GtoI quaternions")
    return np.column_stack((timestamps, positions, quaternions))


def write_tracking_trajectory(artifact_path: Path, destination: Path, clock: str = "imu") -> int:
    rows = read_tracking_trajectory(artifact_path, clock)
    lines = ["# timestamp(s) tx ty tz qx qy qz qw", "# Est Traj"]
    lines.extend(" ".join("{:.17g}".format(value) for value in row) for row in rows)
    write_text_atomic(destination, "\n".join(lines) + "\n")
    return int(len(rows))


def parse_tracking_summary(output: str) -> Mapping[str, object]:
    """ATE RMSE and coverage from the eval_odom.sh summary."""
    text = ANSI_ESCAPE.sub("", output)
    metrics: Dict[str, object] = {}
    rmse = re.search(
        rf"ATE\s+:\s*rmse_ori\s*=\s*({NUMBER_PATTERN})\s*\|\s*rmse_pos\s*=\s*({NUMBER_PATTERN})", text
    )
    if rmse is not None:
        metrics["ate_rmse_m"] = float(rmse.group(2))
        metrics["ate_rmse_deg"] = float(rmse.group(1))
    coverage = re.search(rf"odom_n=([0-9]+).*?bag_covered=({NUMBER_PATTERN})%", text)
    if coverage is not None:
        metrics["pose_count"] = int(coverage.group(1))
        metrics["covered_percent"] = float(coverage.group(2))
    return metrics


def find_error_singlerun(catkin_ws: Path) -> Path:
    candidate = catkin_ws / "devel/lib/ov_eval/error_singlerun"
    if candidate.is_file() and os.access(str(candidate), os.X_OK):
        return candidate
    raise FileNotFoundError("error_singlerun was not found; build ov_eval")


def evaluate_tracking(
    profile: str,
    artifact_path: Path,
    ground_truth: Path,
    alignments: Sequence[str],
    evaluation_dir: Path,
    python: str,
    error_singlerun: Optional[Path],
) -> Mapping[str, object]:
    """Run the dataset protocol on the HDF5 tracking group; keeps the evaluated trajectory and one log."""

    clock = "camera" if profile in CAMERA_CLOCK_PROFILES else "imu"
    trajectory = evaluation_dir / "tracking.tum"
    logs: List[str] = []
    metrics: Dict[str, object] = {}
    failed = False
    with tempfile.TemporaryDirectory(prefix="vistream-eval-") as directory:
        temporary = Path(directory)
        if profile == "oxford":   # Oxford ground truth is in the base frame
            imu_trajectory = temporary / "tracking_imu.tum"
            write_tracking_trajectory(artifact_path, imu_trajectory, clock)
            conversion = _run_command(
                [python, str(SCRIPT_DIR / "convert_oxford_imu_to_base.py"), str(imu_trajectory), str(trajectory)]
            )
            logs.append(conversion.stdout)
            if conversion.returncode != 0:
                write_text_atomic(evaluation_dir / "tracking.log", "\n".join(logs))
                return {"status": "failed", "reason": "Oxford frame conversion failed",
                        "log": str(evaluation_dir / "tracking.log")}
        else:
            write_tracking_trajectory(artifact_path, trajectory, clock)

        for alignment in alignments:
            if profile.startswith("uma-vi"):
                result_path = temporary / "uma_{}.json".format(alignment)
                completed = _run_command(
                    [python, str(SCRIPT_DIR / "evaluate_uma_vi.py"), str(ground_truth), str(trajectory),
                     "--alignment", alignment, "--output-json", str(result_path)]
                )
                if completed.returncode == 0 and result_path.is_file():
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                    metrics[alignment] = {
                        "translational_drift_m": result["translational_drift_m"],
                        "rotational_drift_deg": result["rotational_drift_deg"],
                        "pose_count": result["estimate_pose_count"],
                    }
            else:
                if error_singlerun is None:
                    raise RuntimeError("full-trajectory evaluation requires error_singlerun")
                completed = _run_command(
                    [str(SCRIPT_DIR / "eval_odom.sh"), str(trajectory), str(ground_truth), alignment],
                    environment={"EVAL_BIN": str(error_singlerun)},
                )
                if completed.returncode == 0:
                    metrics[alignment] = parse_tracking_summary(completed.stdout)
            failed = failed or completed.returncode != 0
            logs.append("===== {} =====\n{}".format(alignment, completed.stdout))

    write_text_atomic(evaluation_dir / "tracking.log", "\n".join(logs))
    return {
        "status": "failed" if failed else "complete",
        "protocol": PROFILE_TRACKING_PROTOCOLS[profile],
        "metrics": metrics,
        "trajectory": str(trajectory),
        "log": str(evaluation_dir / "tracking.log"),
    }


def evaluate_reconstruction(
    arguments: argparse.Namespace, artifact_path: Path, evaluation_dir: Path
) -> Mapping[str, object]:
    if not arguments.reconstruction_thresholds:
        return {
            "status": "failed",
            "reason": "surface evaluation requires at least one explicit threshold",
        }
    output_path = evaluation_dir / "reconstruction.json"
    command: List[str] = [
        arguments.python,
        str(SCRIPT_DIR / "evaluate_vistream_reconstruction.py"),
        "--run",
        str(artifact_path),
        "--ground-truth",
        str(arguments.reconstruction_ground_truth.expanduser().resolve()),
        "--output",
        str(output_path),
        "--dataset-profile",
        arguments.profile,
        "--scale-mode",
        arguments.reconstruction_scale_mode,
        "--pixel-stride",
        str(arguments.reconstruction_pixel_stride),
        "--depth-min-model",
        str(arguments.reconstruction_depth_min_model),
        "--seed",
        str(arguments.reconstruction_seed),
    ]
    for threshold in arguments.reconstruction_thresholds:
        command.extend(("--threshold", str(threshold)))
    for option, value in (
        ("--primary-threshold", arguments.reconstruction_primary_threshold),
        ("--confidence-min", arguments.reconstruction_confidence_min),
        ("--depth-max-m", arguments.reconstruction_depth_max_m),
        ("--voxel-size", arguments.reconstruction_voxel_size),
        ("--max-points", arguments.reconstruction_max_points),
    ):
        if value is not None:
            command.extend((option, str(value)))
    if arguments.reconstruction_crop_min is not None:
        command.extend(
            ("--crop-min", *(str(value) for value in arguments.reconstruction_crop_min))
        )
    if arguments.reconstruction_crop_max is not None:
        command.extend(
            ("--crop-max", *(str(value) for value in arguments.reconstruction_crop_max))
        )
    if arguments.reconstruction_prediction_to_reference is not None:
        command.extend(
            (
                "--prediction-to-reference",
                str(
                    arguments.reconstruction_prediction_to_reference.expanduser().resolve()
                ),
            )
        )
    completed = _run_command(command)
    log_path = evaluation_dir / "reconstruction.log"
    write_text_atomic(log_path, completed.stdout)
    payload = (
        json.loads(output_path.read_text(encoding="utf-8"))
        if completed.returncode == 0 and output_path.is_file()
        else None
    )
    return {
        "status": "complete" if completed.returncode == 0 else "failed",
        "returncode": int(completed.returncode),
        "report": str(output_path) if payload is not None else None,
        "metrics": payload.get("metrics") if payload is not None else None,
        "log": str(log_path),
    }


def resolve_ground_truth(profile: str, configured: Optional[Path]) -> Path:
    if configured is not None:
        result = configured.expanduser().resolve()
    elif profile in DEFAULT_TRAJECTORY_GT:
        result = DEFAULT_TRAJECTORY_GT[profile].expanduser().resolve()
    else:
        raise ValueError("{} requires an explicit --ground-truth".format(profile))
    if not result.is_file():
        raise FileNotFoundError("trajectory ground truth not found: {}".format(result))
    return result


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profile", choices=tuple(PROFILE_TRACKING_PROTOCOLS))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--ground-truth",
        type=Path,
        help="trajectory ground truth; profile default when available",
    )
    parser.add_argument(
        "--alignments", nargs="+", default=["se3"], choices=("se3", "sim3", "posyaw"),
        help="trajectory alignments (default: se3, the paper's; UMA-VI takes se3 or sim3)",
    )
    parser.add_argument("--catkin-ws", type=Path, default=REPO_ROOT.parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument("--reconstruction-ground-truth", type=Path)
    parser.add_argument(
        "--reconstruction-threshold",
        dest="reconstruction_thresholds",
        action="append",
        type=float,
    )
    parser.add_argument("--reconstruction-primary-threshold", type=float)
    parser.add_argument(
        "--reconstruction-scale-mode", choices=("final", "per-frame"), default="final"
    )
    parser.add_argument("--reconstruction-pixel-stride", type=int, default=1)
    parser.add_argument("--reconstruction-confidence-min", type=float)
    parser.add_argument("--reconstruction-depth-min-model", type=float, default=1.0e-8)
    parser.add_argument("--reconstruction-depth-max-m", type=float)
    parser.add_argument("--reconstruction-voxel-size", type=float)
    parser.add_argument("--reconstruction-max-points", type=int)
    parser.add_argument("--reconstruction-seed", type=int, default=0)
    parser.add_argument(
        "--reconstruction-crop-min", nargs=3, type=float, metavar=("X", "Y", "Z")
    )
    parser.add_argument(
        "--reconstruction-crop-max", nargs=3, type=float, metavar=("X", "Y", "Z")
    )
    parser.add_argument("--reconstruction-prediction-to-reference", type=Path)
    return parser


def run(arguments: argparse.Namespace) -> Mapping[str, object]:
    run_dir = arguments.run_dir.expanduser().resolve()
    artifact_path = run_dir / "run.vistream.h5"
    ground_truth = resolve_ground_truth(arguments.profile, arguments.ground_truth)
    uma = arguments.profile.startswith("uma-vi")
    tracking_binary = None if uma else find_error_singlerun(arguments.catkin_ws.expanduser().resolve())
    alignments = list(arguments.alignments)
    if uma and set(alignments) - {"se3", "sim3"}:
        raise ValueError("UMA-VI tracking evaluation supports only se3 and sim3")
    for option, path in (
        ("reconstruction ground truth", arguments.reconstruction_ground_truth),
        ("reconstruction rigid transform", arguments.reconstruction_prediction_to_reference),
    ):
        if path is not None and not path.expanduser().is_file():
            raise FileNotFoundError("{} not found: {}".format(option, path))
    if arguments.dry_run:
        return {
            "status": "preflight",
            "profile": arguments.profile,
            "run": str(artifact_path),
            "ground_truth": str(ground_truth),
            "alignments": alignments,
        }
    if not (run_dir / "completed.marker").is_file():
        raise FileNotFoundError("run is not marked complete: {}".format(run_dir))
    if not artifact_path.is_file():
        raise FileNotFoundError("canonical VIStream output not found: {}".format(artifact_path))

    evaluation_dir = run_dir / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "profile": arguments.profile,
        "run": str(artifact_path),
        "ground_truth": str(ground_truth),
        "tracking": evaluate_tracking(
            arguments.profile, artifact_path, ground_truth, alignments, evaluation_dir,
            arguments.python, tracking_binary,
        ),
    }
    if arguments.reconstruction_ground_truth is not None:
        payload["reconstruction"] = evaluate_reconstruction(arguments, artifact_path, evaluation_dir)
    failed = any(payload[part]["status"] == "failed" for part in ("tracking", "reconstruction") if part in payload)
    payload["status"] = "failed" if failed else "complete"
    return payload


def summary_lines(payload: Mapping[str, object]) -> List[str]:
    tracking = payload["tracking"]
    lines = []
    for alignment, metrics in tracking["metrics"].items():
        if "translational_drift_m" in metrics:
            lines.append("{} endpoint drift ({}): {:.3f} m, {:.2f} deg".format(
                payload["profile"], alignment, metrics["translational_drift_m"], metrics["rotational_drift_deg"]))
        elif "ate_rmse_m" in metrics:
            lines.append("{} ATE RMSE ({}): {:.3f} m, {:.2f} deg; {} poses cover {:.1f}% of the ground truth".format(
                payload["profile"], alignment, metrics["ate_rmse_m"], metrics["ate_rmse_deg"],
                metrics.get("pose_count"), metrics.get("covered_percent", float("nan"))))
    if tracking["status"] == "failed":
        lines.append("tracking evaluation failed; see {}".format(tracking["log"]))
    reconstruction = payload.get("reconstruction")
    if reconstruction is not None:
        lines.append("reconstruction: {} ({})".format(
            reconstruction["status"], reconstruction.get("report") or reconstruction.get("log") or reconstruction.get("reason")))
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = make_parser().parse_args(argv)
    try:
        payload = run(arguments)
        if arguments.dry_run:
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        output = (
            arguments.output.expanduser().resolve()
            if arguments.output is not None
            else arguments.run_dir.expanduser().resolve() / "evaluation.json"
        )
        write_json_atomic(output, payload)
        for line in summary_lines(payload):
            print(line)
        print("written: {}".format(output))
        return 1 if payload["status"] == "failed" else 0
    except (OSError, RuntimeError, ValueError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

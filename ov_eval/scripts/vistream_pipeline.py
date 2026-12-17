#!/usr/bin/env python3
"""The VIStream stages one at a time: run, evaluate, package, export and display.

vistream.sh runs them all in order for one sequence; this tool runs one stage with the same dataset profiles
(oxford, uma-vi and kitti360 are the paper benchmark profiles; tumvi and scarf are indoor reconstruction profiles),
for example to evaluate or display an existing run directory.

  vistream_pipeline.py profiles
  vistream_pipeline.py run kitti360 --bag BAG --output-root DIR
  vistream_pipeline.py evaluate kitti360 --run-dir RUN --ground-truth ov_data/kitti360/dataset-0003.txt
  vistream_pipeline.py display all RUN/display/sequence-offline.yaml
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
from vistream_oneclick import DATASETS as ONECLICK_DATASETS  # noqa: E402  (one source of the dataset settings)
from vistream_oneclick import BENCHMARK_DATASETS, RECONSTRUCTION_DATASETS  # noqa: E402

ENVIRONMENT_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    runner: str
    tracking_protocol: str
    run_environment: Mapping[str, str]


PROFILES: Dict[str, Profile] = {
    "oxford": Profile(
        name="oxford",
        description="Oxford Spires (outdoor, hand-held; paper benchmark)",
        runner="run_oxford_stream.sh",
        tracking_protocol="full-trajectory-ate",
        run_environment={
            "EXPERIMENT_PROFILE": "oxford",
            "CONFIG": str(
                REPO_ROOT
                / "config/oxford_spires/estimator_config.yaml"
            ),
        },
    ),
    "tumvi": Profile(
        name="tumvi",
        description="TUM-VI (indoor, hand-held; reconstruction profile)",
        runner="run_stream.sh",
        tracking_protocol="full-trajectory-ate",
        run_environment={"EXPERIMENT_PROFILE": "tumvi"},
    ),
    "uma-vi": Profile(
        name="uma-vi",
        description="UMA-VI (indoor and outdoor, hand-held; paper benchmark)",
        runner="run_uma_vi_stream.sh",
        tracking_protocol="uma-vi-endpoint",
        run_environment={
            "EXPERIMENT_PROFILE": "uma-vi",
            "CONFIG": str(
                REPO_ROOT / "config/uma_vi/estimator_config.yaml"
            ),
        },
    ),
    # KITTI-360 shares the TUM-VI runner; the model intrinsics and the start timeout come from vistream_oneclick.py.
    "kitti360": Profile(
        name="kitti360",
        description="KITTI-360 (outdoor, driving; paper benchmark)",
        runner=ONECLICK_DATASETS["kitti360"].runner,
        tracking_protocol="full-trajectory-ate",
        run_environment=dict(
            ONECLICK_DATASETS["kitti360"].run_environment,
            CONFIG=str(
                REPO_ROOT
                / "config"
                / ONECLICK_DATASETS["kitti360"].config_dir
                / "estimator_config.yaml"
            ),
        ),
    ),
    # ScaRF shares the TUM-VI runner; the model intrinsics come from vistream_oneclick.py.
    "scarf": Profile(
        name="scarf",
        description="ScaRF (indoor, hand-held; reconstruction profile)",
        runner=ONECLICK_DATASETS["scarf"].runner,
        tracking_protocol="full-trajectory-ate",
        run_environment=dict(
            ONECLICK_DATASETS["scarf"].run_environment,
            CONFIG=str(
                REPO_ROOT
                / "config"
                / ONECLICK_DATASETS["scarf"].config_dir
                / "estimator_config.yaml"
            ),
        ),
    ),
}


@dataclass(frozen=True)
class Invocation:
    command: Tuple[str, ...]
    environment: Mapping[str, str]


def profile_for(name: str) -> Profile:
    try:
        return PROFILES[name]
    except KeyError as exc:
        raise ValueError("unknown VIStream profile: {}".format(name)) from exc


def parse_environment(values: Sequence[str]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--set requires NAME=VALUE, got {!r}".format(value))
        name, configured = value.split("=", 1)
        if not ENVIRONMENT_NAME.fullmatch(name):
            raise ValueError("invalid environment variable name: {!r}".format(name))
        result[name] = configured
    return result


def set_if(environment: Dict[str, str], name: str, value: object) -> None:
    if value is not None:
        environment[name] = str(value)


def common_environment(arguments: argparse.Namespace) -> Dict[str, str]:
    environment = parse_environment(arguments.set_values)
    set_if(environment, "CATKIN_WS", arguments.catkin_ws)
    return environment


def build_run_invocation(arguments: argparse.Namespace) -> Invocation:
    profile = profile_for(arguments.profile)
    environment = dict(profile.run_environment)
    environment.update(common_environment(arguments))
    set_if(environment, "CONFIG", arguments.config)
    set_if(environment, "BAG", arguments.bag)
    set_if(environment, "OUTPUT_ROOT", arguments.output_root)
    set_if(environment, "RUN_DIR", arguments.run_dir)
    set_if(environment, "BAG_START", arguments.bag_start)
    set_if(environment, "BAG_DURATION", arguments.bag_duration)
    set_if(environment, "BAG_REALTIME_FACTOR", arguments.bag_rate)
    set_if(environment, "ROS_MASTER_PORT", arguments.ros_master_port)
    set_if(environment, "CUDA_DEVICE", arguments.cuda_device)
    if arguments.dry_run:
        environment["DRY_RUN"] = "1"
    return Invocation(
        command=(str(SCRIPT_DIR / profile.runner),), environment=environment
    )


def build_evaluate_invocation(arguments: argparse.Namespace) -> Invocation:
    profile = profile_for(arguments.profile)
    if profile.tracking_protocol == "uma-vi-endpoint" and arguments.alignments:
        unsupported = sorted(set(arguments.alignments) - {"se3", "sim3"})
        if unsupported:
            raise ValueError(
                "UMA-VI endpoint evaluation supports only se3 and sim3, got {}".format(
                    unsupported
                )
            )
    python = str(Path(arguments.python).expanduser())
    command: List[str] = [
        python,
        str(SCRIPT_DIR / "evaluate_vistream_run.py"),
        arguments.profile,
        "--run-dir",
        str(Path(arguments.run_dir).expanduser().resolve()),
        "--python",
        python,
    ]
    if arguments.ground_truth is not None:
        command.extend(
            ("--ground-truth", str(Path(arguments.ground_truth).expanduser().resolve()))
        )
    if arguments.alignments:
        command.append("--alignments")
        command.extend(arguments.alignments)
    if arguments.catkin_ws is not None:
        command.extend(
            ("--catkin-ws", str(Path(arguments.catkin_ws).expanduser().resolve()))
        )
    if arguments.output is not None:
        command.extend(("--output", str(Path(arguments.output).expanduser().resolve())))
    if arguments.reconstruction_ground_truth is not None:
        command.extend(
            (
                "--reconstruction-ground-truth",
                str(Path(arguments.reconstruction_ground_truth).expanduser().resolve()),
            )
        )
    for threshold in arguments.reconstruction_thresholds or ():
        command.extend(("--reconstruction-threshold", str(threshold)))
    for option, value in (
        (
            "--reconstruction-primary-threshold",
            arguments.reconstruction_primary_threshold,
        ),
        ("--reconstruction-confidence-min", arguments.reconstruction_confidence_min),
        ("--reconstruction-depth-max-m", arguments.reconstruction_depth_max_m),
        ("--reconstruction-voxel-size", arguments.reconstruction_voxel_size),
        ("--reconstruction-max-points", arguments.reconstruction_max_points),
    ):
        if value is not None:
            command.extend((option, str(value)))
    command.extend(("--reconstruction-scale-mode", arguments.reconstruction_scale_mode))
    command.extend(
        ("--reconstruction-pixel-stride", str(arguments.reconstruction_pixel_stride))
    )
    command.extend(
        (
            "--reconstruction-depth-min-model",
            str(arguments.reconstruction_depth_min_model),
        )
    )
    command.extend(("--reconstruction-seed", str(arguments.reconstruction_seed)))
    if arguments.reconstruction_crop_min is not None:
        command.extend(
            (
                "--reconstruction-crop-min",
                *(str(value) for value in arguments.reconstruction_crop_min),
            )
        )
    if arguments.reconstruction_crop_max is not None:
        command.extend(
            (
                "--reconstruction-crop-max",
                *(str(value) for value in arguments.reconstruction_crop_max),
            )
        )
    if arguments.reconstruction_prediction_to_reference is not None:
        command.extend(
            (
                "--reconstruction-prediction-to-reference",
                str(
                    Path(arguments.reconstruction_prediction_to_reference)
                    .expanduser()
                    .resolve()
                ),
            )
        )
    if arguments.dry_run:
        command.append("--dry-run")
    return Invocation(command=tuple(command), environment=common_environment(arguments))


def build_reconstruction_evaluate_invocation(
    arguments: argparse.Namespace,
) -> Invocation:
    profile_for(arguments.profile)
    run_file = Path(arguments.run_file).expanduser().resolve()
    ground_truth = Path(arguments.ground_truth).expanduser().resolve()
    output = (
        Path(arguments.output).expanduser().resolve()
        if arguments.output is not None
        else run_file.with_name("reconstruction_evaluation.json")
    )
    command: List[str] = [
        str(Path(arguments.python).expanduser()),
        str(SCRIPT_DIR / "evaluate_vistream_reconstruction.py"),
        "--run",
        str(run_file),
        "--ground-truth",
        str(ground_truth),
        "--output",
        str(output),
        "--dataset-profile",
        arguments.profile,
        "--scale-mode",
        arguments.scale_mode,
        "--pixel-stride",
        str(arguments.pixel_stride),
        "--depth-min-model",
        str(arguments.depth_min_model),
        "--seed",
        str(arguments.seed),
    ]
    for threshold in arguments.thresholds:
        command.extend(("--threshold", str(threshold)))
    if arguments.primary_threshold is not None:
        command.extend(("--primary-threshold", str(arguments.primary_threshold)))
    if arguments.confidence_min is not None:
        command.extend(("--confidence-min", str(arguments.confidence_min)))
    if arguments.depth_max_m is not None:
        command.extend(("--depth-max-m", str(arguments.depth_max_m)))
    if arguments.voxel_size is not None:
        command.extend(("--voxel-size", str(arguments.voxel_size)))
    if arguments.max_points is not None:
        command.extend(("--max-points", str(arguments.max_points)))
    if arguments.crop_min is not None:
        command.extend(("--crop-min", *(str(value) for value in arguments.crop_min)))
    if arguments.crop_max is not None:
        command.extend(("--crop-max", *(str(value) for value in arguments.crop_max)))
    if arguments.prediction_to_reference is not None:
        command.extend(
            (
                "--prediction-to-reference",
                str(Path(arguments.prediction_to_reference).expanduser().resolve()),
            )
        )
    return Invocation(command=tuple(command), environment=common_environment(arguments))


def build_package_invocation(arguments: argparse.Namespace) -> Invocation:
    run_dir = Path(arguments.run_dir).expanduser().resolve()
    command: List[str] = [
        str(Path(arguments.python).expanduser()),
        str(SCRIPT_DIR / "package_vistream_run.py"),
        "--run-dir",
        str(run_dir),
    ]
    for option, value in (
        ("--bag", arguments.bag),
        ("--initialization", arguments.initialization),
        ("--manifest", arguments.manifest),
        ("--output", arguments.output),
    ):
        if value is not None:
            command.extend((option, str(Path(value).expanduser().resolve())))
    command.extend(("--pose-tolerance", str(arguments.pose_tolerance)))
    if arguments.force:
        command.append("--force")
    return Invocation(command=tuple(command), environment=common_environment(arguments))


def build_reconstruction_export_invocation(arguments: argparse.Namespace) -> Invocation:
    run_file = Path(arguments.run_file).expanduser().resolve()
    output = Path(arguments.output).expanduser().resolve()
    command: List[str] = [
        str(Path(arguments.python).expanduser()),
        str(SCRIPT_DIR / "export_vistream_pointcloud.py"),
        "--run",
        str(run_file),
        "--output",
        str(output),
        "--scale-mode",
        arguments.scale_mode,
        "--pixel-stride",
        str(arguments.pixel_stride),
        "--depth-min-model",
        str(arguments.depth_min_model),
        "--seed",
        str(arguments.seed),
    ]
    for option, value in (
        ("--confidence-min", arguments.confidence_min),
        ("--depth-max-m", arguments.depth_max_m),
        ("--voxel-size", arguments.voxel_size),
        ("--max-points", arguments.max_points),
    ):
        if value is not None:
            command.extend((option, str(value)))
    if arguments.crop_min is not None:
        command.extend(("--crop-min", *(str(value) for value in arguments.crop_min)))
    if arguments.crop_max is not None:
        command.extend(("--crop-max", *(str(value) for value in arguments.crop_max)))
    return Invocation(command=tuple(command), environment=common_environment(arguments))


def build_visualize_invocation(arguments: argparse.Namespace) -> Invocation:
    """Export a completed run's Depth cloud from its canonical HDF5."""
    profile_for(arguments.profile)
    run_dir = Path(arguments.run_dir).expanduser().resolve()
    python = str(Path(arguments.python or sys.executable).expanduser())
    extra = list(arguments.visualizer_arguments)
    if extra and extra[0] == "--":
        extra = extra[1:]
    output_dir = (
        Path(arguments.output_dir).expanduser().resolve()
        if arguments.output_dir
        else run_dir / "analysis/vistream_reconstruction"
    )
    command = [
        python,
        str(SCRIPT_DIR / "export_vistream_pointcloud.py"),
        "--run",
        str(run_dir / "run.vistream.h5"),
        "--output",
        str(output_dir / "reconstruction.ply"),
        "--pixel-stride",
        "4",
        "--max-points",
        "1000000",
    ]
    command.extend(extra)
    return Invocation(command=tuple(command), environment=common_environment(arguments))


def build_figure_invocation(arguments: argparse.Namespace) -> Invocation:
    """Standalone figures share the dispatcher without a runtime profile."""
    script = {
        "plot-pointcloud": "visualize_vistream_pointcloud.py",
        "plot-trajectories": "visualize_vistream_trajectories.py",
    }[arguments.handler]
    command = [
        str(Path(arguments.python).expanduser()),
        str(SCRIPT_DIR / script),
        "--config",
        str(arguments.config.expanduser().resolve()),
        "--output-dir",
        str(arguments.output_dir.expanduser().resolve()),
    ]
    if arguments.base_dir is not None:
        command.extend(("--base-dir", str(arguments.base_dir.expanduser().resolve())))
    if getattr(arguments, "cache", None) is not None:
        command.extend(("--cache", str(arguments.cache.expanduser().resolve())))
    return Invocation(command=tuple(command), environment=common_environment(arguments))


def build_display_invocation(arguments: argparse.Namespace) -> Invocation:
    """The display flow (display cloud, view page, renders) is its own tool; this only dispatches to it."""
    return Invocation(
        command=(
            sys.executable,
            str(SCRIPT_DIR / "vistream_display.py"),
            *arguments.display_arguments,
        ),
        environment={},
    )


def format_invocation(invocation: Invocation) -> str:
    prefix = " ".join(
        "{}={}".format(name, shlex.quote(str(value)))
        for name, value in sorted(invocation.environment.items())
    )
    command = shlex.join(list(invocation.command))
    return "{} {}".format(prefix, command).strip()


def execute(invocation: Invocation, print_only: bool) -> int:
    print(format_invocation(invocation), flush=True)
    if print_only:
        return 0
    environment = os.environ.copy()
    environment.update(
        {name: str(value) for name, value in invocation.environment.items()}
    )
    completed = subprocess.run(list(invocation.command), env=environment, check=False)
    return int(completed.returncode)


def add_profile(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "profile", choices=tuple(PROFILES),
        help="dataset profile; paper benchmark: {}; indoor reconstruction: {}".format(
            ", ".join(BENCHMARK_DATASETS), ", ".join(RECONSTRUCTION_DATASETS)),
    )


def add_environment_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--catkin-ws", type=Path, help="catkin workspace root")
    parser.add_argument(
        "--set",
        dest="set_values",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="forward an advanced environment override; may be repeated",
    )
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="print the executable command without running it",
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="action", required=True)

    profiles = subparsers.add_parser(
        "profiles", help="list supported experiment profiles"
    )
    profiles.set_defaults(handler="profiles")

    run = subparsers.add_parser("run", help="run the estimator on one bag")
    add_profile(run)
    add_environment_options(run)
    run.add_argument("--config", type=Path)
    run.add_argument("--bag", type=Path)
    run.add_argument("--output-root", type=Path)
    run.add_argument("--run-dir", type=Path)
    run.add_argument("--bag-start", type=float)
    run.add_argument("--bag-duration", type=float)
    run.add_argument("--bag-rate", type=float)
    run.add_argument("--ros-master-port", type=int)
    run.add_argument("--cuda-device", type=int)
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="execute only the underlying dependency/data preflight",
    )
    run.set_defaults(handler="run")

    evaluate = subparsers.add_parser(
        "evaluate",
        help="evaluate tracking, and reconstruction against a reference surface, from one canonical run",
    )
    add_profile(evaluate)
    add_environment_options(evaluate)
    evaluate.add_argument("--run-dir", type=Path, required=True)
    evaluate.add_argument("--ground-truth", type=Path)
    evaluate.add_argument(
        "--alignments",
        nargs="+",
        choices=("se3", "sim3", "posyaw"),
        help="trajectory alignments (default: se3, the paper's)",
    )
    evaluate.add_argument(
        "--output", type=Path, help="unified JSON; defaults to RUN_DIR/evaluation.json"
    )
    evaluate.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter with numpy, scipy, and h5py",
    )
    evaluate.add_argument(
        "--reconstruction-ground-truth", type=Path, help="reference surface point cloud"
    )
    evaluate.add_argument(
        "--reconstruction-threshold",
        dest="reconstruction_thresholds",
        action="append",
        type=float,
        help="F1 threshold in meters; repeat for multiple thresholds",
    )
    evaluate.add_argument("--reconstruction-primary-threshold", type=float)
    evaluate.add_argument(
        "--reconstruction-scale-mode", choices=("final", "per-frame", "depth"), default="final"
    )
    evaluate.add_argument("--reconstruction-pixel-stride", type=int, default=1)
    evaluate.add_argument("--reconstruction-confidence-min", type=float)
    evaluate.add_argument(
        "--reconstruction-depth-min-model", type=float, default=1.0e-8
    )
    evaluate.add_argument("--reconstruction-depth-max-m", type=float)
    evaluate.add_argument("--reconstruction-voxel-size", type=float)
    evaluate.add_argument("--reconstruction-max-points", type=int)
    evaluate.add_argument("--reconstruction-seed", type=int, default=0)
    evaluate.add_argument(
        "--reconstruction-crop-min", nargs=3, type=float, metavar=("X", "Y", "Z")
    )
    evaluate.add_argument(
        "--reconstruction-crop-max", nargs=3, type=float, metavar=("X", "Y", "Z")
    )
    evaluate.add_argument("--reconstruction-prediction-to-reference", type=Path)
    evaluate.add_argument(
        "--dry-run", action="store_true", help="execute only the evaluator preflight"
    )
    evaluate.set_defaults(handler="evaluate")

    reconstruction = subparsers.add_parser(
        "evaluate-reconstruction",
        help="materialize depth from one canonical run and evaluate its reference surface",
    )
    add_profile(reconstruction)
    add_environment_options(reconstruction)
    reconstruction.add_argument(
        "--run-file", type=Path, required=True, help="canonical *.vistream.h5 output"
    )
    reconstruction.add_argument(
        "--ground-truth", type=Path, required=True, help="reference surface point cloud"
    )
    reconstruction.add_argument("--output", type=Path)
    reconstruction.add_argument(
        "--threshold", dest="thresholds", action="append", type=float, required=True
    )
    reconstruction.add_argument("--primary-threshold", type=float)
    reconstruction.add_argument(
        "--scale-mode", choices=("final", "per-frame", "depth"), default="final"
    )
    reconstruction.add_argument("--pixel-stride", type=int, default=1)
    reconstruction.add_argument("--confidence-min", type=float)
    reconstruction.add_argument("--depth-min-model", type=float, default=1.0e-8)
    reconstruction.add_argument("--depth-max-m", type=float)
    reconstruction.add_argument("--voxel-size", type=float)
    reconstruction.add_argument("--max-points", type=int)
    reconstruction.add_argument("--seed", type=int, default=0)
    reconstruction.add_argument(
        "--crop-min", nargs=3, type=float, metavar=("X", "Y", "Z")
    )
    reconstruction.add_argument(
        "--crop-max", nargs=3, type=float, metavar=("X", "Y", "Z")
    )
    reconstruction.add_argument("--prediction-to-reference", type=Path)
    reconstruction.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter with numpy, scipy, and h5py",
    )
    reconstruction.set_defaults(handler="evaluate-reconstruction")

    package = subparsers.add_parser(
        "package", help="create one canonical *.vistream.h5 algorithm output"
    )
    add_environment_options(package)
    package.add_argument("--run-dir", type=Path, required=True)
    package.add_argument("--bag", type=Path)
    package.add_argument("--initialization", type=Path)
    package.add_argument("--manifest", type=Path)
    package.add_argument("--output", type=Path)
    package.add_argument("--pose-tolerance", type=float, default=1.0e-6)
    package.add_argument("--force", action="store_true")
    package.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter with ROS, numpy, and h5py",
    )
    package.set_defaults(handler="package")

    export = subparsers.add_parser(
        "export-reconstruction",
        help="materialize an explicit point cloud only when requested",
    )
    add_environment_options(export)
    export.add_argument("--run-file", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--scale-mode", choices=("final", "per-frame", "depth"), default="final")
    export.add_argument("--pixel-stride", type=int, default=1)
    export.add_argument("--confidence-min", type=float)
    export.add_argument("--depth-min-model", type=float, default=1.0e-8)
    export.add_argument("--depth-max-m", type=float)
    export.add_argument("--voxel-size", type=float)
    export.add_argument("--max-points", type=int)
    export.add_argument("--seed", type=int, default=0)
    export.add_argument("--crop-min", nargs=3, type=float, metavar=("X", "Y", "Z"))
    export.add_argument("--crop-max", nargs=3, type=float, metavar=("X", "Y", "Z"))
    export.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter with numpy and h5py",
    )
    export.set_defaults(handler="export-reconstruction")

    visualize = subparsers.add_parser(
        "visualize", help="export the Depth cloud of a completed run"
    )
    add_profile(visualize)
    add_environment_options(visualize)
    visualize.add_argument("--run-dir", type=Path, required=True)
    visualize.add_argument("--output-dir", type=Path)
    visualize.add_argument(
        "--python",
        help="Python interpreter with numpy and h5py; defaults to the current one",
    )
    visualize.set_defaults(handler="visualize", visualizer_arguments=())
    for action, description in (
        (
            "plot-pointcloud",
            "render one pose-scale Depth cloud with original RGB or time colors",
        ),
        ("plot-trajectories", "overlay any number of trajectories in one figure"),
    ):
        figure = subparsers.add_parser(action, help=description)
        add_environment_options(figure)
        figure.add_argument("--config", type=Path, required=True, help="figure YAML")
        figure.add_argument("--output-dir", type=Path, required=True)
        figure.add_argument(
            "--base-dir", type=Path, help="input path base; defaults to YAML directory"
        )
        figure.add_argument("--python", default=sys.executable)
        if action == "plot-pointcloud":
            figure.add_argument(
                "--cache", type=Path, help="rerender an existing cloud.npz"
            )
        figure.set_defaults(handler=action)
    display = subparsers.add_parser(
        "display",
        add_help=False,
        help="display cloud, view page and renders of a finished run (vistream_display.py)",
    )
    display.add_argument("display_arguments", nargs=argparse.REMAINDER)
    display.set_defaults(handler="display")
    return parser


def parse_cli(
    parser: argparse.ArgumentParser, argv: Optional[Sequence[str]]
) -> argparse.Namespace:
    values = list(sys.argv[1:] if argv is None else argv)
    forwarded: List[str] = []
    if "--" in values:
        separator = values.index("--")
        forwarded = values[separator + 1 :]
        values = values[:separator]
    arguments = parser.parse_args(values)
    if forwarded and arguments.handler != "visualize":
        parser.error("arguments after -- are supported only by the visualize action")
    arguments.visualizer_arguments = forwarded
    return arguments


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = make_parser()
    arguments = parse_cli(parser, argv)
    try:
        if arguments.handler == "profiles":
            for profile in PROFILES.values():
                print("{:<16} {}".format(profile.name, profile.description))
            return 0
        if arguments.handler == "run":
            invocation = build_run_invocation(arguments)
        elif arguments.handler == "evaluate":
            invocation = build_evaluate_invocation(arguments)
        elif arguments.handler == "evaluate-reconstruction":
            invocation = build_reconstruction_evaluate_invocation(arguments)
        elif arguments.handler == "package":
            invocation = build_package_invocation(arguments)
        elif arguments.handler == "export-reconstruction":
            invocation = build_reconstruction_export_invocation(arguments)
        elif arguments.handler in ("plot-pointcloud", "plot-trajectories"):
            invocation = build_figure_invocation(arguments)
        elif arguments.handler == "display":
            invocation = build_display_invocation(arguments)
        else:
            invocation = build_visualize_invocation(arguments)
        return execute(invocation, getattr(arguments, "print_only", False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())

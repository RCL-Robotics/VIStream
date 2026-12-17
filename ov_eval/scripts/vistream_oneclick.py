#!/usr/bin/env python3
"""One command for one sequence: build, run, evaluate and display (started by vistream.sh at the repository root).

  vistream.sh DATASET BAG [options]        DATASET: oxford, uma-vi or kitti360 (the paper benchmark profiles), or
                                           tumvi or scarf (indoor reconstruction profiles)
  vistream.sh --check [--no-offline | --offline-appearance]
                                           check the tools and vistream.env without running anything

Stages, in order; --skip leaves any of them out and --run-dir resumes an existing run:
  build     incremental catkin build of this checkout in VISTREAM_WS (refused if that workspace builds another source)
  run       the dataset's runner with its configuration profile, on the whole bag by default
  evaluate  the tracking evaluation (evaluate_vistream_run.py) when ground truth is given with --gt or found:
            Oxford Spires and UMA-VI beside the dataset, KITTI-360 drives 0003 and 0007 in ov_data/kitti360/
  display   images from the bag, the pose sidecar, a sequence file, then vistream_display.py: the display cloud
            with the offline refinement of the map (loop closure, per-frame scale, multi-view fusion), the view
            page and two renders (top-down and oblique)

Odometry and mapping (the default: every stage, the offline refinement included):
  vistream.sh kitti360 /data/KITTI-360/bags/2013_05_28_drive_0003_sync.bag
  vistream.sh oxford /data/OxfordSpires/<session>/raw/rosbag/<bag>.bag --name keble02
  vistream.sh uma-vi /data/UMA-VI/bags/<sequence>_cam2.bag --no-offline     the map as the run estimated it
  vistream.sh scarf /data/ScaRF/bags/<sequence>.bag                          an indoor reconstruction

Mapping only: refine the map of a finished run again, without building, running or evaluating:
  vistream.sh oxford BAG --run-dir RUN --skip build run evaluate
  vistream.sh kitti360 BAG --run-dir RUN --skip build run evaluate --offline-appearance
            --offline-appearance also finds revisits by place recognition (SALAD), for drives whose drift exceeds
            the pose gate of the loop search; it needs SALAD_BACKBONE and SALAD_WEIGHTS in vistream.env

Machine-specific paths come from vistream.env (copy vistream.env.example); the environment overrides it.
The runners refuse an existing run directory, so this tool's own logs and oneclick.json (the stages, their
outputs and the commit) go to <run directory>.oneclick/ beside it.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from vistream_names import LEGACY_ENVIRONMENT, environment_value

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
STAGES = ("build", "run", "evaluate", "display")


@dataclass(frozen=True)
class Dataset:
    name: str
    label: str
    runner: str
    config_dir: str
    rate: str                     # BAG_REALTIME_FACTOR of the protocol; 0 plays the bag unpaced
    evaluator_profile: str
    run_environment: Mapping[str, str] = field(default_factory=dict)


PROFILE_NAME = "estimator_config.yaml"
DATASETS: Dict[str, Dataset] = {
    "oxford": Dataset("oxford", "Oxford Spires", "run_oxford_stream.sh", "oxford_spires", "1.0", "oxford",
                      {"EXPERIMENT_PROFILE": "oxford"}),
    "tumvi": Dataset("tumvi", "TUM-VI", "run_stream.sh", "tum_vi", "1.0", "tumvi",
                     {"EXPERIMENT_PROFILE": "tumvi"}),
    "uma-vi": Dataset("uma-vi", "UMA-VI", "run_uma_vi_stream.sh", "uma_vi", "1.0", "uma-vi",
                      {"EXPERIMENT_PROFILE": "uma-vi"}),
    # Model input of the full-height crop (init_ff3d_pinhole_crop_aspect), as in the profile's header.
    "kitti360": Dataset("kitti360", "KITTI-360", "run_stream.sh", "kitti360", "1.0", "kitti360",
                        {"EXPERIMENT_PROFILE": "kitti360",
                         "MODEL_FX": "411.668622009", "MODEL_FY": "411.476577340", "MODEL_CX": "259.146218890",
                         "MODEL_CY": "177.807110957", "INITIALIZATION_SUCCESS_TIMEOUT": "900"}),
    # Indoor reconstruction profile without a default ground truth. Model input of the profile's fisheye
    # rectification (518x504, vistream_image_preprocess.make_image_preprocess_plan).
    "scarf": Dataset("scarf", "ScaRF", "run_stream.sh", "scarf", "1.0", "scarf",
                     {"EXPERIMENT_PROFILE": "scarf",
                      "MODEL_FX": "217.705105625", "MODEL_FY": "216.178798688", "MODEL_CX": "259.0", "MODEL_CY": "252.0"}),
}
# Profiles of the paper's benchmark; the others are indoor reconstruction profiles.
BENCHMARK_DATASETS = ("oxford", "uma-vi", "kitti360")
RECONSTRUCTION_DATASETS = ("tumvi", "scarf")

# Keys of vistream.env. Required ones must name an existing path.
ENV_REQUIRED = ("VISTREAM_WS", "MODEL_PYTHON", "HORIZONSTREAM_SOURCE_PATH")
ENV_OPTIONAL = ("VISTREAM_OUTPUT", "VISTREAM_PYTHON", "RENDER_PYTHON", "OFFLINE_PYTHON", "MODEL_CHECKPOINT",
                "CUDA_DEVICE", "ROS_MASTER_PORT", "VISTREAM_LAPACK_LIBRARY", "LD_PRELOAD_MODEL", "SKY_MODEL",
                "SKY_HELPER", "SALAD_BACKBONE", "SALAD_WEIGHTS", "BUILD_JOBS")
# Ground truth of the KITTI-360 drives shipped with the repository (scripts/kitti360/kitti360_gt_to_tum.py).
KITTI360_GROUND_TRUTH = REPO_ROOT / "ov_data/kitti360"
# Checkpoint that the HorizonStream configuration names, relative to its source tree.
DEFAULT_CHECKPOINT = "checkpoints/HorizonStream.pt"


def log(message: str) -> None:
    print("[vistream] " + message, flush=True)


class StageError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------------------
# Configuration


def setting(name: str, default: Optional[str] = None) -> Optional[str]:
    """NAME from the environment (or vistream.env), else its pre-rename variable (vistream_names.LEGACY_ENVIRONMENT)."""
    value, _ = environment_value(name)
    return value or default


def sequence_name(dataset: Dataset, bag: Path) -> str:
    """Short sequence name from the bag file name, used for the run name and titles."""
    stem = bag.stem
    if dataset.name == "tumvi":
        match = re.fullmatch(r"dataset-(.+?)_\d+_\d+", stem)
        return match.group(1) if match else stem
    if dataset.name == "uma-vi":
        return re.sub(r"_cam\d+$", "", stem)
    if dataset.name == "kitti360":
        match = re.search(r"drive_(\d{4})", stem)
        return match.group(1) if match else stem
    if dataset.name == "oxford":
        session = oxford_session(bag)
        return session.name if session else stem
    return stem


def oxford_session(bag: Path) -> Optional[Path]:
    """<session>/raw/rosbag/<bag>.bag is the Oxford Spires layout."""
    parents = bag.resolve().parents
    if len(parents) > 2 and parents[0].name == "rosbag" and parents[1].name == "raw":
        return parents[2]
    return None


def default_ground_truth(dataset: Dataset, bag: Path) -> Optional[Path]:
    """Ground truth that lies at the dataset's own place beside the bag, or None."""
    candidates: List[Path] = []
    if dataset.name == "oxford":
        session = oxford_session(bag)
        if session is not None:
            candidates.append(session / "processed/trajectory/gt-tum.txt")
    elif dataset.name == "uma-vi":
        # <root>/bags/<sequence>_cam2.bag and <root>/sequences/<sequence>/imu0_trajectory.csv
        candidates.append(bag.resolve().parents[1] / "sequences" / sequence_name(dataset, bag) / "imu0_trajectory.csv")
    elif dataset.name == "tumvi":
        candidates.append(REPO_ROOT / "ov_data/tum_vi" / (bag.stem + ".txt"))
    elif dataset.name == "kitti360":
        # drive 0003 -> ov_data/kitti360/dataset-0003.txt; only the drives shipped with the repository
        candidates.append(KITTI360_GROUND_TRUTH / "dataset-{}.txt".format(sequence_name(dataset, bag)))
    return next((path for path in candidates if path.is_file()), None)


@dataclass
class Plan:
    dataset: Dataset
    bag: Path
    config: Path
    run_dir: Path
    workspace: Path
    ground_truth: Optional[Path]
    images_zip: Optional[Path]
    start: str
    duration: str
    rate: str
    stages: Tuple[str, ...]
    dry_run: bool
    offline: bool = True
    appearance: bool = False      # chain.offline.appearance: loop candidates from place recognition (SALAD)

    @property
    def work_name(self) -> str:
        """Display work directory: a map with the offline refinement never shares its page and renders with one
        without it."""
        return "work-offline" if self.offline else "work"

    def stage_key(self, stage: str) -> str:
        """Name of a stage in oneclick.json and its log: the display with the offline refinement is its own."""
        return stage + "-offline" if stage == "display" and self.offline else stage

    @property
    def sequence_file(self) -> Path:
        return self.display_dir / ("sequence-offline.yaml" if self.offline else "sequence.yaml")

    @property
    def sequence(self) -> str:
        return sequence_name(self.dataset, self.bag)

    @property
    def display_dir(self) -> Path:
        return self.run_dir / "display"

    @property
    def log_dir(self) -> Path:
        return self.run_dir.parent / (self.run_dir.name + ".oneclick")


def make_plan(arguments: argparse.Namespace) -> Plan:
    dataset = DATASETS[arguments.dataset]
    bag = Path(arguments.bag).expanduser().resolve()
    config = Path(arguments.config).expanduser().resolve() if arguments.config else (
        REPO_ROOT / "config" / dataset.config_dir / PROFILE_NAME)
    workspace = Path(setting("VISTREAM_WS", "")).expanduser().resolve() if setting("VISTREAM_WS") else None
    if workspace is None:
        raise StageError("VISTREAM_WS is not set; copy vistream.env.example to vistream.env and fill it in")
    if arguments.run_dir:
        run_dir = Path(arguments.run_dir).expanduser().resolve()
    else:
        output = Path(arguments.output or setting("VISTREAM_OUTPUT") or (REPO_ROOT / "output/vistream")).expanduser()
        stamp = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        name = arguments.name or "{}_{}_{}".format(dataset.name, sequence_name(dataset, bag), stamp)
        run_dir = output.resolve() / name
    ground_truth = (Path(arguments.gt).expanduser().resolve() if arguments.gt
                    else default_ground_truth(dataset, bag))
    stages = tuple(stage for stage in STAGES if stage not in set(arguments.skip))
    if arguments.run_dir and "run" in stages and (run_dir / "completed.marker").is_file():
        stages = tuple(stage for stage in stages if stage != "run")
        log("run directory is complete; the run stage is skipped")
    return Plan(dataset=dataset, bag=bag, config=config, run_dir=run_dir, workspace=workspace,
                ground_truth=ground_truth,
                images_zip=Path(arguments.images_zip).expanduser().resolve() if arguments.images_zip else None,
                start=str(arguments.start), duration=str(arguments.duration),
                rate=str(arguments.rate if arguments.rate is not None else dataset.rate),
                stages=stages, dry_run=arguments.dry_run, offline=arguments.offline,
                appearance=arguments.offline and getattr(arguments, "offline_appearance", False))


def check_environment(plan: Plan) -> List[str]:
    """Problems that stop the requested stages; an empty list means ready."""
    problems = []
    for name in ENV_REQUIRED:
        value = setting(name)
        if not value:
            problems.append("{} is not set (vistream.env)".format(name))
        elif name == "VISTREAM_WS" and "build" in plan.stages:
            continue    # the build stage creates it
        elif name != "VISTREAM_WS" and "run" not in plan.stages:
            continue    # HorizonStream runs only in the run stage
        elif name == "VISTREAM_WS" and not {"run", "evaluate"} & set(plan.stages):
            continue    # the display, the offline refinement included, needs no workspace
        elif not Path(value).expanduser().exists():
            problems.append("{} does not exist: {}".format(name, value))
    for name in ("RENDER_PYTHON", "OFFLINE_PYTHON", "MODEL_CHECKPOINT", "VISTREAM_LAPACK_LIBRARY", "LD_PRELOAD_MODEL",
                 "SKY_MODEL", "SKY_HELPER", "SALAD_BACKBONE", "SALAD_WEIGHTS"):
        value = setting(name)
        if value and not Path(value).expanduser().exists():
            problems.append("{} does not exist: {}".format(name, value))
    if bool(setting("SKY_MODEL")) != bool(setting("SKY_HELPER")):
        problems.append("SKY_MODEL and SKY_HELPER go together")
    if "display" in plan.stages and plan.offline:
        missing = offline_modules_missing(offline_python())
        if missing:
            problems.append("the offline refinement needs {} in {} (set OFFLINE_PYTHON, or pass --no-offline)".format(
                missing, offline_python()))
        if plan.appearance:
            unset = [name for name in SALAD_SETTINGS if not setting(name)]
            if unset:
                problems.append("--offline-appearance needs {} (vistream.env)".format(" and ".join(unset)))
    if "run" in plan.stages and not plan.bag.is_file():
        problems.append("bag not found: {}".format(plan.bag))
    if not plan.config.is_file():
        problems.append("profile not found: {}".format(plan.config))
    if plan.images_zip is not None and not plan.images_zip.is_file():
        problems.append("images zip not found: {}".format(plan.images_zip))
    if plan.ground_truth is not None and not plan.ground_truth.is_file():
        problems.append("ground truth not found: {}".format(plan.ground_truth))
    needs_run = {"evaluate", "display"} & set(plan.stages)
    if needs_run and "run" not in plan.stages and not (plan.run_dir / "completed.marker").is_file():
        problems.append("no completed run in {}; run it first or drop --skip run".format(plan.run_dir))
    if "run" in plan.stages and plan.run_dir.exists():
        problems.append("run directory already exists: {}; give a new --name or resume with --run-dir".format(
            plan.run_dir))
    source = workspace_source(plan.workspace)
    enclosing = enclosing_workspace(plan.workspace)
    if source is None and enclosing is not None:
        problems.append("VISTREAM_WS {} lies inside the catkin workspace {}, whose profile `catkin config` would "
                        "rewrite; choose a folder outside it".format(plan.workspace, enclosing))
    if source is not None and source != REPO_ROOT:
        problems.append("VISTREAM_WS {} builds {}, not this checkout {}".format(plan.workspace, source, REPO_ROOT))
    if "run" in plan.stages and "build" not in plan.stages and \
            not (plan.workspace / "devel/lib/ov_msckf/vistream_estimator").exists():
        problems.append("no estimator binary in {}; drop --skip build".format(plan.workspace))
    return problems


OFFLINE_MODULES = "import numpy, scipy, gtsam, torch, cv2; cv2.SIFT_create()"
SALAD_SETTINGS = ("SALAD_BACKBONE", "SALAD_WEIGHTS")


def offline_python() -> str:
    """Interpreter of the offline refinement: GTSAM, PyTorch and OpenCV with SIFT; default: this one."""
    return setting("OFFLINE_PYTHON") or sys.executable


def offline_modules_missing(python: str, imports: str = OFFLINE_MODULES) -> Optional[str]:
    """None when the interpreter has what the offline refinement (or `imports`) imports, else the import error."""
    try:
        result = subprocess.run([python, "-c", imports], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as error:
        return str(error)
    if result.returncode == 0:
        return None
    lines = (result.stderr or result.stdout).strip().splitlines()
    return lines[-1] if lines else "exit code {}".format(result.returncode)


def workspace_source(workspace: Path) -> Optional[Path]:
    """The source space a catkin_tools workspace is configured with, or None when it is not configured."""
    config = workspace / ".catkin_tools/profiles/default/config.yaml"
    if not config.is_file():
        return None
    match = re.search(r"^source_space:\s*(\S+)\s*$", config.read_text(), re.M)
    if not match:
        return None
    source = Path(match.group(1))
    return (source if source.is_absolute() else workspace / source).resolve()


def enclosing_workspace(workspace: Path) -> Optional[Path]:
    """The nearest folder above `workspace` that is a catkin workspace (catkin_tools or catkin_make), or None.
    `catkin config --workspace` acts on such an enclosing workspace instead of creating a new one."""
    for parent in workspace.parents:
        if (parent / ".catkin_tools").is_dir() or (parent / ".catkin_workspace").is_file():
            return parent
    return None


# ----------------------------------------------------------------------------------------------------------------
# --check: every tool and setting a full run needs, without a bag


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""


ROS_SETUP = Path("/opt/ros/noetic/setup.bash")
VISTREAM_MODULES = "import numpy, scipy, h5py, yaml, cv2, matplotlib, PIL"
MODEL_MODULES = "import torch, rospkg"
RENDER_MODULES = "import numba"


def python_problem(python: Optional[str], imports: str) -> Optional[str]:
    """None when `python` runs and imports `imports`, else what went wrong."""
    if not python:
        return "not set"
    path = shutil.which(python) or python
    if not os.path.isfile(path) or not os.access(path, os.X_OK):
        return "not an executable file: {}".format(python)
    return offline_modules_missing(path, imports)


def run_checks(offline: bool = True, appearance: bool = False) -> List[Check]:
    """Every check of `vistream.sh --check`; a failed one carries the fix."""
    checks: List[Check] = []

    def add(name: str, problem: Optional[str], ok_detail: str, fix: str) -> None:
        checks.append(Check(name, problem is None, ok_detail if problem is None else problem, fix))

    env_file = os.environ.get("VISTREAM_ENV_FILE")
    if env_file:
        add("vistream.env", None if Path(env_file).is_file() else "missing: {}".format(env_file), env_file,
            "cp vistream.env.example vistream.env, then edit its paths")

    add("ROS Noetic", None if ROS_SETUP.is_file() else "{} not found".format(ROS_SETUP), str(ROS_SETUP),
        "install ROS Noetic (ros-noetic-desktop-full) on Ubuntu 20.04, or use the Docker image")
    roslaunch = shutil.which("roslaunch")
    add("roslaunch", None if roslaunch else "not on PATH", roslaunch or "",
        "source /opt/ros/noetic/setup.bash (vistream.sh does this) after installing ROS Noetic")
    catkin = shutil.which("catkin")
    add("catkin", None if catkin else "not on PATH", catkin or "",
        "sudo apt install python3-catkin-tools")

    workspace = setting("VISTREAM_WS")
    problem = None if workspace else "not set"
    if workspace:
        path = Path(workspace).expanduser().resolve()
        source, enclosing = workspace_source(path), enclosing_workspace(path)
        if source is not None and source != REPO_ROOT:
            problem = "{} builds {}, not this checkout {}".format(path, source, REPO_ROOT)
        elif source is None and enclosing is not None:
            problem = "{} lies inside the catkin workspace {}".format(path, enclosing)
    add("VISTREAM_WS", problem, "{}{}".format(workspace, "" if workspace and Path(workspace).expanduser().exists()
                                              else " (created by the first build)"),
        "set VISTREAM_WS in vistream.env to a new folder outside any other catkin workspace")

    source = setting("HORIZONSTREAM_SOURCE_PATH")
    problem = None
    if not source:
        problem = "not set"
    elif not (Path(source).expanduser() / "horizonstream").is_dir():
        problem = "no horizonstream/ package in {}".format(source)
    add("HORIZONSTREAM_SOURCE_PATH", problem, source or "",
        "clone https://github.com/3DAgentWorld/HorizonStream (commit 9602f53) and set HORIZONSTREAM_SOURCE_PATH "
        "to the clone")

    checkpoint = setting("MODEL_CHECKPOINT")
    path = Path(checkpoint).expanduser() if checkpoint else (
        Path(source).expanduser() / DEFAULT_CHECKPOINT if source else None)
    add("checkpoint", ("neither MODEL_CHECKPOINT nor HORIZONSTREAM_SOURCE_PATH is set" if path is None else
                       None if path.is_file() else "not found: {}".format(path)), str(path),
        "download HorizonStream.pt from https://huggingface.co/NicolasCC/HorizonStream into "
        "<HORIZONSTREAM_SOURCE_PATH>/{}, or set MODEL_CHECKPOINT to the file".format(DEFAULT_CHECKPOINT))

    vistream_python = setting("VISTREAM_PYTHON", sys.executable)
    add("VISTREAM_PYTHON", python_problem(vistream_python, VISTREAM_MODULES), vistream_python,
        "use Python 3.8 (the ROS Noetic one) with numpy, scipy, h5py, PyYAML, OpenCV, matplotlib and Pillow, "
        "and set VISTREAM_PYTHON")
    model_python = setting("MODEL_PYTHON")
    add("MODEL_PYTHON", python_problem(model_python, MODEL_MODULES), model_python or "",
        "create the HorizonStream environment (PyTorch with CUDA), pip install rospkg catkin_pkg in it, and set "
        "MODEL_PYTHON to its interpreter")
    render_python = setting("RENDER_PYTHON", vistream_python)
    add("RENDER_PYTHON", python_problem(render_python, RENDER_MODULES), render_python,
        "pip install numba in VISTREAM_PYTHON, or set RENDER_PYTHON to an interpreter that has it")

    preload = setting("LD_PRELOAD_MODEL")
    if preload:
        add("LD_PRELOAD_MODEL", None if Path(preload).expanduser().is_file() else "not found: {}".format(preload),
            preload, "point LD_PRELOAD_MODEL at an existing libffi.so, or leave it empty")
    lapack = setting("VISTREAM_LAPACK_LIBRARY")
    if lapack:
        add("VISTREAM_LAPACK_LIBRARY", None if Path(lapack).expanduser().is_file() else "not found: {}".format(lapack),
            lapack, "point VISTREAM_LAPACK_LIBRARY at libmkl_rt.so, or leave it empty")

    if offline:
        python = offline_python()
        problem = python_problem(python, OFFLINE_MODULES)
        add("OFFLINE_PYTHON", problem, python,
            "set OFFLINE_PYTHON to Python >= 3.11 with GTSAM 4.3, numpy, scipy, PyTorch and OpenCV >= 4.4 (SIFT); "
            "or pass --no-offline")
    if offline and appearance:
        for name in SALAD_SETTINGS:
            value = setting(name)
            add(name, None if value and Path(value).expanduser().is_file() else
                ("not set" if not value else "not found: {}".format(value)), value or "",
                "download dinov2_vitb14_pretrain.pth and dino_salad.ckpt (github.com/serizba/salad) and set "
                "SALAD_BACKBONE and SALAD_WEIGHTS")
    return checks


def report_checks(checks: Sequence[Check]) -> int:
    """Print every check and a summary; 0 when all passed."""
    width = max(len(check.name) for check in checks)
    for check in checks:
        log("{} {}  {}".format("ok  " if check.ok else "FAIL", check.name.ljust(width), check.detail))
        if not check.ok and check.fix:
            log("     {}  fix: {}".format(" " * width, check.fix))
    failed = [check.name for check in checks if not check.ok]
    if failed:
        log("{} of {} checks failed: {}".format(len(failed), len(checks), ", ".join(failed)))
        return 1
    log("all {} checks passed".format(len(checks)))
    return 0


# ----------------------------------------------------------------------------------------------------------------
# Stages


def run_command(command: Sequence[str], plan: Plan, environment: Optional[Mapping[str, str]] = None,
                log_path: Optional[Path] = None, cwd: Optional[Path] = None) -> None:
    prefix = " ".join("{}={}".format(k, shlex.quote(str(v))) for k, v in sorted((environment or {}).items()))
    log("$ " + (prefix + " " if prefix else "") + " ".join(shlex.quote(str(part)) for part in command))
    if plan.dry_run:
        return
    merged = dict(os.environ)
    merged.update({key: str(value) for key, value in (environment or {}).items()})
    if log_path is None:
        completed = subprocess.run([str(part) for part in command], env=merged, cwd=cwd)
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as stream:
            process = subprocess.Popen([str(part) for part in command], env=merged, cwd=cwd,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                stream.write(line)
                sys.stdout.write(line)
            completed = subprocess.CompletedProcess(command, process.wait())
    if completed.returncode != 0:
        where = " (log: {})".format(log_path) if log_path else ""
        raise StageError("command failed with exit code {}{}".format(completed.returncode, where))


def stage_build(plan: Plan) -> Dict[str, object]:
    workspace = plan.workspace
    if workspace_source(workspace) is None:
        log("configuring a new catkin workspace {} for {}".format(workspace, REPO_ROOT))
        if not plan.dry_run:
            workspace.mkdir(parents=True, exist_ok=True)
        run_command(["catkin", "config", "--workspace", workspace, "--init", "--source-space", REPO_ROOT,
                     "--extend", "/opt/ros/noetic", "--cmake-args", "-DCMAKE_BUILD_TYPE=Release",
                     "-DPYTHON_EXECUTABLE=/usr/bin/python3"], plan)
    jobs = setting("BUILD_JOBS", str(max(1, (os.cpu_count() or 2) // 2)))
    run_command(["catkin", "build", "--workspace", workspace, "-j", jobs, "--no-status", "--summarize"], plan,
                log_path=plan.log_dir / "build.log")
    return {"workspace": str(workspace), "source": str(REPO_ROOT), "commit": git_commit()}


def git_commit() -> str:
    """The checkout's commit (with +dirty), or "unknown" outside a Git checkout such as a release archive."""
    def git(*arguments: str) -> str:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), *arguments], text=True,
                                       stderr=subprocess.DEVNULL).strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain")
        return commit + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def runner_environment(plan: Plan) -> Dict[str, str]:
    dataset = plan.dataset
    python = sys.executable
    environment = dict(dataset.run_environment)
    environment.update({
        "CATKIN_WS": str(plan.workspace),
        "CONFIG": str(plan.config),
        "BAG": str(plan.bag),
        "BAG_START": plan.start,
        "BAG_DURATION": plan.duration,
        "BAG_REALTIME_FACTOR": plan.rate,
        "OUTPUT_ROOT": str(plan.run_dir.parent),
        "RUN_NAME": plan.run_dir.name,
        "RUN_DIR": str(plan.run_dir),
        "MODEL_PYTHON": setting("MODEL_PYTHON"),
        "HORIZONSTREAM_SOURCE_PATH": setting("HORIZONSTREAM_SOURCE_PATH"),
        "VISTREAM_OUTPUT_PYTHON": python,
        "ASYNC_LOG_PYTHON": python,
        "CUDA_DEVICE": setting("CUDA_DEVICE", "0"),
        "EXPERIMENT_LABEL": "{} {} VIStream".format(dataset.label, plan.sequence),
    })
    for name in ("ROS_MASTER_PORT", "MODEL_CHECKPOINT", "LD_PRELOAD_MODEL"):
        if setting(name):
            environment[name] = setting(name)
    # The library is set explicitly either way, so that a value exported from vistream.env never reaches a runner
    # without its backend (the estimator then stops: "VISTREAM_LAPACK_LIBRARY requires backend=mkl").
    environment["VISTREAM_LAPACK_LIBRARY"] = ""
    if setting("VISTREAM_LAPACK_LIBRARY"):
        environment["VISTREAM_LAPACK_BACKEND"] = "mkl"
        environment["VISTREAM_LAPACK_LIBRARY"] = setting("VISTREAM_LAPACK_LIBRARY")
    # Values given under pre-rename names were resolved above; blank them so the runner's own fallback cannot
    # bring them back.
    for legacy in LEGACY_ENVIRONMENT.values():
        if legacy in os.environ:
            environment[legacy] = ""
    if dataset.name == "uma-vi":
        # run_uma_vi_stream.sh finds the bias priors from the dataset root and the sequence name.
        environment["UMA_VI_ROOT"] = str(plan.bag.parents[1])
        environment["UMA_VI_SEQUENCE"] = plan.sequence
    return environment


def stage_run(plan: Plan) -> Dict[str, object]:
    runner = SCRIPT_DIR / plan.dataset.runner
    run_command(["bash", runner], plan, runner_environment(plan), log_path=plan.log_dir / "run.log")
    if not plan.dry_run and not (plan.run_dir / "completed.marker").is_file():
        raise StageError("the runner finished without completed.marker in {}".format(plan.run_dir))
    return {"runner": plan.dataset.runner, "profile": str(plan.config), "bag": str(plan.bag),
            "bag_start": plan.start, "bag_duration": plan.duration, "bag_rate": plan.rate}


def stage_evaluate(plan: Plan) -> Dict[str, object]:
    if plan.ground_truth is None:
        log("no ground truth given or found beside the dataset; evaluation skipped (pass --gt FILE)")
        return {"status": "skipped", "reason": "no ground truth"}
    if plan.dataset.name == "tumvi" and not plan.sequence.startswith("room"):
        log("note: TUM-VI ground truth outside the room sequences covers only the start and the end; "
            "the full-trajectory ATE below uses only those parts")
    run_command([sys.executable, SCRIPT_DIR / "evaluate_vistream_run.py", plan.dataset.evaluator_profile,
                 "--run-dir", plan.run_dir, "--ground-truth", plan.ground_truth, "--catkin-ws", plan.workspace,
                 "--python", sys.executable], plan, log_path=plan.log_dir / "evaluate.log")
    return {"status": "complete", "ground_truth": str(plan.ground_truth),
            "result": str(plan.run_dir / "evaluation.json")}


def write_images_zip(bag: Path, topic: str, destination: Path) -> int:
    """cam0/<seconds>.jpg members from one camera topic of a bag, the layout the display flow's recolour expects.

    The member name is the header stamp with nine decimals. 16-bit grey keeps its high byte, as cv_bridge gives it
    to the estimator; colour is stored as JPEG quality 95 without zip compression.
    """
    import cv2
    import numpy as np
    import rosbag

    temporary = destination.with_name(destination.name + ".partial")
    count = 0
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive, rosbag.Bag(str(bag)) as source:
        for _, message, _ in source.read_messages(topics=[topic]):
            image = decode_image(message, cv2, np)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise StageError("JPEG encoding failed at {}".format(message.header.stamp))
            stamp = message.header.stamp
            archive.writestr("cam0/%d.%09d.jpg" % (stamp.secs, stamp.nsecs), jpeg.tobytes())
            count += 1
    if count == 0:
        temporary.unlink()
        raise StageError("no images on {} in {}".format(topic, bag))
    os.replace(temporary, destination)
    return count


def decode_image(message, cv2, np):
    """BGR or grey uint8 image from a sensor_msgs Image or CompressedImage."""
    if hasattr(message, "format") and not hasattr(message, "encoding"):
        image = cv2.imdecode(np.frombuffer(message.data, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise StageError("undecodable compressed image")
        return image if image.dtype == np.uint8 else (image >> 8).astype(np.uint8)
    shape = (message.height, message.width)
    encoding = message.encoding
    if encoding == "mono8":
        return np.frombuffer(message.data, np.uint8).reshape(shape)
    if encoding == "mono16":
        dtype = np.dtype(">u2" if message.is_bigendian else "<u2")
        return (np.frombuffer(message.data, dtype).reshape(shape) >> 8).astype(np.uint8)
    channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4}
    if encoding not in channels:
        raise StageError("unsupported image encoding: " + encoding)
    image = np.frombuffer(message.data, np.uint8).reshape(shape + (channels[encoding],))
    conversion = {"rgb8": cv2.COLOR_RGB2BGR, "bgra8": cv2.COLOR_BGRA2BGR, "rgba8": cv2.COLOR_RGBA2BGR}
    return cv2.cvtColor(image, conversion[encoding]) if encoding in conversion else image


def camera_topic(calibration: Path) -> str:
    import yaml

    text = calibration.read_text()
    text = re.sub(r"^%YAML.*\n", "", text)
    return str(yaml.safe_load(text)["cam0"]["rostopic"])


def run_calibration(plan: Plan) -> Path:
    """The camera calibration the run used: its snapshot when the runner kept one, else the profile's."""
    snapshot = plan.run_dir / "kalibr_imucam_chain.yaml"
    return snapshot if snapshot.is_file() else plan.config.parent / "kalibr_imucam_chain.yaml"


def write_sequence_file(plan: Plan, images_zip: Path, poses: Path) -> Path:
    import yaml

    radius_source = Path(setting("HORIZONSTREAM_SOURCE_PATH", "")).expanduser() / "horizonstream/io/save_points.py"
    radius_source = radius_source if setting("HORIZONSTREAM_SOURCE_PATH") and radius_source.is_file() else None
    overrides = {"render": setting("RENDER_PYTHON")} if setting("RENDER_PYTHON") else {}
    if plan.offline and setting("OFFLINE_PYTHON"):
        overrides["offline"] = setting("OFFLINE_PYTHON")
    sequence = {
        "name": "{}-{}".format(plan.dataset.name, plan.sequence),
        "title": "{} {}".format(plan.dataset.label, plan.sequence),
        "work_dir": plan.work_name,
        "inputs": {
            "run": str(plan.run_dir / "run.vistream.h5"),
            "poses": str(poses / "poses.npz"),
            "pose_provenance": str(poses / "provenance.json"),
            "calibration": str(run_calibration(plan)),
            "estimator_config": str(plan.run_dir / "estimator_config.yaml"),
            "images_zip": str(images_zip),
        },
        "assets": {
            "sky_model": setting("SKY_MODEL"),
            "sky_helper": setting("SKY_HELPER"),
            "radius_source": str(radius_source) if radius_source else None,
        },
        "execution": {"python": sys.executable, "python_overrides": overrides,
                      "gpu": setting("CUDA_DEVICE", "0"), "nice": 15},
    }
    chain: Dict[str, object] = {}
    if range_rule(plan) is not None:
        chain["range"] = range_rule(plan)
    if plan.offline:
        chain["offline"] = {"enabled": True}
    if plan.appearance:
        chain["offline"]["appearance"] = True
        sequence["assets"]["salad_backbone"] = setting("SALAD_BACKBONE")
        sequence["assets"]["salad_weights"] = setting("SALAD_WEIGHTS")
    if chain:
        sequence["chain"] = chain
    path = plan.sequence_file
    header = "# Display sequence written by vistream_oneclick.py; edit and rerun vistream_display.py as needed.\n"
    path.write_text(header + yaml.safe_dump(sequence, sort_keys=False))
    return path


def view_settings(sequence_path: Path, azimuth: float, elevation: float, width: int, height: int,
                  low: float = 0.5, high: float = 99.5, sample: int = 2_000_000) -> str:
    """The settings block the view page prints, computed without the page.

    The view covers the low..high percentile of the kept points on each screen axis and every camera position,
    padded by 5 % and widened to the raster aspect.
    """
    import numpy as np

    sys.path.insert(0, str(SCRIPT_DIR))
    from visualize_vistream_pointcloud import project_points
    from vistream_display import Sequence as DisplaySequence

    export, keep_path, cameras_path = DisplaySequence(sequence_path).view()
    record = json.loads((export / "manifest.json").read_text())
    xyz = np.load(export / record["arrays"]["xyz"]["path"], mmap_mode="r")
    keep = np.flatnonzero(np.load(keep_path, mmap_mode="r"))
    if keep.size == 0:
        raise StageError("the display cloud kept no point")
    rng = np.random.default_rng(20261111)
    pick = np.sort(rng.choice(keep, size=min(sample, keep.size), replace=False))
    screen = project_points(np.asarray(xyz[pick], dtype=np.float64), azimuth, elevation)[:, :2]
    lower, upper = np.percentile(screen, low, axis=0), np.percentile(screen, high, axis=0)
    centres = np.array([np.asarray(T)[:3, 3] for T in json.loads(cameras_path.read_text())["T_G_C"]])
    cameras = project_points(centres, azimuth, elevation)[:, :2]
    lower, upper = np.minimum(lower, cameras.min(0)), np.maximum(upper, cameras.max(0))
    centre, span = (lower + upper) / 2, (upper - lower) * 1.05
    span = np.array([max(span[0], span[1] * width / height), max(span[1], span[0] * height / width)])
    limits = [centre[0] - span[0] / 2, centre[0] + span[0] / 2, centre[1] - span[1] / 2, centre[1] + span[1] / 2]
    return "\n".join((
        "azimuth_deg: {:g}".format(azimuth),
        "elevation_deg: {:g}".format(elevation),
        "limits: [{}]".format(", ".join("{:.3f}".format(value) for value in limits)),
        "raster_px: [{}, {}]".format(width, height),
        "show_cameras: true",
    )) + "\n"


RENDERS = (("top", -90.0, 90.0, 3600, 3600, "top-down"), ("oblique", -60.0, 30.0, 3600, 2400, "oblique"))
# Indoor range rule (at least 4 m = 20 x 0.2 m instead of 30 m): consecutive frames get a
# distant surface wrong together, so neither the confidence rule nor the offline refinement removes those points.
INDOOR_RANGE = {"minimum_spacing_m": 0.2, "spacing_multiplier": 20}
# TUM-VI's room is small: with a hand-held camera the frames are about 0.25 m apart, so the rule above still keeps
# 5 m at the median; a hard 3 m keeps the room's walls and drops what lies beyond them.
TUMVI_RANGE = dict(INDOOR_RANGE, maximum_distance_m=3)
CEILING_CUT_M = 0.8   # indoor renders drop points this far above the start camera, or the ceiling hides the room


def range_rule(plan: Plan) -> Optional[Dict[str, float]]:
    """The range rule of the sequence file: TUM-VI's, the indoor one, or None for the display default (30 m)."""
    if plan.dataset.name == "tumvi":
        return dict(TUMVI_RANGE)
    return dict(INDOOR_RANGE) if indoor(plan) else None


def indoor(plan: Plan) -> bool:
    """TUM-VI, ScaRF and UMA-VI sequences are indoors, except the UMA-VI sessions named Outdoor."""
    return plan.dataset.name in ("tumvi", "scarf") or (
        plan.dataset.name == "uma-vi" and "outdoor" not in plan.sequence.lower())


def stage_display(plan: Plan) -> Dict[str, object]:
    display = plan.display_dir
    if not plan.dry_run:
        display.mkdir(parents=True, exist_ok=True)
    calibration = run_calibration(plan)
    images_zip = plan.images_zip or display / "images.zip"
    if plan.images_zip is None and not images_zip.is_file():
        topic = camera_topic(calibration)
        log("writing the display images of {} from {}".format(topic, plan.bag))
        if not plan.dry_run:
            log("{} images in {}".format(write_images_zip(plan.bag, topic, images_zip), images_zip))
    poses = display / "poses"
    if not (poses / "poses.npz").is_file():
        run_command([sys.executable, SCRIPT_DIR / "extract_vistream_run_poses.py", "--run-dir", plan.run_dir,
                     "--output", poses, "--protocol", SCRIPT_DIR / "display_assets/pose-protocol.yaml"], plan)
    sequence = plan.sequence_file
    if not plan.dry_run:
        sequence = write_sequence_file(plan, images_zip, poses)
    display_tool = SCRIPT_DIR / "vistream_display.py"
    run_command([sys.executable, display_tool, "all", sequence], plan,
                log_path=plan.log_dir / (plan.stage_key("display") + ".log"))
    renders = []
    figures_dir = display / plan.work_name / "figures"
    cut: List[object] = []
    if indoor(plan):
        cut = ["--cut", 0, 0, 1, CEILING_CUT_M, "--cut-label", "ceiling cut"]
    for name, azimuth, elevation, width, height, label in RENDERS:
        if not plan.dry_run and current_render(sequence, figures_dir, name):
            log("the {} render of this cloud exists; skipped".format(name))
            continue
        view = display / plan.work_name / "view-{}.txt".format(name)
        if not plan.dry_run:
            view.write_text(view_settings(sequence, azimuth, elevation, width, height))
        if plan.offline:
            label += ", offline refinement" + (" with place recognition" if plan.appearance else "")
        if cut:
            label += ", points more than {:g} m above the start camera removed".format(CEILING_CUT_M)
        run_command([setting("RENDER_PYTHON", sys.executable), display_tool, "render", sequence, "--view", view,
                     "--no-cameras", "--name", name, *cut,
                     "--title", "{} {}, {}".format(plan.dataset.label, plan.sequence, label)], plan)
        renders.append(str(view))
    figures = sorted(str(path) for path in figures_dir.glob("*.png") if not path.name.endswith("-raster.png"))
    result = {"sequence": str(sequence), "images_zip": str(images_zip), "renders": figures or renders,
              "page": "{} {} serve {}".format(sys.executable, display_tool, sequence)}
    if plan.offline and not plan.dry_run:
        summary = view_cloud(sequence)[0] / "offline" / "summary.json"
        if summary.is_file():
            result["offline_summary"] = str(summary)
    return result


def view_cloud(sequence: Path) -> Tuple[Path, str]:
    """Export directory that the page and the renders of a sequence file read now, and the digest of its keep mask."""
    sys.path.insert(0, str(SCRIPT_DIR))
    import vistream_display

    seq = vistream_display.Sequence(Path(sequence))
    export, keep, _ = seq.view()
    return export, vistream_display.sha256_file(keep) if keep.is_file() else ""


def current_render(sequence: Path, figures_dir: Path, name: str) -> bool:
    """Whether the render `name` exists and was drawn from the cloud the sequence file gives now. A render of an
    earlier cloud (other filters or refinement settings in the same work directory) moves, with its record and
    config, into figures/earlier-<its export directory>/, so that it is drawn again and the old one is kept."""
    import yaml

    pngs = [p for p in figures_dir.glob("*-{}.png".format(name)) if not p.name.endswith("-raster.png")]
    if not pngs:
        return False
    export, keep_sha = view_cloud(sequence)
    current = True
    for png in pngs:
        config_path = figures_dir.parent / "config" / "render-{}.yaml".format(png.stem)
        try:
            config = yaml.safe_load(config_path.read_text())
            old_export = (Path(sequence).parent / config["manifest"]).parent
            drawn = old_export.resolve() == export.resolve() and config["keep_mask"]["sha256"] == keep_sha
        except (OSError, KeyError, TypeError, yaml.YAMLError):
            old_export, drawn = Path("unknown"), False
        if drawn:
            continue
        current = False
        earlier = figures_dir / "earlier-{}".format(old_export.name)
        earlier.mkdir(parents=True, exist_ok=True)
        for path in [png, png.with_suffix(".json"), png.with_name(png.stem + "-raster.png"), config_path]:
            if path.exists():
                path.rename(earlier / path.name)
        log("the {} render was drawn from {}; moved to {}".format(name, old_export.name, earlier))
    return current


STAGE_FUNCTIONS = {"build": stage_build, "run": stage_run, "evaluate": stage_evaluate, "display": stage_display}


# ----------------------------------------------------------------------------------------------------------------


def summary_lines(plan: Plan, record: Mapping[str, object]) -> List[str]:
    lines = ["run directory: {}".format(plan.run_dir), "one-click logs: {}".format(plan.log_dir)]
    evaluation = record.get("stages", {}).get("evaluate", {})
    if evaluation.get("status") == "complete" and Path(str(evaluation["result"])).is_file():
        result = json.loads(Path(str(evaluation["result"])).read_text())
        tracking = result.get("tracking", {})
        lines.append("tracking evaluation: {} ({})".format(tracking.get("status"), evaluation["result"]))
        for alignment, metrics in sorted(tracking.get("metrics", {}).items()):
            if "ate_rmse_m" in metrics:
                lines.append("  ATE RMSE {}: {} m, {} deg".format(alignment, metrics["ate_rmse_m"], metrics["ate_rmse_deg"]))
            elif "translational_drift_m" in metrics:
                lines.append("  endpoint drift {}: {} m, {} deg".format(
                    alignment, metrics["translational_drift_m"], metrics["rotational_drift_deg"]))
    display = record.get("stages", {}).get(plan.stage_key("display"), {})
    if display.get("offline_summary") and Path(str(display["offline_summary"])).is_file():
        summary = json.loads(Path(str(display["offline_summary"])).read_text())
        loops = summary.get("loops", {})
        position = summary.get("pose_change", {}).get("position_m", {})
        lines.append("offline refinement: {} of {} verified loops active, median pose change {} m ({})".format(
            loops.get("active"), loops.get("verified"),
            round(position["median"], 3) if "median" in position else None, display["offline_summary"]))
    for render in display.get("renders", []):
        lines.append("render: {}".format(render))
    if display.get("page"):
        lines.append("view page: {}".format(display["page"]))
    return lines


def load_record(plan: Plan) -> Dict[str, object]:
    """oneclick.json of the run: a resumed or repeated call adds its invocation and replaces only the stages it
    runs, so the record of the earlier stages stays."""
    path = plan.log_dir / "oneclick.json"
    record = json.loads(path.read_text()) if path.is_file() else {}
    if "invocations" not in record:   # a record written before invocations were kept
        earlier = {key: record.pop(key) for key in ("commit", "command") if key in record}
        record["invocations"] = [dict(earlier, stages=list(record.get("stages", {})))] if earlier else []
    record.update(dataset=plan.dataset.name, sequence=plan.sequence, bag=str(plan.bag))
    record.setdefault("stages", {})
    return record


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", nargs="?", choices=tuple(DATASETS),
                        help="paper benchmark profiles: {}; indoor reconstruction profiles: {}".format(
                            ", ".join(BENCHMARK_DATASETS), ", ".join(RECONSTRUCTION_DATASETS)))
    parser.add_argument("bag", nargs="?", help="input bag of one sequence")
    parser.add_argument("--check", action="store_true",
                        help="check the tools and vistream.env, print what is missing and how to fix it, and exit")
    parser.add_argument("--gt", help="ground-truth trajectory; default: the dataset's own file if found (Oxford "
                                     "Spires and UMA-VI beside the bag, KITTI-360 0003 and 0007 in ov_data/kitti360)")
    parser.add_argument("--name", help="run directory name (default: <dataset>_<sequence>_<UTC time>)")
    parser.add_argument("--output", help="parent of the run directory (default: VISTREAM_OUTPUT)")
    parser.add_argument("--run-dir", help="resume an existing run directory instead of starting a new one")
    parser.add_argument("--config", help="estimator profile (default: the dataset's configuration profile)")
    parser.add_argument("--start", type=float, default=0, help="bag start in seconds (default 0)")
    parser.add_argument("--duration", type=float, default=-1, help="seconds to play; -1 = to the end (default)")
    parser.add_argument("--rate", type=float, help="playback rate; 0 = unpaced (default: the dataset's protocol)")
    parser.add_argument("--images-zip", help="camera images for the display colours (default: written from the bag)")
    parser.add_argument("--skip", nargs="+", default=[], choices=STAGES, metavar="STAGE",
                        help="leave out stages: " + ", ".join(STAGES))
    parser.add_argument("--no-offline", dest="offline", action="store_false",
                        help="display the map as the run estimated it, without the offline refinement")
    parser.add_argument("--offline-appearance", action="store_true",
                        help="offline refinement also finds loops by place recognition (SALAD; needs SALAD_BACKBONE "
                             "and SALAD_WEIGHTS)")
    parser.add_argument("--dry-run", action="store_true", help="print every command without running anything")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = make_parser()
    arguments = parser.parse_args(argv)
    if arguments.offline_appearance and not arguments.offline:
        parser.error("--offline-appearance and --no-offline exclude each other")
    if arguments.check:
        return report_checks(run_checks(offline=arguments.offline, appearance=arguments.offline_appearance))
    if arguments.dataset is None or arguments.bag is None:
        parser.error("DATASET and BAG are required (or pass --check)")
    try:
        plan = make_plan(arguments)
        problems = check_environment(plan)
        if problems:
            for problem in problems:
                log("error: " + problem)
            return 2
        if not plan.dry_run:
            plan.log_dir.mkdir(parents=True, exist_ok=True)
        log("{} {} -> {}".format(plan.dataset.label, plan.sequence, plan.run_dir))
        log("stages: {}".format(", ".join(plan.stages) or "none"))
        record = load_record(plan)
        record["invocations"].append({"started": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                                      "commit": git_commit(), "command": sys.argv,
                                      "stages": [plan.stage_key(stage) for stage in plan.stages]})
        for stage in plan.stages:
            log("== {} ==".format(stage))
            started = datetime.datetime.utcnow()
            failure = None
            try:
                result = STAGE_FUNCTIONS[stage](plan)
            except StageError as error:
                result, failure = {"status": "failed", "error": str(error)}, error
            result["seconds"] = round((datetime.datetime.utcnow() - started).total_seconds(), 1)
            result["commit"] = record["invocations"][-1]["commit"]
            record["stages"][plan.stage_key(stage)] = result
            if not plan.dry_run:
                (plan.log_dir / "oneclick.json").write_text(json.dumps(record, indent=2) + "\n")
            if failure is not None:
                raise failure
        log("== done ==")
        for line in summary_lines(plan, record):
            log(line)
        return 0
    except StageError as error:
        log("error: {}".format(error))
        return 1


if __name__ == "__main__":
    sys.exit(main())

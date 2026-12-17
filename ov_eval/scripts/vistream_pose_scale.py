"""Runtime Pose-derived Depth scale and metric depth materialization.

Every Depth frame takes the per-frame scale that the estimator published and
packaging stored in the run HDF5 (reconstruction/pose_depth_scale, with the
policy in /pose_depth_scale). Callers own camera-pose extraction, session
boundaries, input identity checks, and pixel/time/RGB association.

The estimator gives a Depth frame a scale only when it uses the frame's Depth
answer. A frame whose answer it dropped (it came too late, for example) still
has Depth and a tracking pose but no scale, and without one it leaves a hole
in the map. ``scale.hold_previous: true`` lets such a frame take the scale of
the newest earlier frame that has one (hold_previous_scale).
"""

import math

import numpy as np


# The only scale source; ``scale.source`` may restate it.
SCALE_SOURCE = "runtime"
SCALE_SOURCE_LABEL = "runtime_pose_depth_scale"
MISSING_RUNTIME_SCALE = "run has no packaged runtime reconstruction/pose_depth_scale"
# Pose-window settings of the runtime policy; a configuration may restate them.
POSE_SCALE_KEYS = ("minimum_vio_displacement_m", "window_intervals")
RUNTIME_SCALE_SCHEMA = "vistream.pose-depth-scale.v1:"
RUNTIME_HISTORY_COLUMNS = (
    "timestamp_camera",
    "model_session_epoch",
    "step_available",
    "vio_displacement_m",
    "model_displacement",
    "step_admissible",
    "window_admissible_steps",
    "window_scale",
    "applied_scale",
    "applied_valid",
    "decision",
)


def scale_source(scale_cfg):
    """Return the scale source, ``runtime``; ``scale.source`` may only restate it."""
    source = scale_cfg.get("source", SCALE_SOURCE)
    if source != SCALE_SOURCE:
        raise ValueError("scale.source must be runtime")
    return source


def scale_policy(scale_cfg):
    """Identify a configuration's scale policy, ignoring timestamp association.

    The run HDF5 fixes the runtime policy, so only ``hold_previous`` varies.
    """
    scale_source(scale_cfg)
    # Written only when set, so that policies without it compare equal.
    if hold_previous_configured(scale_cfg):
        return {"source": SCALE_SOURCE, "hold_previous": True}
    return {"source": SCALE_SOURCE}


def hold_previous_configured(scale_cfg):
    """Return ``scale.hold_previous`` (false when missing)."""
    value = scale_cfg.get("hold_previous", False)
    if not isinstance(value, bool):
        raise ValueError("scale.hold_previous must be true or false")
    return value


def _text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def runtime_scale_policy(group):
    """Return the runtime policy recorded in the run's /pose_depth_scale attrs."""
    attrs = group.attrs
    for key in ("schema",) + POSE_SCALE_KEYS:
        if key not in attrs:
            raise ValueError(
                "runtime pose_depth_scale lacks the {} attribute".format(key)
            )
    schema = _text(attrs["schema"])
    if not schema.startswith(RUNTIME_SCALE_SCHEMA):
        raise ValueError("unsupported runtime pose_depth_scale schema: " + schema)
    window = np.asarray(attrs["window_intervals"])
    minimum = np.asarray(attrs["minimum_vio_displacement_m"])
    if window.shape != () or window.dtype.kind not in "iu" or window < 1:
        raise ValueError("runtime window_intervals must be a positive integer")
    if (
        minimum.shape != ()
        or minimum.dtype.kind not in "iuf"
        or not np.isfinite(minimum)
        or minimum <= 0
    ):
        raise ValueError(
            "runtime minimum_vio_displacement_m must be finite and positive"
        )
    policy = {
        "schema": schema,
        "window_intervals": int(window),
        "minimum_vio_displacement_m": float(minimum),
    }
    if "definition" in attrs:
        policy["definition"] = _text(attrs["definition"])
    return policy


def hold_previous_scale(times, scales, sessions=None):
    """Let Depth rows without a scale take the scale of the newest earlier row that has one.

    ``times`` and ``scales`` hold one value per Depth row, in any order; a row
    without a scale is NaN. ``sessions``, when given, names each row's model
    session: a scale is held only inside its own session, because the model's
    unit changes with the session. Rows before the first scale stay NaN.
    Returns the scales and the mask of the rows that hold an earlier scale.
    """
    times = np.asarray(times, dtype=np.float64)
    result = np.array(scales, dtype=np.float64)
    if times.shape != result.shape or times.ndim != 1:
        raise ValueError("hold_previous_scale needs one time and one scale per Depth row")
    held = np.zeros(len(result), dtype=bool)
    last = {}
    for row in np.argsort(times, kind="stable"):
        session = None if sessions is None else int(sessions[row])
        if np.isfinite(result[row]):
            last[session] = result[row]
        elif session in last:
            result[row], held[row] = last[session], True
    return result, held


def runtime_row_sessions(run, times, tolerance_s=1e-4):
    """Model session of every Depth row, as far as the run's scale records tell it.

    A row with a record has that record's session. A row without one is given
    the session of the first record after it: sessions follow one another, so
    when that is also the session of the scale before the row, the row lies
    inside it, and when it is not, the row may belong to either and holds
    nothing. Rows after the last record take its session. None when the run
    keeps no records.
    """
    group = run.get("pose_depth_scale")
    if group is None or "model_session_epoch" not in group or not len(group["timestamp_camera"]):
        return None
    record_times, epochs = group["timestamp_camera"][:], group["model_session_epoch"][:]
    order = np.argsort(record_times, kind="stable")
    at = np.searchsorted(record_times[order], np.asarray(times, dtype=np.float64) - tolerance_s)
    return epochs[order][np.minimum(at, len(order) - 1)]


def runtime_scale_rows(run, hold_previous=False):
    """Depth rows of a run file that have a runtime scale, in time order.

    Returns (rows, timestamps, scales, held): the row numbers in the run file
    and, with ``hold_previous``, also the rows that hold an earlier frame's
    scale, marked in ``held``.
    """
    rec = run["reconstruction"]
    times = rec["timestamp_camera"][:]
    scales = rec["pose_depth_scale"][:].astype(np.float64)
    valid = (rec["pose_depth_scale_valid"][:] > 0) & np.isfinite(scales) & (scales > 0)
    scales = np.where(valid, scales, np.nan)
    held = np.zeros(len(times), dtype=bool)
    if hold_previous:
        scales, held = hold_previous_scale(times, scales, runtime_row_sessions(run, times))
    rows = np.flatnonzero(np.isfinite(scales))
    rows = rows[np.argsort(times[rows], kind="stable")]
    return rows, times[rows], scales[rows], held[rows]


def runtime_held_rows(run, scales):
    """Rows whose entry of ``scales`` is held from an earlier frame, not the estimator's own."""
    return np.isfinite(scales) & ~(run["reconstruction/pose_depth_scale_valid"][:] > 0)


def runtime_frame_scales(run, hold_previous=False):
    """Return the packaged runtime scale of every Depth row and its policy.

    ``run`` is an open vistream.run HDF5 file. Rows whose
    reconstruction/pose_depth_scale_valid is 0 are NaN; valid rows are used
    unchanged. A run without the packaged scale is an error.
    With ``hold_previous`` a row without a scale takes the newest earlier one
    of its model session (hold_previous_scale); runtime_held_rows marks them.
    """
    rec = run.get("reconstruction")
    if rec is None or "pose_depth_scale" not in rec:
        raise ValueError(MISSING_RUNTIME_SCALE)
    if "pose_depth_scale" not in run:
        raise ValueError("run lacks the packaged /pose_depth_scale policy group")
    for name in ("timestamp_camera", "pose_depth_scale_valid"):
        if name not in rec:
            raise ValueError("reconstruction lacks " + name)
    rows = rec["timestamp_camera"].shape
    scales, valid = rec["pose_depth_scale"][:], rec["pose_depth_scale_valid"][:]
    if len(rows) != 1 or scales.shape != rows or valid.shape != rows:
        raise ValueError("runtime pose_depth_scale must hold one value per Depth row")
    if (
        scales.dtype.kind != "f"
        or valid.dtype.kind not in "biu"
        or np.any((valid != 0) & (valid != 1))
    ):
        raise ValueError("runtime pose_depth_scale must be float with a 0/1 valid mask")
    valid = valid.astype(bool)
    if not np.isfinite(scales[valid]).all() or np.any(scales[valid] <= 0):
        raise ValueError(
            "valid runtime pose_depth_scale entries must be finite and positive"
        )
    policy = runtime_scale_policy(run["pose_depth_scale"])
    scales = np.where(valid, scales.astype(np.float64), np.nan)
    if hold_previous:
        times = rec["timestamp_camera"][:]
        scales, _ = hold_previous_scale(times, scales, runtime_row_sessions(run, times))
    return scales, policy


def check_runtime_configuration(scale_cfg, policy):
    """Pose-window keys may restate, never replace, the packaged runtime policy."""
    for key in POSE_SCALE_KEYS:
        if key in scale_cfg and scale_cfg[key] != policy[key]:
            raise ValueError(
                "scale.{} differs from the run's runtime policy".format(key)
            )


def runtime_scale_history(run):
    """Return the run's /pose_depth_scale records as scale-history rows."""
    if "pose_depth_scale" not in run:
        raise ValueError("run has no packaged runtime pose_depth_scale")
    group = run["pose_depth_scale"]
    if "decision_names" not in group.attrs:
        raise ValueError("runtime pose_depth_scale lacks decision_names")
    names = _text(group.attrs["decision_names"]).split(",")
    columns = {}
    for name in RUNTIME_HISTORY_COLUMNS:
        if name not in group:
            raise ValueError("runtime pose_depth_scale lacks " + name)
        columns[name] = group[name][:]
    count = len(columns["timestamp_camera"])
    if any(values.shape != (count,) for values in columns.values()):
        raise ValueError("runtime pose_depth_scale columns must have equal lengths")
    decisions = columns["decision"]
    if (
        decisions.dtype.kind not in "iu"
        or np.any(decisions < 0)
        or np.any(decisions >= len(names))
    ):
        raise ValueError("runtime pose_depth_scale has an unknown decision code")
    history = []
    for index in range(count):
        row = {"record_index": index}
        for name, values in columns.items():
            value = values[index]
            if name == "decision":
                row[name] = names[int(value)]
            elif values.dtype.kind == "f":
                # NaN marks a value the estimator did not have.
                row[name] = None if math.isnan(value) else float(value)
            else:
                row[name] = int(value)
        history.append(row)
    return history


def materialize(rays, depth, scale, pose):
    return ((rays * (scale * depth)[:, None]) @ pose[:3, :3].T + pose[:3, 3]).astype(
        np.float32
    )


def validate_pose_sidecar(poses, *, rotation_atol=0.002):
    """Validate one continuous camera-pose session without changing its values.

    This is an opt-in input boundary for visualization.
    ``T_vio`` and ``T_hs`` must already be camera-to-world rigid transforms;
    this function neither inverts extrinsics nor registers or repairs poses.
    The default rotation tolerance matches the HS pose extractor.
    """
    required = ("timestamps_camera", "model_indices", "T_vio", "T_hs")
    for name in required:
        if name not in poses:
            raise ValueError("Pose sidecar is missing " + name)
    if not np.isfinite(rotation_atol) or rotation_atol <= 0:
        raise ValueError("rotation_atol must be finite and positive")

    times = np.asarray(poses["timestamps_camera"])
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all():
        raise ValueError("timestamps_camera must contain at least two finite times")
    if np.any(np.diff(times) <= 0):
        raise ValueError("timestamps_camera must be strictly increasing")
    count = len(times)
    indices = np.asarray(poses["model_indices"])
    if indices.shape != (count,) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("model_indices must be an integer vector matching timestamps")
    if np.any(indices < 0) or np.any(np.diff(indices) != 1):
        raise ValueError("model_indices must be nonnegative consecutive predictions")

    if "timestamps_imu" in poses:
        imu_times = np.asarray(poses["timestamps_imu"])
        if imu_times.shape != (count,) or not np.isfinite(imu_times).all():
            raise ValueError(
                "timestamps_imu must be finite and match camera timestamps"
            )

    for name in ("T_vio", "T_hs"):
        transforms = np.asarray(poses[name])
        if transforms.shape != (count, 4, 4) or not np.isfinite(transforms).all():
            raise ValueError(name + " must contain finite Nx4x4 transforms")
        if not np.allclose(
            transforms[:, 3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-10, rtol=0
        ):
            raise ValueError(name + " has invalid homogeneous rows")
        rotations = transforms[:, :3, :3]
        if not np.allclose(
            rotations.transpose(0, 2, 1) @ rotations,
            np.eye(3),
            atol=rotation_atol,
            rtol=0,
        ) or not np.allclose(np.linalg.det(rotations), 1.0, atol=rotation_atol, rtol=0):
            raise ValueError(name + " must contain proper rigid rotations")

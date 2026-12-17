"""Metric camera-frame glyphs for already posed VIStream camera-to-world states.

Camera coordinates are x-right, y-down, z-forward. A frustum's four corners
are on camera z = camera_size_m and match the outer pixel borders. Its top
chevron has bases at one-quarter and three-quarters of the top edge, with an
apex 15% of the frustum's full height farther toward camera -Y. The chevron
therefore identifies camera up even in a tilted or upside-down display view.

All geometry is transformed by the supplied camera pose once. Reconstruction
or model scale never enters this module; camera_size_m is only a glyph size.
Optional frustum colors encode acquisition time over the entire available
camera timestamp range, independently of display stride. XYZ axis colors
always retain their red/green/blue orientation meaning.
"""

from collections.abc import Mapping

import numpy as np


DEFAULTS = {
    "camera_style": "frustum",
    "camera_stride": 20,
    "camera_size_m": 0.5,
    "camera_color": "#d62728",
    "camera_color_source": "fixed",
    "camera_time_cmap": "turbo",
    "camera_linewidth": 0.8,
    "camera_alpha": 0.95,
}

AXIS_COLORS = ("#ff0000", "#00ff00", "#0000ff")


def validate_settings(rendering):
    """Validate camera keys in a larger rendering mapping; return effective keys."""
    from matplotlib.colors import is_color_like
    from matplotlib import colormaps

    if not isinstance(rendering, Mapping):
        raise ValueError("rendering must be a mapping")
    settings = {key: rendering.get(key, value) for key, value in DEFAULTS.items()}
    if settings["camera_style"] not in ("none", "axes", "frustum", "both"):
        raise ValueError("camera_style must be none, axes, frustum, or both")
    if settings["camera_color_source"] not in ("fixed", "time"):
        raise ValueError("camera_color_source must be fixed or time")
    if not isinstance(settings["camera_time_cmap"], str):
        raise ValueError("camera_time_cmap must name a Matplotlib colormap")
    try:
        colormaps[settings["camera_time_cmap"]]
    except KeyError as error:
        raise ValueError("camera_time_cmap must name a Matplotlib colormap") from error
    stride = settings["camera_stride"]
    if (
        isinstance(stride, (bool, np.bool_))
        or not isinstance(stride, (int, np.integer))
        or stride <= 0
    ):
        raise ValueError("camera_stride must be a positive integer")
    settings["camera_stride"] = int(stride)
    for key in ("camera_size_m", "camera_linewidth", "camera_alpha"):
        value = settings[key]
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
            raise ValueError(key + " must be a finite number")
        try:
            value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(key + " must be a finite number") from error
        if not np.isfinite(value):
            raise ValueError(key + " must be a finite number")
        if (key == "camera_alpha" and not 0 <= value <= 1) or (
            key != "camera_alpha" and value <= 0
        ):
            raise ValueError(
                key
                + (
                    " must lie in [0, 1]"
                    if key == "camera_alpha"
                    else " must be positive"
                )
            )
        settings[key] = value
    if not is_color_like(settings["camera_color"]):
        raise ValueError("camera_color must be a valid Matplotlib color")
    return settings


def _validate_poses(poses):
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError("poses must have finite shape (N, 4, 4)")
    if not len(poses):
        raise ValueError("camera glyphs require at least one pose")
    rotations = poses[:, :3, :3]
    if not np.allclose(poses[:, 3, :], [0, 0, 0, 1], atol=1e-8, rtol=0):
        raise ValueError("camera poses must have homogeneous bottom row [0, 0, 0, 1]")
    if not np.allclose(
        rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-7, rtol=0
    ) or not np.allclose(np.linalg.det(rotations), 1, atol=1e-7, rtol=0):
        raise ValueError("camera poses require proper rigid rotations")
    return poses


def _validate_intrinsics(intrinsics, depth_grid, count):
    grid = np.asarray(depth_grid)
    if (
        grid.shape != (2,)
        or not np.issubdtype(grid.dtype, np.integer)
        or np.any(grid <= 0)
    ):
        raise ValueError(
            "depth_grid must be [height, width] with positive integer dimensions"
        )
    matrices = np.asarray(intrinsics, dtype=np.float64)
    if matrices.shape == (3, 3):
        matrices = np.broadcast_to(matrices, (count, 3, 3))
    if matrices.shape != (count, 3, 3) or not np.isfinite(matrices).all():
        raise ValueError("intrinsics must be finite (3, 3) or (N, 3, 3)")
    if np.any(matrices[:, 0, 0] <= 0) or np.any(matrices[:, 1, 1] <= 0):
        raise ValueError("intrinsics require positive fx and fy")
    if not np.allclose(
        matrices[:, 2, :], [0, 0, 1], atol=1e-10, rtol=0
    ) or not np.allclose(matrices[:, 1, 0], 0, atol=1e-10, rtol=0):
        raise ValueError(
            "intrinsics must be upper-triangular pinhole K with bottom row [0, 0, 1]; skew is permitted"
        )
    return matrices, int(grid[0]), int(grid[1])


def _frustum_segments(intrinsics, height, width, size):
    pixels = np.array(
        [
            [-0.5, -0.5, 1],
            [width - 0.5, -0.5, 1],
            [width - 0.5, height - 0.5, 1],
            [-0.5, height - 0.5, 1],
        ],
        dtype=np.float64,
    )
    corners = (pixels @ np.linalg.inv(intrinsics).T) * size
    origin = np.zeros(3, dtype=np.float64)
    lines = [[origin, corner] for corner in corners]
    lines.extend([[corners[index], corners[(index + 1) % 4]] for index in range(4)])
    left, right = corners[:2]
    apex = (left + right) / 2 + [0, -0.15 * height * size / intrinsics[1, 1], 0]
    lines.extend(
        [[0.75 * left + 0.25 * right, apex], [apex, 0.25 * left + 0.75 * right]]
    )
    return np.asarray(lines, dtype=np.float64)


def camera_segments(poses, intrinsics, depth_grid, rendering, timestamps=None):
    """Return world-space segments, per-segment colors, and selected pose indices.

    ``poses`` is (N,4,4) camera-to-world in meters. Intrinsics and [H,W] are
    required only for frustum/both. Style none needs no geometry inputs and
    returns shapes (0,2,3) and (0,). Index selection includes the final pose.
    Frustum time colors require finite, strictly increasing timestamps of shape
    (N,). ``camera_time_range`` is the full [first,last] range, or None when
    no time-colored frustum is requested. One camera uses the start color.
    """
    settings = validate_settings(rendering)
    empty = {
        "segments": np.empty((0, 2, 3), dtype=np.float64),
        "colors": [],
        "pose_indices": np.empty(0, dtype=np.int64),
        "camera_time_range": None,
    }
    style = settings["camera_style"]
    if style == "none":
        return empty
    poses = _validate_poses(poses)
    has_frustum = style in ("frustum", "both")
    has_axes = style in ("axes", "both")
    camera_time_range = None
    time_colors = None
    if has_frustum:
        intrinsics, height, width = _validate_intrinsics(
            intrinsics, depth_grid, len(poses)
        )
        if settings["camera_color_source"] == "time":
            from matplotlib import colormaps

            times = np.asarray(timestamps, dtype=np.float64)
            if times.shape != (len(poses),) or not np.isfinite(times).all():
                raise ValueError(
                    "time-colored frustums require finite timestamps with shape (N,)"
                )
            with np.errstate(over="ignore"):
                duration = float(times[-1] - times[0])
                increasing = np.all(np.diff(times) > 0)
            if not np.isfinite(duration) or not increasing:
                raise ValueError(
                    "camera timestamps must be strictly increasing with a finite time range"
                )
            camera_time_range = [float(times[0]), float(times[-1])]
            normalized = (times - times[0]) / duration if duration > 0 else np.zeros(1)
            time_colors = colormaps[settings["camera_time_cmap"]](normalized)[:, :3]
    selected = np.arange(0, len(poses), settings["camera_stride"], dtype=np.int64)
    if selected[-1] != len(poses) - 1:
        selected = np.append(selected, len(poses) - 1)
    world_segments, colors = [], []
    for index in selected:
        local_segments, local_colors = [], []
        if has_frustum:
            local_segments.append(
                _frustum_segments(
                    intrinsics[index], height, width, settings["camera_size_m"]
                )
            )
            color = (
                settings["camera_color"]
                if time_colors is None
                else tuple(time_colors[index])
            )
            local_colors.extend([color] * 10)
        if has_axes:
            ends = np.eye(3, dtype=np.float64) * settings["camera_size_m"]
            local_segments.append(np.stack((np.zeros((3, 3)), ends), axis=1))
            local_colors.extend(AXIS_COLORS)
        local = np.concatenate(local_segments)
        world = local @ poses[index, :3, :3].T + poses[index, :3, 3]
        if not np.isfinite(world).all():
            raise ValueError(
                "camera size/intrinsics/pose produce non-finite glyph coordinates"
            )
        world_segments.append(world)
        colors.extend(local_colors)
    return {
        "segments": np.concatenate(world_segments),
        "colors": colors,
        "pose_indices": selected,
        "camera_time_range": camera_time_range,
    }

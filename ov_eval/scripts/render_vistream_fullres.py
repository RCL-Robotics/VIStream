#!/usr/bin/env python3
"""Rasterize every saved full-resolution point with bounded working memory.

The image uses a depth buffer, not point sampling. Only the nearest surface
at each output pixel is visible, as in a normal opaque camera rendering.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from numba import njit
import yaml

from visualize_vistream_pointcloud import project_points
from preview_vistream_pointcloud import reconstruct_cameras


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


@njit(cache=True)
def splat(projected, colors, selected, image, depth, perspective, limits, near):
    """Visit every point; nearest depth wins, with stable first-point ties."""
    height, width = depth.shape
    eligible, in_view = 0, 0
    for index in range(len(projected)):
        if not selected[index]:
            continue
        eligible += 1
        x, y, z = projected[index]
        if perspective:
            if z <= near:
                continue
            x, y = limits[0] * x / z + limits[2], limits[1] * y / z + limits[3]
            distance = z
        else:
            x = (x - limits[0]) / (limits[1] - limits[0]) * width
            y = (limits[3] - y) / (limits[3] - limits[2]) * height
            distance = -z
        if not (0 <= x < width and 0 <= y < height):
            continue
        column, row = int(x), int(y)
        in_view += 1
        if distance < depth[row, column]:
            depth[row, column] = distance
            image[row, column] = colors[index]
    return eligible, in_view


def footprint(size):
    """Pixel offsets of a disc of diameter `size` pixels; size 1 is the single pixel."""
    low = -((size - 1) // 2)
    steps = np.arange(low, low + size)
    center, radius = low + (size - 1) / 2, size / 2
    dy, dx = np.meshgrid(steps, steps, indexing="ij")
    inside = (dx - center) ** 2 + (dy - center) ** 2 <= radius**2 + 1e-9
    return np.stack((dx[inside], dy[inside]), axis=1).astype(np.int64)


@njit(cache=True)
def splat_footprint(projected, colors, selected, image, depth, perspective, limits, near, offsets):
    """As splat, but each point covers the pixel offsets around its own pixel, each with its own depth test.

    A point counts as in view when its own pixel is inside the image; footprint pixels outside are clipped.
    """
    height, width = depth.shape
    eligible, in_view = 0, 0
    for index in range(len(projected)):
        if not selected[index]:
            continue
        eligible += 1
        x, y, z = projected[index]
        if perspective:
            if z <= near:
                continue
            x, y = limits[0] * x / z + limits[2], limits[1] * y / z + limits[3]
            distance = z
        else:
            x = (x - limits[0]) / (limits[1] - limits[0]) * width
            y = (limits[3] - y) / (limits[3] - limits[2]) * height
            distance = -z
        if not (0 <= x < width and 0 <= y < height):
            continue
        column, row = int(x), int(y)
        in_view += 1
        for k in range(len(offsets)):
            c, r = column + offsets[k, 0], row + offsets[k, 1]
            if 0 <= c < width and 0 <= r < height and distance < depth[r, c]:
                depth[r, c] = distance
                image[r, c] = colors[index]
    return eligible, in_view


def render(config_path, base_dir, output):
    started = time.monotonic()
    cfg = yaml.safe_load(config_path.read_text())
    if cfg.get("schema_version") != 1:
        raise ValueError("expected schema_version 1")
    source = (base_dir / cfg["manifest"]).resolve()
    record = json.loads(source.read_text())
    arrays = {}
    for name in ("xyz", "rgb", "confidence"):
        item = record["arrays"][name]
        path = source.parent / item["path"]
        if sha256(path) != item["sha256"]:
            raise ValueError("array identity mismatch: " + name)
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    points = len(arrays["xyz"])
    if arrays["xyz"].shape != (points, 3) or arrays["rgb"].shape != (points, 3):
        raise ValueError("expected paired XYZ/RGB arrays")
    if arrays["confidence"].shape != (points,):
        raise ValueError("confidence shape mismatch")
    if arrays["xyz"].dtype != np.float32 or arrays["rgb"].dtype != np.uint8:
        raise ValueError("expected float32 XYZ and uint8 RGB")
    mask = None
    if cfg.get("keep_mask"):
        mask_path = base_dir / cfg["keep_mask"]["path"]
        if sha256(mask_path) != cfg["keep_mask"]["sha256"]:
            raise ValueError("mask identity mismatch")
        mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
        if mask.dtype != np.bool_ or mask.shape != (points,):
            raise ValueError("mask must be a Boolean array matching the full cloud")
    camera_path = base_dir / cfg["camera_record"]
    camera_record = json.loads(camera_path.read_text())
    cameras, _, _ = reconstruct_cameras(camera_record)
    settings = cfg["rendering"]
    width, height = settings["width"], settings["height"]
    if any(type(v) is not int or v <= 0 for v in (width, height)):
        raise ValueError("image dimensions must be positive integers")
    point_size = settings.get("point_size_px", 1)
    if type(point_size) is not int or point_size <= 0:
        raise ValueError("point_size_px must be a positive integer")
    offsets = footprint(point_size)
    chunk_size = cfg.get("chunk_points", 1000000)
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_points must be positive")
    mode = settings["projection"]
    camera_index = settings.get("camera_index")
    if mode == "perspective":
        pose = np.asarray(camera_record["T_G_C"][camera_index])
        intrinsics = np.asarray(camera_record["intrinsics"][camera_index])
        grid_height, grid_width = camera_record["depth_grid"]
        limits = np.array(
            [
                intrinsics[0, 0] * width / grid_width,
                intrinsics[1, 1] * height / grid_height,
                (intrinsics[0, 2] + 0.5) * width / grid_width,
                (intrinsics[1, 2] + 0.5) * height / grid_height,
            ]
        )
        if abs(intrinsics[0, 1]) > 1e-10:
            raise ValueError("perspective raster currently requires zero skew")

        def project(xyz):
            return (xyz.astype(np.float64) - pose[:3, 3]) @ pose[:3, :3]

    elif mode == "orthographic":

        def project(xyz):
            return project_points(
                xyz, settings["azimuth_deg"], settings["elevation_deg"]
            )

        if settings.get("limits") is not None:
            # Explicit view: projected metres [xmin, xmax, ymin, ymax], as printed in a previous render record.
            limits = np.asarray(settings["limits"], dtype=np.float64)
            if limits.shape != (4,) or limits[1] <= limits[0] or limits[3] <= limits[2]:
                raise ValueError("limits must be [xmin, xmax, ymin, ymax] with positive extents")
            if abs((limits[1] - limits[0]) / (limits[3] - limits[2]) * height / width - 1) > 1e-3:
                raise ValueError("limits aspect must match the raster aspect")
            # Printed limits are rounded; keep x and the y centre, and make the y extent match the raster exactly.
            half = (limits[1] - limits[0]) * height / width / 2
            middle = (limits[2] + limits[3]) / 2
            limits[2], limits[3] = middle - half, middle + half
        else:
            # Fit exact full-cloud bounds, including points later hidden by filtering.
            lower, upper = np.full(2, np.inf), np.full(2, -np.inf)
            for offset in range(0, points, chunk_size):
                projected = project(arrays["xyz"][offset : offset + chunk_size])
                lower = np.minimum(lower, projected[:, :2].min(axis=0))
                upper = np.maximum(upper, projected[:, :2].max(axis=0))
            if settings.get("show_cameras", True):
                projected = project(cameras["segments"].reshape(-1, 3))
                lower = np.minimum(lower, projected[:, :2].min(axis=0))
                upper = np.maximum(upper, projected[:, :2].max(axis=0))
            center, span = (lower + upper) / 2, np.maximum(upper - lower, 1e-6) * 1.05
            span = np.array(
                [
                    max(span[0], span[1] * width / height),
                    max(span[1], span[0] * height / width),
                ]
            )
            limits = np.array(
                [
                    center[0] - span[0] / 2,
                    center[0] + span[0] / 2,
                    center[1] - span[1] / 2,
                    center[1] + span[1] / 2,
                ]
            )
    else:
        raise ValueError("projection must be orthographic or perspective")
    cut = settings.get("clip_halfspace")
    if cut is not None:
        # Section cut in world coordinates: keep points with normal . p <= max (e.g. to drop a wall that hides the scene).
        cut_normal = np.asarray(cut["normal"], dtype=np.float64)
        cut_max = float(cut["max"])
        if cut_normal.shape != (3,) or not np.isfinite(cut_normal).all() or np.linalg.norm(cut_normal) < 1e-9:
            raise ValueError("clip_halfspace.normal must be a nonzero 3-vector")
        cut_normal = cut_normal / np.linalg.norm(cut_normal)
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    depth = np.full((height, width), np.inf)
    selected_count = projected_count = 0
    threshold = cfg.get("confidence_min")
    for offset in range(0, points, chunk_size):
        end = min(offset + chunk_size, points)
        selected = np.ones(end - offset, dtype=bool)
        if threshold is not None:
            selected &= arrays["confidence"][offset:end] > threshold
        if mask is not None:
            selected &= mask[offset:end]
        chunk_xyz = arrays["xyz"][offset:end]
        if cut is not None:
            selected &= chunk_xyz.astype(np.float64) @ cut_normal <= cut_max
        args = (
            project(chunk_xyz),
            arrays["rgb"][offset:end],
            selected,
            image,
            depth,
            mode == "perspective",
            limits,
            settings.get("near_m", 0.05),
        )
        eligible, visible = (
            splat(*args) if point_size == 1 else splat_footprint(*args, offsets)
        )
        selected_count += eligible
        projected_count += visible
        if offset // chunk_size % 25 == 0:
            print(f"Rasterized {end:,} / {points:,} points", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    basename = settings["basename"]
    png, manifest = output / (basename + ".png"), output / (basename + ".json")
    if png.exists() or manifest.exists():
        raise FileExistsError("choose a new output basename")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib import colors, cm

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        show_cameras = mode == "orthographic" and settings.get("show_cameras", True)
        show_colorbar = show_cameras and settings.get("show_colorbar", True)
        dpi = settings.get("dpi", 240)
        canvas_width = width + 32 + (320 if show_colorbar else 32)
        canvas_height = height + 132
        fig = plt.figure(figsize=(canvas_width / dpi, canvas_height / dpi), dpi=dpi)
        ax = fig.add_axes(
            [
                32 / canvas_width,
                32 / canvas_height,
                width / canvas_width,
                height / canvas_height,
            ]
        )
        extent = limits if mode == "orthographic" else [0, width, height, 0]
        transparent = settings.get("transparent_background", False)
        if transparent:
            # Pixels that no point reached become fully transparent instead of white.
            alpha = np.where(np.isfinite(depth), 255, 0).astype(np.uint8)
            ax.imshow(np.dstack((image, alpha)), extent=extent, interpolation="nearest")
        else:
            ax.imshow(image, extent=extent, interpolation="nearest")
        if show_cameras:
            lines = project(cameras["segments"])[..., :2]
            ax.add_collection(
                LineCollection(
                    lines, colors=cameras["colors"], linewidths=0.5, zorder=4
                )
            )
        if show_colorbar:
            start, end = cameras["camera_time_range"]
            bar = cm.ScalarMappable(
                norm=colors.Normalize(0, end - start), cmap=camera_record["time_cmap"]
            )
            color_axis = fig.add_axes(
                [
                    (width + 72) / canvas_width,
                    (32 + height * 0.225) / canvas_height,
                    22 / canvas_width,
                    height * 0.55 / canvas_height,
                ]
            )
            fig.colorbar(bar, cax=color_axis, label="Camera time (s)")
        if mode == "orthographic" and settings.get("limits") is not None:
            ax.set_xlim(limits[0], limits[1])
            ax.set_ylim(limits[2], limits[3])
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(settings["title"])
        fig.canvas.draw()
        image_extent = ax.get_window_extent()
        np.testing.assert_allclose(
            [image_extent.width, image_extent.height],
            [width, height],
            atol=1e-7,
            rtol=0,
        )
        if transparent:
            fig.savefig(png, dpi=dpi, transparent=True)
        else:
            fig.savefig(png, dpi=dpi, facecolor="white")
        plt.close(fig)
    result = {
        "schema_name": "vistream.fullres-raster",
        "schema_version": 1,
        "config_sha256": sha256(config_path),
        "source_manifest_sha256": sha256(source),
        "generator_sha256": sha256(Path(__file__)),
        "camera_record_sha256": sha256(camera_path),
        "input_points": points,
        "processed_points": points,
        "selected_points": selected_count,
        "points_projected_inside_image": projected_count,
        "occupied_image_pixels": int(np.isfinite(depth).sum()),
        "input_subsampling": False,
        "raster_size_px": [width, height],
        "figure_size_px": [canvas_width, canvas_height],
        "raster_pixel_dimensions_preserved": True,
        "rasterization": "opaque nearest point per raster pixel; stable first-point ties; all input points processed"
        + ("" if point_size == 1 else f"; each point drawn as a {point_size}-pixel disc, depth-tested per pixel"),
        "rendering": settings,
        "limits": limits.tolist(),
        "png_sha256": sha256(png),
        "elapsed_s": time.monotonic() - started,
    }
    manifest.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    render(args.config, args.base_dir, args.output_dir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Serve an image-based interactive view of every retained full-resolution point.

Geometry stays on the server. A fused projection/z-buffer loop visits all
retained points per uncached view; no geometric or frame sampling is used.
"""

import argparse
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import time

from aiohttp import web
import numpy as np
from numba import njit
from PIL import Image, ImageDraw
import yaml

from render_vistream_fullres import sha256
from preview_vistream_pointcloud import reconstruct_cameras, line_colors


def orbit_basis(azimuth, elevation):
    a, e = np.deg2rad([azimuth, elevation])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])
    return np.column_stack((right, up, np.cross(right, up)))


@njit(cache=True, nogil=True)
def projected_bounds(xyz, basis):
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    for i in range(len(xyz)):
        for j in range(3):
            value = xyz[i, 0] * basis[0, j] + xyz[i, 1] * basis[1, j] + xyz[i, 2] * basis[2, j]
            lower[j] = min(lower[j], value)
            upper[j] = max(upper[j], value)
    return lower, upper


@njit(cache=True, nogil=True)
def rasterize(xyz, rgb, basis, origin, perspective, limits, near, size, image, depth):
    """Project ALL retained points; nearest depth wins, first point wins ties."""
    height, width = depth.shape
    in_view = 0
    for i in range(len(xyz)):
        x0, y0, z0 = xyz[i, 0] - origin[0], xyz[i, 1] - origin[1], xyz[i, 2] - origin[2]
        x = x0 * basis[0, 0] + y0 * basis[1, 0] + z0 * basis[2, 0]
        y = x0 * basis[0, 1] + y0 * basis[1, 1] + z0 * basis[2, 1]
        z = x0 * basis[0, 2] + y0 * basis[1, 2] + z0 * basis[2, 2]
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
        # Screen-space splats affect appearance, never point selection.
        lo = -(size // 2)
        for dy in range(lo, lo + size):
            yy = row + dy
            if yy < 0 or yy >= height:
                continue
            for dx in range(lo, lo + size):
                xx = column + dx
                if 0 <= xx < width and distance < depth[yy, xx]:
                    depth[yy, xx] = distance
                    image[yy, xx, 0] = rgb[i, 0]
                    image[yy, xx, 1] = rgb[i, 1]
                    image[yy, xx, 2] = rgb[i, 2]
    return len(xyz), in_view


def validate_view(payload, defaults, camera_count, max_width=1600, max_height=1200):
    if not isinstance(payload, dict):
        raise ValueError("view must be a JSON object")
    unknown = set(payload) - set(defaults) - {"width", "height"}
    if unknown:
        raise ValueError("unknown view fields")
    view = dict(defaults, **payload)
    if view["mode"] not in ("orbit", "camera"):
        raise ValueError("mode must be orbit or camera")
    for key, low, high in (("azimuth", -100000, 100000), ("elevation", -89.9, 89.9),
                           ("zoom", 0.15, 12), ("pan_x", -2, 2), ("pan_y", -2, 2)):
        value = view[key]
        if type(value) not in (float, int) or not low <= value <= high or not math.isfinite(value):
            raise ValueError("invalid " + key)
        view[key] = float(value)
    for key, low, high in (("width", 160, max_width), ("height", 120, max_height),
                           ("point_size", 1, 3), ("camera_index", 0, camera_count - 1)):
        if type(view.get(key)) is not int or not low <= view[key] <= high:
            raise ValueError("invalid " + key)
    if type(view["show_cameras"]) is not bool:
        raise ValueError("show_cameras must be Boolean")
    return view


def scale_metadata(manifest):
    """Return (fixed_scale, None), or (None, summary) for a per-frame export."""
    def positive(value):
        return type(value) in (float, int) and math.isfinite(value) and value > 0

    fixed, summary = manifest.get("fixed_scale"), manifest.get("display_scale")
    if fixed is not None:
        if not positive(fixed):
            raise ValueError("fixed_scale must be finite and positive")
        if summary is not None:
            raise ValueError("fixed-scale manifest must not declare display_scale")
        return fixed, None
    # Per-frame XYZ keep each Depth frame's own scale (frames.json native_scale).
    if (not isinstance(summary, dict) or summary.get("mode") != "per_frame"
            or summary.get("source") not in ("runtime", "poses") or summary.get("frame_field") != "native_scale"):
        raise ValueError("per-frame manifest requires a per_frame display_scale")
    values = [summary.get(key) for key in ("min", "median", "max")]
    if not all(positive(value) for value in values) or not values[0] <= values[1] <= values[2]:
        raise ValueError("invalid per-frame display_scale range")
    return None, {key: summary[key] for key in ("mode", "source", "frame_field", "min", "median", "max")}


class Scene:
    def __init__(self, config, base_dir, figures_dir):
        self.config = config
        def checked(item, base=base_dir):
            path = base / item["path"]
            if sha256(path) != item["sha256"]:
                raise ValueError("input checksum mismatch: " + str(path))
            return path

        for key in ("scale_label", "subtitle"):
            if key in config and (type(config[key]) is not str or not config[key].strip()):
                raise ValueError(key + " must be a non-empty string")
        source = checked(config["manifest"])
        manifest = json.loads(source.read_text())
        if (manifest.get("schema_name"), manifest.get("schema_version")) != ("vistream.fullres-pointcloud", 1):
            raise ValueError("expected full-resolution cloud manifest v1")
        fixed_scale, display_scale = scale_metadata(manifest)
        # The page's static subtitle names a unified scale; per-frame scenes must replace it.
        if display_scale is not None and "subtitle" not in config:
            raise ValueError("per-frame scene requires a subtitle")
        arrays = {}
        for name in ("xyz", "rgb"):
            path = checked(manifest["arrays"][name], source.parent)
            arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        mask = np.load(checked(config["keep_mask"]), mmap_mode="r", allow_pickle=False)
        n = manifest["points"]
        if arrays["xyz"].shape != (n, 3) or arrays["xyz"].dtype != np.float32:
            raise ValueError("XYZ shape/type mismatch")
        if arrays["rgb"].shape != (n, 3) or arrays["rgb"].dtype != np.uint8:
            raise ValueError("RGB shape/type mismatch")
        if mask.shape != (n,) or mask.dtype != np.bool_:
            raise ValueError("mask shape/type mismatch")
        selected = int(np.count_nonzero(mask))
        if selected != config["expected_selected_points"]:
            raise ValueError("retained point count mismatch")
        camera_record = json.loads(checked(config["camera_record"]).read_text())
        overlay, _, _ = reconstruct_cameras(camera_record)
        self.segments = overlay["segments"]
        self.segment_colors = line_colors(overlay["colors"])[:, 0]
        self.poses = np.asarray(camera_record["T_G_C"], dtype=np.float64)
        self.intrinsics = np.asarray(camera_record["intrinsics"], dtype=np.float64)
        if np.any(np.abs(self.intrinsics[:, 0, 1]) > 1e-10):
            raise ValueError("camera projection requires zero skew")
        self.grid_height, self.grid_width = camera_record["depth_grid"]
        self.defaults = config["default_view"]
        basis = orbit_basis(self.defaults["azimuth"], self.defaults["elevation"])
        lower, upper = projected_bounds(arrays["xyz"], basis)
        camera_projected = self.segments.reshape(-1, 3) @ basis
        lower = np.minimum(lower, camera_projected.min(axis=0))
        upper = np.maximum(upper, camera_projected.max(axis=0))
        self.center = ((lower + upper) / 2) @ basis.T
        self.span = np.maximum(upper[:2] - lower[:2], 1e-6) * 1.05
        # Compact exactly the keep-mask survivors, preserving source order/RGB.
        # No rescaling, point cap, voxelization, or random subset is applied.
        self.xyz = np.empty((selected, 3), dtype=np.float32)
        self.rgb = np.empty((selected, 3), dtype=np.uint8)
        cursor = 0
        for begin in range(0, n, 1000000):
            end = min(begin + 1000000, n)
            local = mask[begin:end]
            count = int(np.count_nonzero(local))
            values = arrays["xyz"][begin:end][local]
            if not np.isfinite(values).all():
                raise ValueError("nonfinite retained geometry")
            self.xyz[cursor:cursor + count] = values
            self.rgb[cursor:cursor + count] = arrays["rgb"][begin:end][local]
            cursor += count
        assert cursor == selected
        self.xyz.flags.writeable = self.rgb.flags.writeable = False
        self.figures = {key: checked(item, figures_dir) for key, item in config["static_figures"].items()}
        identity = hashlib.sha256((config["manifest"]["sha256"] + config["keep_mask"]["sha256"] + config["camera_record"]["sha256"]).encode()).hexdigest()[:16]
        self.metadata = dict(
            scene_id=identity, title=config["title"], selected_points=selected,
            source_points=n, depth_frames=manifest["depth_frames"], fixed_scale=fixed_scale,
            filter_label=config["filter_label"], camera_times=(np.asarray(camera_record["timestamps_camera"]) - camera_record["time_color_origin_camera_s"]).tolist(),
            default_view=self.defaults, static_figures={key: f"/figures/{key}.png" for key in self.figures},
            sampling="none", rendering="server-side opaque z-buffer; every retained point visited",
            mask_sha256=config["keep_mask"]["sha256"],
        )
        # Added only when present, so fixed-scale scene metadata keeps its original keys.
        if display_scale is not None:
            self.metadata["display_scale"] = display_scale
        for key in ("scale_label", "subtitle"):
            if key in config:
                self.metadata[key] = config[key]
        self.cache = OrderedDict()
        # Compile before opening the listener.
        rasterize(self.xyz[:1], self.rgb[:1], basis, self.center, False,
                  np.array([-1., 1., -1., 1.]), 0.05, 1,
                  np.zeros((2, 2, 3), dtype=np.uint8), np.full((2, 2), np.inf))

    def render(self, view):
        key = json.dumps(view, sort_keys=True)
        if key in self.cache:
            self.cache.move_to_end(key)
            png, stats = self.cache[key]
            return png, dict(stats, cache_hit=True, seconds=0.0)
        started = time.monotonic()
        w, h = view["width"], view["height"]
        perspective = view["mode"] == "camera"
        if perspective:
            index = view["camera_index"]
            basis, origin = self.poses[index, :3, :3], self.poses[index, :3, 3]
            intr = self.intrinsics[index]
            # Same focal scale on both axes: fit the full source image, no distortion.
            scale = min(w / self.grid_width, h / self.grid_height) * view["zoom"]
            limits = np.array([intr[0, 0] * scale, intr[1, 1] * scale,
                (intr[0, 2] + .5 - self.grid_width / 2) * scale + w * (.5 + view["pan_x"]),
                (intr[1, 2] + .5 - self.grid_height / 2) * scale + h * (.5 + view["pan_y"])])
        else:
            basis, origin = orbit_basis(view["azimuth"], view["elevation"]), self.center
            sx = max(self.span[0], self.span[1] * w / h) / view["zoom"]
            sy = sx * h / w
            cx, cy = -view["pan_x"] * sx, view["pan_y"] * sy
            limits = np.array([cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2])
        pixels = np.full((h, w, 3), 255, dtype=np.uint8)
        depth = np.full((h, w), np.inf)
        visited, in_view = rasterize(self.xyz, self.rgb, basis, origin, perspective,
                                     limits, self.config["near_m"], view["point_size"], pixels, depth)
        image = Image.fromarray(pixels)
        if view["show_cameras"]:
            draw = ImageDraw.Draw(image)
            projected = (self.segments - origin) @ basis
            for segment, color in zip(projected, self.segment_colors):
                if perspective:
                    if np.any(segment[:, 2] <= self.config["near_m"]):
                        continue
                    points = segment[:, :2] / segment[:, 2, None] * limits[:2] + limits[2:]
                else:
                    points = np.column_stack(((segment[:, 0] - limits[0]) / (limits[1] - limits[0]) * w,
                                               (limits[3] - segment[:, 1]) / (limits[3] - limits[2]) * h))
                # PIL clips lines at image boundaries; avoid very large perspective coordinates.
                if np.abs(points).max() < 1000000:
                    draw.line([tuple(point) for point in points], fill=tuple(int(c) for c in color), width=1)
        output = io.BytesIO()
        image.save(output, format="PNG", compress_level=3)
        stats = dict(seconds=time.monotonic() - started, visited_points=visited,
                     projected_points=in_view, occupied_pixels=int(np.isfinite(depth).sum()), cache_hit=False)
        result = output.getvalue(), stats
        self.cache[key] = result
        while len(self.cache) > self.config["cache_views"]:
            self.cache.popitem(last=False)
        print(json.dumps(dict(view=view, **stats)), flush=True)
        return result


def make_app(scene):
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fullres-render")
    pending = 0
    async def index(request):
        return web.FileResponse(Path(__file__).with_name("vistream_fullres_preview.html"), headers={"Cache-Control": "no-store"})

    async def metadata(request):
        return web.json_response(scene.metadata, headers={"Cache-Control": "no-store"})

    async def render(request):
        nonlocal pending
        try:
            payload = await request.json()
            view = validate_view(payload, scene.defaults, len(scene.poses),
                                 scene.config["max_width"], scene.config["max_height"])
        except (ValueError, TypeError):
            return web.json_response({"error": "invalid view or image size"}, status=400)
        if pending >= 2:
            return web.json_response({"error": "the server is rendering another view; retry shortly"}, status=429, headers={"Retry-After": "2"})
        pending += 1
        try:
            png, stats = await asyncio.get_running_loop().run_in_executor(executor, scene.render, view)
            return web.Response(body=png, content_type="image/png", headers={
                "Cache-Control": "no-store", "X-Scene-Id": scene.metadata["scene_id"],
                "X-Selected-Points": str(scene.metadata["selected_points"]),
                "X-Visited-Points": str(stats["visited_points"]),
                "X-Render-Seconds": f"{stats['seconds']:.4f}",
                "X-Cache-Hit": str(stats["cache_hit"]).lower()})
        finally:
            pending -= 1

    async def figure(request):
        path = scene.figures.get(request.match_info["name"])
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def health(request):
        return web.json_response({"ready": True, "scene_id": scene.metadata["scene_id"], "selected_points": len(scene.xyz)})

    async def favicon(request):
        return web.Response(status=204)

    async def cleanup(app):
        executor.shutdown(wait=True, cancel_futures=True)

    app = web.Application(client_max_size=4096)
    app.add_routes([web.get("/", index), web.get("/api/scene", metadata),
                    web.post("/api/render", render), web.get("/figures/{name}.png", figure),
                    web.get("/health", health), web.get("/favicon.ico", favicon)])
    app.on_cleanup.append(cleanup)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, help="override profile port for isolated validation")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("expected config schema_version 1")
    started = time.monotonic()
    scene = Scene(config, args.base_dir, args.figures_dir)
    print(json.dumps(dict(event="ready", load_seconds=time.monotonic() - started, **scene.metadata)), flush=True)
    web.run_app(make_app(scene), host="127.0.0.1", port=args.port or config["port"], access_log=None)


if __name__ == "__main__":
    main()

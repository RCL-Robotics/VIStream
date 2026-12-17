"""Steps 2 and 3 of the offline refinement on a synthetic room: per-frame scale corrections, multi-view fusion."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import vistream_offline as offline

HAVE_TORCH = importlib.util.find_spec("torch") is not None
if HAVE_TORCH:
    import vistream_depth_agreement as agreement

HEIGHT, WIDTH, FOCAL = 40, 56, 30.0
K = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1.0]])
# A box room, as (normal, offset) of the planes n.x = offset: back and front walls, floor, ceiling, two side walls.
ROOM = [((0, 0, 1.0), 4.0), ((0, 0, 1.0), -4.0), ((0, 1.0, 0), 1.2), ((0, 1.0, 0), -1.5), ((1.0, 0, 0), 3.0), ((1.0, 0, 0), -3.0)]


def pose(position, yaw=0.0):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec([0, yaw, 0]).as_matrix()
    out[:3, 3] = position
    return out


def render(T, shift=(0, 0, 0)):
    """Depth (camera z) of every pixel of a camera inside the room; shift moves the room."""
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH]
    rays = np.stack([(u - K[0, 2]) / FOCAL, (v - K[1, 2]) / FOCAL, np.ones(u.shape)], -1).reshape(-1, 3)
    world, origin = rays @ T[:3, :3].T, T[:3, 3] - np.asarray(shift, float)
    depth = np.full(len(rays), np.inf)
    for normal, offset in ROOM:
        along = world @ np.asarray(normal)
        with np.errstate(divide="ignore", invalid="ignore"):
            hit = (offset - origin @ np.asarray(normal)) / along
        depth = np.where((hit > 0) & (hit < depth), hit, depth)
    return rays, depth


def asset(directory, name, array=None, text=None):
    path = Path(directory) / name
    if array is not None:
        np.save(path, array)
    else:
        path.write_text(text)
    return dict(path=name, sha256=offline.sha256(path), bytes=path.stat().st_size)


def write_export(directory, poses, errors, shifts=None, times=None):
    """One frame per pose, every pixel exported; frame k's depth is errors[k] times the true one."""
    directory.mkdir()
    cloud, frames, start = [], [], 0
    for k, T in enumerate(poses):
        rays, depth = render(T, (0, 0, 0) if shifts is None else shifts[k])
        cloud.append((rays * (depth * errors[k])[:, None]) @ T[:3, :3].T + T[:3, 3])
        frames.append(dict(frame_index=k, start=start, count=len(rays), native_scale=1.0,
                           timestamp_camera=(0.2 * k if times is None else times[k]), T_G_C=T.tolist(), intrinsics=K.tolist()))
        start += len(rays)
    xyz = np.concatenate(cloud).astype(np.float32)
    manifest = dict(
        schema_name="vistream.fullres-pointcloud", points=len(xyz), geometry=dict(depth_grid=[HEIGHT, WIDTH]),
        arrays=dict(
            xyz=asset(directory, "xyz.npy", xyz),
            rgb=asset(directory, "rgb.npy", np.zeros((len(xyz), 3), np.uint8)),
            confidence=asset(directory, "confidence.npy", np.ones(len(xyz), np.float32)),
            pixel_indices=asset(directory, "pixel_indices.npy", np.tile(np.arange(HEIGHT * WIDTH, dtype="<u4"), len(poses))),
        ),
        frames=asset(directory, "frames.json", text=json.dumps(frames)),
        display_scale=dict(mode="per_frame", frame_field="native_scale", min=1.0, median=1.0, max=1.0),
    )
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return xyz


def surface_error(xyz):
    """Distance of every point from the room's nearest surface."""
    return np.min([np.abs(xyz.astype(np.float64) @ np.asarray(normal) - offset) for normal, offset in ROOM], axis=0)


@unittest.skipUnless(HAVE_TORCH, "PyTorch is not installed in this interpreter")
class AgreementTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.poses = [pose([-1.0 + 0.25 * k, 0, -0.5 + 0.1 * (k % 3)], 0.1 * (-1) ** k) for k in range(9)]
        # the test images are coarse (two degrees per pixel), so slanted surfaces would count as depth edges
        self.parameters = dict(offline.DEFAULTS, scale_pixel_stride=1, scale_samples=600, scale_gaps=(1, 2, 3, 4),
                               scale_max_depth_m=0.0, scale_confidence_percentile=0.0, scale_edge_rel=0.15,
                               fusion_overlap_stride=1, fusion_normal_step=1, fusion_max_depth_m=0.0,
                               fusion_gaps=(1, 2, 3, 4), fusion_edge_rel=0.15)
        self.quiet = lambda *_: None

    def fuse(self, export_dir, poses, keep=None, **settings):
        """Fuse an export at its own poses and scales and write the result as the offline module does."""
        export = offline.Export(export_dir, keep)
        fused = agreement.fuse(export, export.T, np.ones(len(export)), dict(self.parameters, **settings), self.quiet, "cpu")
        np.savez(self.tmp / "identity.npz", frame_index=np.arange(len(poses)), timestamp_camera=export.time,
                 T_old=export.T, T_new=export.T, sigma=np.ones(len(export)))
        offline.apply(export_dir, self.tmp / "identity.npz", self.tmp / "fused", fused)
        return fused, np.load(self.tmp / "fused" / "xyz.npy"), np.load(self.tmp / "fused" / "offline" / "keep.npy")

    def tearDown(self):
        self._tmp.cleanup()

    def test_frame_scales_undo_per_frame_scale_errors_and_keep_the_common_level(self):
        errors = np.exp(0.03 * np.array([1, -1, 0.5, -0.5, 1, -1, 0, 0.5, -0.5]))
        write_export(self.tmp / "export", self.poses, errors)
        export = offline.Export(self.tmp / "export")
        sigma, record = agreement.frame_scales(export, export.T, self.parameters, log=self.quiet, device="cpu")
        self.assertGreater(record["pairs"], 8)
        self.assertAlmostEqual(float(np.log(sigma).mean()), 0.0, places=9)
        np.testing.assert_allclose(sigma * errors, 1.0, atol=0.006)
        # frames that already agree are left alone
        (self.tmp / "exact").mkdir()
        write_export(self.tmp / "exact" / "export", self.poses, np.ones(9))
        exact = offline.Export(self.tmp / "exact" / "export")
        sigma, _ = agreement.frame_scales(exact, exact.T, self.parameters, log=self.quiet, device="cpu")
        np.testing.assert_allclose(sigma, 1.0, atol=1e-3)

    def test_a_common_scale_error_is_not_observable_and_stays(self):
        write_export(self.tmp / "export", self.poses[:1] * 4, np.full(4, 1.05))     # one place, every frame 5 % too large
        export = offline.Export(self.tmp / "export")
        sigma, _ = agreement.frame_scales(export, export.T, self.parameters, log=self.quiet, device="cpu")
        np.testing.assert_allclose(sigma, 1.0, atol=1e-6)

    def test_the_scale_corrections_are_applied_about_the_camera_centres(self):
        errors = np.exp(0.03 * np.array([1, -1, 0.5, -0.5, 1, -1, 0, 0.5, -0.5]))
        xyz = write_export(self.tmp / "export", self.poses, errors)
        export = offline.Export(self.tmp / "export")
        sigma, _ = agreement.frame_scales(export, export.T, self.parameters, log=self.quiet, device="cpu")
        np.savez(self.tmp / "c.npz", frame_index=np.arange(9), timestamp_camera=export.time, T_old=export.T,
                 T_new=export.T, sigma=sigma)
        offline.apply(self.tmp / "export", self.tmp / "c.npz", self.tmp / "refined")
        refined = np.load(self.tmp / "refined" / "xyz.npy")
        self.assertLess(surface_error(refined).max(), 0.3 * surface_error(xyz).max())
        # fusion reads the depths with these corrections, so it sees the frames agree
        fused = agreement.fuse(export, export.T, sigma, self.parameters, self.quiet, "cpu")
        self.assertLess(fused.record["moved_m"]["median"], 0.01)
        raw = agreement.fuse(export, export.T, np.ones(9), self.parameters, self.quiet, "cpu")
        self.assertGreater(raw.record["moved_m"]["median"], 2 * fused.record["moved_m"]["median"])

    def test_fusion_puts_the_copies_of_a_wall_on_one_sheet(self):
        errors = 1.0 + 0.01 * np.array([1, -1, 1, -1, 1, -1, 1, -1, 0])
        xyz = write_export(self.tmp / "export", self.poses, errors)
        result, fused, keep = self.fuse(self.tmp / "export", self.poses, fusion_passes=3)
        self.assertEqual(fused.shape, xyz.shape)                              # same points, same order
        self.assertEqual(keep.shape, (len(xyz),))
        self.assertGreater(keep.mean(), 0.5)
        self.assertEqual(result.record["pixels"]["kept"], int(keep.sum()))
        self.assertEqual(result.record["pixels"]["beyond_depth_limit"], 0)
        before, after = surface_error(xyz[keep]), surface_error(fused[keep])
        self.assertGreater(np.median(before), 0.01)
        self.assertLess(np.median(after), 0.6 * np.median(before))       # opposite errors average out
        # a fused point stays on its own pixel's ray
        frames = json.loads((self.tmp / "fused" / "frames.json").read_text())
        rows = slice(frames[3]["start"], frames[3]["start"] + frames[3]["count"])
        T = self.poses[3]
        old, new = (xyz[rows] - T[:3, 3]) @ T[:3, :3], (fused[rows] - T[:3, 3]) @ T[:3, :3]
        np.testing.assert_allclose(new[:, :2] / new[:, 2:], old[:, :2] / old[:, 2:], atol=1e-4)
        manifest = json.loads((self.tmp / "fused" / "manifest.json").read_text())
        self.assertEqual(manifest["arrays"]["rgb"]["path"], "../export/rgb.npy")
        self.assertEqual(manifest["offline"]["keep"]["path"], "offline/keep.npy")

    def test_fusion_drops_what_no_other_frame_sees_and_leaves_far_pixels_alone(self):
        poses = self.poses + [pose([100.0, 0, 0])]                            # a frame alone in a room of its own
        shifts = [(0, 0, 0)] * 9 + [(100.0, 0, 0)]
        xyz = write_export(self.tmp / "export", poses, np.ones(10), shifts)
        input_keep = np.ones(len(xyz), bool)
        input_keep[:50] = False
        np.save(self.tmp / "keep.npy", input_keep)
        _, fused, keep = self.fuse(self.tmp / "export", poses, self.tmp / "keep.npy", fusion_max_depth_m=3.0)
        pixels = HEIGHT * WIDTH
        depth = (xyz[:pixels].astype(np.float64) - poses[0][:3, 3]) @ poses[0][:3, 2]
        far = depth >= 3.0
        self.assertFalse(keep[:50].any())                                     # the input mask still holds
        np.testing.assert_array_equal(keep[50:pixels][far[50:]], True)       # beyond the limit: kept,
        np.testing.assert_array_equal(fused[:pixels][far], xyz[:pixels][far])    # and not moved
        self.assertTrue(keep[:pixels][~far].any())
        alone = slice(9 * pixels, 10 * pixels)
        alone_depth = (xyz[alone].astype(np.float64) - poses[9][:3, 3]) @ poses[9][:3, 2]
        self.assertFalse(keep[alone][alone_depth < 3.0].any())                # nobody else saw these
        np.testing.assert_array_equal(fused[alone], xyz[alone])


if __name__ == "__main__":
    unittest.main()

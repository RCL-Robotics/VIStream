"""Offline refinement: candidate gate, pose graph, the written export, trajectory and camera record.
The scale step and the fusion are tested in test_vistream_depth_agreement.py."""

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

HAVE_CV2 = importlib.util.find_spec("cv2") is not None
HAVE_GTSAM = importlib.util.find_spec("gtsam") is not None


def pose(position, rotvec=(0, 0, 0)):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    out[:3, 3] = position
    return out


def asset(directory, name, array=None, text=None):
    path = Path(directory) / name
    if array is not None:
        np.save(path, array)
    else:
        path.write_text(text)
    return dict(path=name, sha256=offline.sha256(path), bytes=path.stat().st_size)


def write_export(directory, poses, counts=(2, 3)):
    """Depth frames 4 and 7 with 2 and 3 points, one metre apart along each camera's axis."""
    directory.mkdir()
    cloud, frames, start = [], [], 0
    for index, (T, count) in enumerate(zip(poses, counts)):
        local = np.c_[np.arange(count) * 0.5, np.zeros(count), 1.0 + np.arange(count)]
        cloud.append(local @ T[:3, :3].T + T[:3, 3])
        frames.append(dict(frame_index=(4, 7)[index], start=start, count=count, native_scale=(1.5, 0.8)[index],
                           timestamp_camera=10.0 + index, T_G_C=T.tolist(), intrinsics=np.eye(3).tolist()))
        start += count
    xyz = np.concatenate(cloud).astype(np.float32)
    manifest = dict(
        schema_name="vistream.fullres-pointcloud",
        points=len(xyz),
        geometry=dict(depth_grid=[2, 4]),
        arrays=dict(
            xyz=asset(directory, "xyz.npy", xyz),
            rgb=asset(directory, "rgb.npy", np.zeros((len(xyz), 3), np.uint8)),
            confidence=asset(directory, "confidence.npy", np.ones(len(xyz), np.float32)),
            pixel_indices=asset(directory, "pixel_indices.npy", np.arange(len(xyz), dtype="<u4")),
        ),
        frames=asset(directory, "frames.json", text=json.dumps(frames)),
        display_scale=dict(mode="per_frame", frame_field="native_scale", min=0.8, median=1.15, max=1.5),
        validation=dict(historical_per_frame_xyz_bit_exact=True),
    )
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return xyz


def write_corrections(path, old, new, sigma=(1.0, 1.0), frame_index=(4, 7), times=(10.0, 11.0)):
    np.savez(path, frame_index=np.array(frame_index), timestamp_camera=np.array(times), T_old=np.array(old),
             T_new=np.array(new), sigma=np.array(sigma))


class ApplyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.old = [pose([0, 0, 0]), pose([1, 2, 3], [0, 0.3, 0])]
        self.new = [pose([0.5, 0, 0], [0, 0, 0.2]), pose([1, 2.5, 3], [0.1, 0.3, 0])]
        self.xyz = write_export(self.tmp / "fullres", self.old)

    def tearDown(self):
        self._tmp.cleanup()

    def test_frames_move_rigidly_and_scale_about_their_camera_centres(self):
        write_corrections(self.tmp / "c.npz", self.old, self.new, sigma=(1.0, 0.9))
        result = offline.apply(self.tmp / "fullres", self.tmp / "c.npz", self.tmp / "refined")
        moved = np.load(self.tmp / "refined" / "xyz.npy")
        for rows, old, new, sigma in ((slice(0, 2), self.old[0], self.new[0], 1.0), (slice(2, 5), self.old[1], self.new[1], 0.9)):
            local = (self.xyz[rows] - old[:3, 3]) @ old[:3, :3]          # the points in their camera frame
            np.testing.assert_allclose(moved[rows], (sigma * local) @ new[:3, :3].T + new[:3, 3], atol=1e-5)
        frames = json.loads((self.tmp / "refined" / "frames.json").read_text())
        np.testing.assert_allclose(frames[1]["T_G_C"], self.new[1])
        np.testing.assert_allclose(frames[1]["T_G_C_odometry"], self.old[1])
        self.assertAlmostEqual(frames[1]["native_scale"], 0.8 * 0.9)
        self.assertEqual(frames[1]["offline_scale"], 0.9)
        self.assertEqual(result["arrays"]["rgb"]["path"], "../fullres/rgb.npy")      # the other arrays are not copied
        self.assertEqual(result["arrays"]["xyz"]["sha256"], offline.sha256(self.tmp / "refined" / "xyz.npy"))
        np.testing.assert_allclose(result["bounds_xyz"], [moved.min(0), moved.max(0)], atol=1e-6)
        self.assertNotIn("validation", result)
        scale = result["display_scale"]
        np.testing.assert_allclose([scale["min"], scale["median"], scale["max"]], [0.72, 1.11, 1.5])
        self.assertEqual(scale["mode"], "per_frame")
        offline.Export(self.tmp / "refined")                                         # still a readable export

    def test_corrections_meet_their_frames_by_camera_time(self):
        """The table may number its frames otherwise and hold frames the export lacks."""
        extra = pose([5, 5, 5])
        np.savez(self.tmp / "node.npz", frame_index=np.arange(3), timestamp_camera=np.array([9.0, 10.0, 11.0000004]),
                 T_old=np.array([extra, *self.old]), T_new=np.array([extra, *self.new]), sigma=np.ones(3))
        offline.apply(self.tmp / "fullres", self.tmp / "node.npz", self.tmp / "refined")
        frames = json.loads((self.tmp / "refined" / "frames.json").read_text())
        np.testing.assert_allclose([f["T_G_C"] for f in frames], self.new)
        moved = np.load(self.tmp / "refined" / "xyz.npy")
        local = (self.xyz[2:5] - self.old[1][:3, 3]) @ self.old[1][:3, :3]
        np.testing.assert_allclose(moved[2:5], local @ self.new[1][:3, :3].T + self.new[1][:3, 3], atol=1e-5)

    def test_a_refined_export_is_never_overwritten_and_foreign_corrections_are_refused(self):
        write_corrections(self.tmp / "c.npz", self.old, self.new)
        offline.apply(self.tmp / "fullres", self.tmp / "c.npz", self.tmp / "refined")
        with self.assertRaises(FileExistsError):
            offline.apply(self.tmp / "fullres", self.tmp / "c.npz", self.tmp / "refined")
        write_corrections(self.tmp / "other.npz", [self.old[0], pose([9, 9, 9])], self.new)
        with self.assertRaisesRegex(ValueError, "other poses"):
            offline.apply(self.tmp / "fullres", self.tmp / "other.npz", self.tmp / "refined-2")
        write_corrections(self.tmp / "few.npz", self.old, self.new, times=(10.0, 11.5))
        with self.assertRaisesRegex(ValueError, "No correction for Depth frame 7"):
            offline.apply(self.tmp / "fullres", self.tmp / "few.npz", self.tmp / "refined-3")
        manifest = json.loads((self.tmp / "fullres" / "manifest.json").read_text())
        (self.tmp / "fullres" / "manifest.json").write_text(json.dumps(dict(manifest, fixed_scale=1.2)))
        write_corrections(self.tmp / "scaled.npz", self.old, self.new, sigma=(1.0, 0.9))
        with self.assertRaisesRegex(ValueError, "fixed-scale"):
            offline.apply(self.tmp / "fullres", self.tmp / "scaled.npz", self.tmp / "refined-4")

    def test_fused_pixels_go_to_their_fused_depth_and_the_rest_moves_rigidly(self):
        class Fused:        # frame 7's second point is fused to a camera point of its own; its third point is dropped
            def frame(self, k, pixel):
                if k == 0:
                    return np.zeros(len(pixel), bool), np.zeros((0, 3)), np.ones(len(pixel), bool)
                return np.array([False, True, False]), np.array([[0.4, 0.0, 1.8]]), np.array([True, True, False])

        write_corrections(self.tmp / "c.npz", self.old, self.new)
        result = offline.apply(self.tmp / "fullres", self.tmp / "c.npz", self.tmp / "refined", Fused())
        moved = np.load(self.tmp / "refined" / "xyz.npy")
        local = (self.xyz[2:5] - self.old[1][:3, 3]) @ self.old[1][:3, :3]
        local[1] = [0.4, 0.0, 1.8]
        np.testing.assert_allclose(moved[2:5], local @ self.new[1][:3, :3].T + self.new[1][:3, 3], atol=1e-5)
        np.testing.assert_array_equal(np.load(self.tmp / "refined" / "offline" / "keep.npy"), [True, True, True, True, False])
        self.assertEqual(result["offline"]["keep"]["kept"], 4)
        self.assertIn("fused pixels", result["offline"]["definition"])

    def test_the_keep_mask_and_the_depth_cap_select_camera_points(self):
        np.save(self.tmp / "keep.npy", np.array([True, False, True, True, True]))
        export = offline.Export(self.tmp / "fullres", self.tmp / "keep.npy")
        points, pixels = export.camera_points(1, max_depth=2.5)
        np.testing.assert_allclose(points, [[0, 0, 1], [0.5, 0, 2]], atol=1e-6)     # the third point is 3 m deep
        np.testing.assert_array_equal(pixels, [2, 3])
        self.assertEqual(len(export.camera_points(0, max_depth=25)[0]), 1)
        depth = export.depth_map(1, max_depth=25)
        self.assertEqual(depth.shape, (2, 4))
        np.testing.assert_allclose(depth.ravel()[[2, 3, 4]], [1, 2, 3], atol=1e-6)
        np.save(self.tmp / "short.npy", np.ones(4, bool))
        with self.assertRaisesRegex(ValueError, "keep mask"):
            offline.Export(self.tmp / "fullres", self.tmp / "short.npy")


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.old = [pose([0, 0, 0]), pose([2, 0, 0])]
        self.new = [pose([0, 1, 0]), pose([2, 0, 0], [0, 0, np.pi / 2])]
        write_corrections(self.tmp / "c.npz", self.old, self.new)

    def tearDown(self):
        self._tmp.cleanup()

    def test_poses_follow_their_frames_and_blend_between_them(self):
        times = np.array([9.0, 10.0, 10.5, 11.0, 12.0])
        positions = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], float)
        moved, turned = offline.move_poses(self.tmp / "c.npz", times, positions, np.tile(np.eye(3), (5, 1, 1)))
        np.testing.assert_allclose(moved[0], [0, 1, 0], atol=1e-9)          # before the first frame: its correction
        np.testing.assert_allclose(moved[1], [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(moved[3], [2, 0, 0], atol=1e-9)
        np.testing.assert_allclose(moved[4], [2, 1, 0], atol=1e-9)          # after the last: turned about its centre
        np.testing.assert_allclose(moved[2], 0.5 * np.array([1, 1, 0]) + 0.5 * np.array([2, -1, 0]), atol=1e-9)
        self.assertAlmostEqual(offline.rotation_angle_deg(turned[2]), 45.0, places=6)
        np.testing.assert_allclose(turned[3], self.new[1][:3, :3], atol=1e-9)

    def test_trajectory_and_camera_record_are_rewritten(self):
        rows = np.array([[10.0, 0, 0, 0, 0, 0, 0, 1], [11.0, 2, 0, 0, 0, 0, 0, 1]])
        np.savetxt(self.tmp / "in.tum", rows)
        self.assertEqual(offline.refine_trajectory(self.tmp / "c.npz", self.tmp / "in.tum", self.tmp / "out.tum"), 2)
        out = np.loadtxt(self.tmp / "out.tum")
        np.testing.assert_allclose(out[:, 1:4], [[0, 1, 0], [2, 0, 0]], atol=1e-8)
        np.testing.assert_allclose(Rotation.from_quat(out[1, 4:8]).as_matrix(), self.new[1][:3, :3], atol=1e-8)
        record = dict(units="m", T_G_C=[self.old[1].tolist()], timestamps_camera=[11.0], selected_poses=1)
        (self.tmp / "cameras.json").write_text(json.dumps(record))
        self.assertEqual(offline.refine_cameras(self.tmp / "c.npz", self.tmp / "cameras.json", self.tmp / "moved.json"), 1)
        moved = json.loads((self.tmp / "moved.json").read_text())
        np.testing.assert_allclose(moved["T_G_C"][0], self.new[1], atol=1e-9)
        self.assertEqual(moved["selected_poses"], 1)
        self.assertEqual(moved["offline"]["sha256"], offline.sha256(self.tmp / "c.npz"))


def square_loop(side=10.0, step=1.0, laps=2):
    """Camera poses around a square, looking along the motion, with the camera's -y up; 1 s per pose."""
    up = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float).T      # columns: camera x, y, z axes for heading +x
    corners = np.array([[0, 0], [side, 0], [side, side], [0, side]], float)
    poses = []
    for lap in range(laps):
        for edge in range(4):
            a, b = corners[edge], corners[(edge + 1) % 4]
            heading = np.arctan2(*(b - a)[::-1])
            for s in np.arange(0, side, step):
                T = np.eye(4)
                T[:3, :3] = Rotation.from_euler("z", heading).as_matrix() @ up
                T[:2, 3] = a + (b - a) * s / side
                poses.append(T)
    return np.array(poses)


class GateTests(unittest.TestCase):
    def test_candidates_are_older_nearby_frames_looking_the_same_way(self):
        T = square_loop()
        times = np.arange(len(T), dtype=float)
        p = dict(offline.DEFAULTS, min_gap_s=30, gate_distance_m=1.5, gate_angle_deg=45, candidates=3)
        pairs = offline.loop_candidates(T, times, p)
        self.assertTrue(pairs)
        for i, j in pairs:
            self.assertGreaterEqual(times[j] - times[i], 30)
            self.assertLessEqual(np.linalg.norm(T[i, :3, 3] - T[j, :3, 3]), 1.5)
            self.assertGreaterEqual(T[i, :3, 2] @ T[j, :3, 2], np.cos(np.radians(45)))
        self.assertEqual(min(j for _, j in pairs), 40)       # the first lap revisits nothing
        self.assertLessEqual(max(np.bincount([j for _, j in pairs])), 3)
        self.assertEqual(offline.loop_candidates(T[:30], times[:30], p), [])


class AppearanceTests(unittest.TestCase):
    """Sixty frames, one per second: frames 40 to 59 show the places of frames 0 to 19 again."""

    def setUp(self):
        rng = np.random.default_rng(5)
        places = rng.normal(size=(40, 64))
        self.D = np.r_[places, places[:20] + 0.05 * rng.normal(size=(20, 64))]
        self.D /= np.linalg.norm(self.D, axis=1, keepdims=True)
        self.times = np.arange(60, dtype=float)
        self.p = dict(offline.DEFAULTS, min_gap_s=30, appearance_candidates=1)

    def test_the_most_similar_older_frame_is_found_without_any_pose(self):
        pairs = offline.appearance_candidates(self.D, self.times, self.p)
        self.assertEqual([(i, j) for i, j, _ in pairs if j >= 40], [(j - 40, j) for j in range(40, 60)])
        self.assertTrue(all(value > 0.9 for i, j, value in pairs if j >= 40))
        self.assertTrue(all(self.times[j] - self.times[i] >= 30 for i, j, _ in pairs))
        self.assertGreaterEqual(min(j for _, j, _ in pairs), 30)   # earlier frames have nothing old enough

    def test_candidates_are_spread_in_time_and_a_similarity_floor_drops_strangers(self):
        pairs = offline.appearance_candidates(self.D, self.times, dict(self.p, appearance_candidates=3))
        for j in range(40, 60):
            old = sorted(i for i, k, _ in pairs if k == j)
            self.assertIn(j - 40, old)
            self.assertLessEqual(len(old), 3)
            self.assertTrue(all(b - a >= self.p["appearance_spread_s"] for a, b in zip(old, old[1:])))
        pairs = offline.appearance_candidates(self.D, self.times, dict(self.p, appearance_candidates=3,
                                                                      appearance_min_similarity=0.8))
        self.assertEqual([(i, j) for i, j, _ in pairs], [(j - 40, j) for j in range(40, 60)])
        self.assertEqual(offline.appearance_candidates(self.D, self.times, dict(self.p, appearance_candidates=0)), [])

    def test_descriptors_must_match_the_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "descriptors.npy"
            np.save(path, (3 * self.D).astype(np.float16))
            loaded = offline.load_descriptors(path, 60)
            np.testing.assert_allclose(np.linalg.norm(loaded, axis=1), 1.0, atol=1e-5)
            with self.assertRaises(ValueError):
                offline.load_descriptors(path, 61)


@unittest.skipUnless(HAVE_CV2, "OpenCV is not installed in this interpreter")
class VerifyTests(unittest.TestCase):
    """Two cameras 0.6 m apart see the same 200 points; frame 0 holds its Depth out to 60 m."""

    def setUp(self):
        import cv2
        rng = np.random.default_rng(11)
        self.K = np.array([[280.0, 0, 259], [0, 280.0, 196], [0, 0, 1]])
        self.width, self.height = 518, 392
        self.T = np.array([pose([0, 0, 0]), pose([0.6, 0.05, 0.2], [0, 0.04, 0.01])])
        uv = np.c_[rng.choice(np.arange(60, 460), 200, replace=False), rng.choice(np.arange(40, 350), 200, replace=False)]
        self.z = rng.uniform(4.0, 60.0, 200)
        X = np.c_[(uv[:, 0] - 259) / 280.0, (uv[:, 1] - 196) / 280.0, np.ones(200)] * self.z[:, None]
        other = (X - self.T[1][:3, 3]) @ self.T[1][:3, :3]
        self.uv = uv.astype(float), other[:, :2] / other[:, 2:] * 280.0 + [259, 196]
        self.depth_other = other[:, 2]
        descriptors = rng.uniform(0, 255, (200, 128)).astype(np.float32)
        self.features = {0: (self.uv[0], descriptors), 1: (self.uv[1], descriptors)}
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.export = type("E", (), dict(K=np.array([self.K, self.K]), T=np.array([pose([0, 0, 0]), pose([0.5, 0, 0])]),
                                         width=self.width, height=self.height, time=np.array([0.0, 60.0])))()
        self.p = dict(offline.DEFAULTS, min_inliers=40, far_depth_m=80.0)     # far Depth is an option, off by default

    def depth(self, near_frames):
        """Depth lookup: frame 0 from its own pixels; frame 1 only knows the points' Depth at their rounded pixels."""
        def lookup(k, far):
            grid = np.zeros((self.height, self.width))
            limit = self.p["far_depth_m"] if far else self.p["max_depth_m"]
            if far or k in near_frames:
                uv = np.rint(self.uv[k]).astype(int)
                z = self.z if k == 0 else self.depth_other
                ok = (z <= limit) & (uv[:, 0] >= 0) & (uv[:, 0] < self.width) & (uv[:, 1] >= 0) & (uv[:, 1] < self.height)
                grid[uv[ok, 1], uv[ok, 0]] = z[ok]
            return grid
        return lookup

    def matches(self):
        return offline.sift_matches(self.features[0], self.features[1], self.matcher, self.p)

    def verify(self, near_frames, travelled_m=0.0, appearance=False, **settings):
        return offline.verify_loop(0, 1, self.export, *self.matches(), self.depth(near_frames),
                                  dict(self.p, **settings), travelled_m, appearance)

    def test_the_older_frames_depth_gives_the_relative_pose(self):
        found = self.verify({0, 1})
        self.assertEqual((found["depth_source"], found["baseline_sigma_rel"]), ("old", 0.0))
        np.testing.assert_allclose(found["T"], self.T[1], atol=2e-3)
        self.assertLess(found["depth_m"], self.p["max_depth_m"])
        self.assertAlmostEqual(found["change_m"], np.linalg.norm(self.T[1][:3, 3] - [0.5, 0, 0]), places=2)

    def test_the_newer_frames_depth_and_then_far_depth_take_over(self):
        found = self.verify({1})
        self.assertEqual(found["depth_source"], "new")
        np.testing.assert_allclose(found["T"][:3, 3], self.T[1][:3, 3], atol=0.05)   # frame 1's pixels are rounded
        found = self.verify(set())
        self.assertEqual(found["depth_source"], "old-far")
        self.assertEqual(found["baseline_sigma_rel"], self.p["far_depth_sigma_rel"])
        np.testing.assert_allclose(found["T"], self.T[1], atol=2e-3)
        self.assertIsNone(self.verify(set(), far_depth_m=0.0))

    def test_a_correction_beyond_the_limit_is_refused_unless_the_path_allows_it(self):
        self.export.T = np.array([pose([0, 0, 0]), pose([4.5, 0, 0])])
        self.assertIsNone(self.verify({0, 1}))
        self.assertAlmostEqual(self.verify({0, 1}, 450.0)["change_m"], 3.9, delta=0.05)

    def test_a_pair_found_by_appearance_has_the_wider_limit(self):
        self.export.T = np.array([pose([0, 0, 0]), pose([4.5, 0, 0])])
        self.assertIsNone(self.verify({0, 1}, 45.0))                      # 1 % of 45 m is below the 3 m floor
        self.assertAlmostEqual(self.verify({0, 1}, 45.0, appearance=True)["change_m"], 3.9, delta=0.05)   # 10 %: 4.5 m
        self.export.T = np.array([pose([0, 0, 0]), pose([0.5, 0, 0], [0, 0.3, 0])])     # 15 degrees of heading off
        self.assertIsNone(self.verify({0, 1}))
        self.assertIsNotNone(self.verify({0, 1}, appearance=True))
        self.assertIsNone(self.verify({0, 1}, appearance=True, appearance_max_correction_deg=10.0))

    def test_too_few_matches_give_no_loop(self):
        none = np.zeros((0, 2))
        self.assertIsNone(offline.verify_loop(0, 1, self.export, none, none, self.depth({0, 1}), self.p))

    def find(self, descriptors=None, **settings):
        """find_loops on the two frames, with the known matches in place of an image matcher."""
        test = self
        self.export.depth_map = lambda k, limit, masked=True: self.depth({0, 1})(k, not masked)

        class Matcher:
            def __init__(self, grid, p):
                pass

            def match(self, i, j):
                return test.matches()
        original, offline.SiftMatcher = offline.SiftMatcher, Matcher
        try:
            return offline.find_loops(self.export, None, dict(self.p, **settings), log=lambda text: None,
                                     descriptors=descriptors)
        finally:
            offline.SiftMatcher = original

    def test_an_edge_records_whether_the_gate_or_appearance_found_its_pair(self):
        same = np.ones((2, 8)) / np.sqrt(8)
        loops, candidates = self.find()
        self.assertEqual((candidates, loops[0]["origin"]), (1, "pose"))
        self.assertTrue(np.isnan(loops[0]["similarity"]))
        loops, candidates = self.find(same)
        self.assertEqual((candidates, loops[0]["origin"]), (1, "both"))
        self.assertAlmostEqual(loops[0]["similarity"], 1.0, places=5)
        self.export.T = np.array([pose([0, 0, 0]), pose([8.0, 0, 0])])     # drifted out of the 5 m gate
        self.assertEqual(self.find(), ([], 0))
        self.assertEqual(self.find(same), ([], 1))                            # found, but 7.4 m is too much to ask
        loops, _ = self.find(same, max_correction_m=8.0)
        self.assertEqual(loops[0]["origin"], "appearance")
        np.testing.assert_allclose(loops[0]["T"], self.T[1], atol=2e-3)
        with self.assertRaises(ValueError):
            self.find(matcher="other")


class BaselineTests(unittest.TestCase):
    """A loop edge measured on far Depth: its translation is 15 % too long, the solution holds the true one."""

    def setUp(self):
        self.T = np.array([pose([0, 0, 0]), pose([1.0, 0, 3.0], [0, 0.2, 0])])
        measured = self.T[1].copy()
        measured[:3, 3] *= 1.15
        self.edge = dict(i=0, j=1, T=measured, kind="loop", baseline_sigma_rel=0.15)
        self.p = dict(offline.DEFAULTS, prune_m=0.3)

    def test_a_depth_scale_error_is_excused_along_the_baseline_only(self):
        self.assertFalse(offline.loop_edge_is_off(self.T, self.edge, self.p))
        self.assertTrue(offline.loop_edge_is_off(self.T, dict(self.edge, baseline_sigma_rel=0.0), self.p))
        sideways = self.T.copy()
        sideways[1, :3, 3] += [0, 0.4, 0]
        self.assertTrue(offline.loop_edge_is_off(sideways, self.edge, self.p))
        direction, allowance = offline.baseline_allowance(self.edge)
        self.assertAlmostEqual(allowance, 0.15 * 1.15 * np.sqrt(10.0))
        np.testing.assert_allclose(self.T[1][:3, :3] @ direction, np.array([1.0, 0, 3.0]) / np.sqrt(10.0), atol=1e-12)

    @unittest.skipUnless(HAVE_GTSAM, "GTSAM is not installed in this interpreter")
    def test_the_edge_is_weak_along_its_baseline_and_strong_across_it(self):
        direction, allowance = offline.baseline_allowance(self.edge)
        sigmas = offline.loop_noise(self.edge, self.p).covariance()[3:, 3:]
        self.assertAlmostEqual(direction @ sigmas @ direction, self.p["loop_sigma_m"] ** 2 + allowance ** 2)
        across = np.cross(direction, [0, 1.0, 0])
        self.assertAlmostEqual(across @ sigmas @ across / (across @ across), self.p["loop_sigma_m"] ** 2)
        odometry = self.T.copy()
        odometry[1, :3, 3] += [0, 0.3, 0]                 # the odometry is off sideways, the edge is off along itself
        solved = offline.solve_graph(odometry, [dict(self.edge, T=self.edge["T"] @ pose([0, 0, 0]))],
                                    dict(self.p, odometry_sigma_m=0.3, odometry_sigma_rel=0.0, gravity_sigma_deg=0),
                                    log=lambda *_: None)
        self.assertLess(abs(solved[1][1, 3]), 0.06)       # sideways: the edge wins
        self.assertLess(np.linalg.norm(solved[1][[0, 2], 3] - [1.0, 3.0]), 0.25)   # along: the odometry keeps most


@unittest.skipUnless(HAVE_GTSAM, "GTSAM is not installed in this interpreter")
class GraphTests(unittest.TestCase):
    def setUp(self):
        self.truth = square_loop()
        rng = np.random.default_rng(3)
        self.odometry = [self.truth[0]]
        for k in range(len(self.truth) - 1):         # a yaw bias, a forward and a vertical drift on every step
            step = offline.inverse(self.truth[k]) @ self.truth[k + 1]
            noise = pose(rng.normal([0.0, 0.015, 0.012], 0.004), [0, np.radians(0.05), 0])
            self.odometry.append(self.odometry[-1] @ step @ noise)
        self.odometry = np.array(self.odometry)
        self.edges = [dict(i=k, j=k + 40, T=offline.inverse(self.truth[k]) @ self.truth[k + 40], kind="loop")
                      for k in range(0, 40, 2)]
        self.quiet = lambda *args: None

    def gap(self, T):
        """Mean distance between the two passes of the same place."""
        return float(np.mean(np.linalg.norm(T[:40, :3, 3] - T[40:, :3, 3], axis=1)))

    def test_loop_edges_remove_the_drift_and_gravity_stays(self):
        solved = offline.solve_graph(self.odometry, self.edges, dict(offline.DEFAULTS), log=self.quiet)
        self.assertGreater(self.gap(self.odometry), 0.5)
        self.assertLess(self.gap(solved), 0.05)
        np.testing.assert_allclose(solved[0], self.odometry[0], atol=1e-3)
        gravity = np.degrees(np.arccos(np.clip(np.einsum("ki,ki->k", solved[:, 2, :3], self.odometry[:, 2, :3]), -1, 1)))
        self.assertLess(gravity.max(), 0.5)           # the world's vertical keeps its direction in every camera

        def lap_turn(T):                              # heading difference between the two passes of a place
            return np.mean([offline.rotation_angle_deg(T[k, :3, :3].T @ T[k + 40, :3, :3]) for k in range(40)])
        self.assertGreater(lap_turn(self.odometry), 1.9)
        self.assertLess(lap_turn(solved), 0.5)        # while the heading drift is removed
        self.assertTrue(all(e["active"] for e in self.edges))

    def test_a_wrong_loop_edge_is_pruned(self):
        wrong = dict(i=5, j=60, T=pose([4.0, 0, 0]), kind="loop")
        solved = offline.solve_graph(self.odometry, self.edges + [wrong], dict(offline.DEFAULTS), log=self.quiet)
        self.assertFalse(wrong["active"])
        self.assertTrue(all(e["active"] for e in self.edges))
        self.assertLess(self.gap(solved), 0.05)

    def times(self):
        return np.arange(len(self.odometry), dtype=float)            # one pose per second

    def test_loops_of_one_revisit_confirm_each_other_and_a_wrong_one_stays_out(self):
        wrong = dict(i=5, j=60, T=pose([4.0, 0, 0]), kind="loop")
        edges = self.edges + [wrong]
        self.assertEqual(offline.support_loops(edges, self.odometry, self.times(), dict(offline.DEFAULTS)), len(self.edges))
        self.assertFalse(wrong["supported"])
        self.assertTrue(all(e["support"] >= 2 for e in self.edges))
        solved = offline.solve_graph(self.odometry, edges, dict(offline.DEFAULTS), log=self.quiet)
        self.assertNotIn("residual_m", wrong)                          # never in the graph
        self.assertLess(self.gap(solved), 0.05)

    def test_loops_of_the_same_new_frame_do_not_confirm_each_other(self):
        edges = [dict(i=i, j=45, T=offline.inverse(self.truth[i]) @ self.truth[45], kind="loop") for i in (4, 5, 6)]
        offline.support_loops(edges, self.odometry, self.times(), dict(offline.DEFAULTS))
        self.assertEqual([e["support"] for e in edges], [0, 0, 0])
        lone = dict(offline.DEFAULTS, loop_support=0)
        offline.support_loops(edges, self.odometry, self.times(), lone)
        self.assertTrue(all(e["supported"] for e in edges))

    def test_a_dropped_loop_comes_back_when_the_solution_agrees_with_it(self):
        dropped = dict(self.edges[7], active=False, pruned=True)
        edges = self.edges[:7] + [dropped] + self.edges[8:]
        offline.solve_graph(self.odometry, edges, dict(offline.DEFAULTS), log=self.quiet)
        self.assertTrue(dropped["active"])
        unsupported = dict(self.edges[3], supported=False, active=False, pruned=True)
        offline.solve_graph(self.odometry, self.edges[:3] + [unsupported], dict(offline.DEFAULTS), log=self.quiet)
        self.assertFalse(unsupported["active"])                       # only supported loops are judged


if __name__ == "__main__":
    unittest.main()

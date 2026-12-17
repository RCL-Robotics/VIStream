"""Per-frame scale correction of a saved full-resolution cloud."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rescale_vistream_fullres as rescale


def asset(directory, name, array=None, text=None):
    path = Path(directory) / name
    if array is not None:
        np.save(path, array)
    else:
        path.write_text(text)
    return dict(path=name, sha256=rescale.sha256(path), bytes=path.stat().st_size)


def write_export(directory):
    """Two Depth frames (indices 4 and 7) of 2 and 3 points."""
    directory.mkdir()
    poses = [np.eye(4), np.eye(4)]
    poses[1][:3, 3] = [1.0, 2.0, 3.0]
    xyz = np.array([[0, 0, 2], [1, 0, 2], [1, 2, 5], [2, 2, 5], [1, 3, 7]], np.float32)
    frames = [
        dict(frame_index=4, start=0, count=2, native_scale=1.5, T_G_C=poses[0].tolist()),
        dict(frame_index=7, start=2, count=3, native_scale=0.8, T_G_C=poses[1].tolist()),
    ]
    manifest = dict(
        schema_name="vistream.fullres-pointcloud",
        points=5,
        arrays=dict(
            xyz=asset(directory, "xyz.npy", xyz),
            rgb=asset(directory, "rgb.npy", np.zeros((5, 3), np.uint8)),
            confidence=asset(directory, "confidence.npy", np.ones(5, np.float32)),
            pixel_indices=asset(directory, "pixel_indices.npy", np.arange(5, dtype="<u4")),
        ),
        frames=asset(directory, "frames.json", text=json.dumps(frames)),
        display_scale=dict(mode="per_frame", frame_field="native_scale", min=0.8, median=1.15, max=1.5),
        validation=dict(historical_per_frame_xyz_bit_exact=True),
    )
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return xyz


def write_sigma(path, runtime=(1.5, 0.8)):
    np.savez(path, frame_index=np.array([7, 4, 9]), runtime_scale=np.array([runtime[1], runtime[0], 1.0]),
             sigma=np.array([1.25, 0.5, 2.0]))


class RescaleTests(unittest.TestCase):
    def test_points_move_about_their_camera_centres(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            xyz = write_export(tmp / "fullres")
            write_sigma(tmp / "sigma.npz")
            manifest = rescale.rescale(tmp / "fullres", tmp / "sigma.npz", tmp / "corrected")
            out = np.load(tmp / "corrected" / "xyz.npy")
            np.testing.assert_allclose(out[:2], 0.5 * xyz[:2])
            centre = np.array([1.0, 2.0, 3.0])
            np.testing.assert_allclose(out[2:], centre + 1.25 * (xyz[2:] - centre), rtol=1e-6)
            frames = json.loads((tmp / "corrected" / "frames.json").read_text())
            self.assertEqual([f["scale_correction"] for f in frames], [0.5, 1.25])
            self.assertEqual([f["native_scale"] for f in frames], [0.75, 1.0])
            self.assertEqual(manifest["display_scale"]["min"], 0.75)
            self.assertNotIn("validation", manifest)
            # Unchanged arrays are the source's, so masks over its points apply.
            for name in ("rgb", "confidence", "pixel_indices"):
                record = manifest["arrays"][name]
                self.assertEqual(record["path"], "../fullres/%s.npy" % name)
                rescale.checked(tmp / "corrected", record)
            rescale.checked(tmp / "corrected", manifest["arrays"]["xyz"])
            rescale.checked(tmp / "corrected", manifest["frames"])

    def test_a_correction_of_another_run_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_export(tmp / "fullres")
            write_sigma(tmp / "sigma.npz", runtime=(1.5, 0.9))
            with self.assertRaisesRegex(ValueError, "another run"):
                rescale.rescale(tmp / "fullres", tmp / "sigma.npz", tmp / "corrected")


if __name__ == "__main__":
    unittest.main()

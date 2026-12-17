#!/usr/bin/env python3

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("convert_uma_vi_to_bag.py")
SPEC = importlib.util.spec_from_file_location("convert_uma_vi_to_bag", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class ConvertUmaViToBagTest(unittest.TestCase):
    def make_sequence(self, root: Path) -> Path:
        sequence = root / "sequence"
        image_dir = sequence / "cam2" / "data"
        imu_dir = sequence / "imu0"
        image_dir.mkdir(parents=True)
        imu_dir.mkdir(parents=True)
        (sequence / "cam2" / "data.csv").write_text(
            "#timestamp [ns],filename,exposure [ns]\n"
            "1000000000,1000000000.png,1000\n"
            "1040000000,1040000000.png,1000\n"
            "1080000000,1080000000.png,1000\n",
            encoding="utf-8",
        )
        (image_dir / "1000000000.png").write_bytes(b"present")
        (image_dir / "1080000000.png").write_bytes(b"present")
        (imu_dir / "data.csv").write_text(
            "#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n"
            "1000000000,0,0,0,0,0,9.8\n"
            "1004000000,0.1,0,0,0,0,9.8\n"
            "1008000000,0.2,0,0,0,0,9.8\n",
            encoding="utf-8",
        )
        return sequence

    def test_full_sequences_reject_missing_images(self):
        with tempfile.TemporaryDirectory() as directory:
            sequence = self.make_sequence(Path(directory))
            with self.assertRaisesRegex(ValueError, "missing images"):
                MODULE.inspect_sequence(sequence, "cam2", allow_missing=False)

    def test_sparse_sample_keeps_only_timestamp_matched_existing_images(self):
        with tempfile.TemporaryDirectory() as directory:
            sequence = self.make_sequence(Path(directory))
            inspection = MODULE.inspect_sequence(sequence, "cam2", allow_missing=True)
            self.assertEqual(inspection.camera.csv_rows, 3)
            self.assertEqual(inspection.camera.written_rows, 2)
            self.assertEqual(inspection.camera.missing_rows, 1)
            self.assertAlmostEqual(inspection.camera.median_period_seconds, 0.08)
            self.assertEqual(inspection.imu.written_rows, 3)
            self.assertAlmostEqual(inspection.imu.median_period_seconds, 0.004)
            self.assertEqual([row.filename for row in inspection.camera_records], ["1000000000.png", "1080000000.png"])


if __name__ == "__main__":
    unittest.main()

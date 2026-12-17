#!/usr/bin/env python3
"""Regression coverage for the initializer/model warm-up population contract."""

import re
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


class InitializerWarmupContractTest(unittest.TestCase):
    def test_all_explicit_stream_profiles_use_exactly_the_warmup_count(self):
        checked = []
        for path in sorted((REPO_ROOT / "config").rglob("*.yaml")):
            text = path.read_text(encoding="utf-8")
            warmup = re.findall(r"^init_ff3d_stream_warmup_frames:\s*(-?\d+)\b", text, re.M)
            if not warmup:
                continue
            with self.subTest(config=str(path.relative_to(REPO_ROOT))):
                self.assertEqual(len(warmup), 1)
                count = int(warmup[0])
                self.assertGreaterEqual(count, 0)
                if count == 0:
                    continue
                poses = re.findall(r"^init_num_pose:\s*(\d+)\b", text, re.M)
                self.assertEqual(len(poses), 1)
                self.assertGreaterEqual(count, 4)
                self.assertEqual(int(poses[0]), count)
                checked.append(path)
        self.assertTrue(checked, "No streaming profiles were checked")
        profiles = {path.parent.name for path in checked if path.name == "estimator_config.yaml"}
        for name in ("oxford_spires", "tum_vi", "uma_vi", "kitti360", "scarf"):
            self.assertIn(name, profiles)

    def test_oxford_preflight_rejects_missing_mismatched_or_invalid_counts(self):
        runner = (REPO_ROOT / "ov_eval/scripts/run_oxford_stream.sh").read_text(encoding="utf-8")
        # Execute the production preflight functions without starting ROS or a model.
        functions = []
        for name in ("count_config_key", "load_config_scalar", "load_model_protocol_settings",
                     "validate_model_protocol"):
            match = re.search(r"^" + name + r"\(\) \{\n.*?^\}", runner, re.M | re.S)
            self.assertIsNotNone(match, name)
            functions.append(match.group(0))
        script = "\n".join([
            "set -euo pipefail",
            'fail() { echo "$*" >&2; exit 1; }',
            *functions,
            'load_model_protocol_settings "$1" test_config',
            "validate_model_protocol",
        ])
        for poses, warmup, expected in ((10, 10, True), (8, 8, True), (20, 20, True),
                                        (11, 10, False), (9, 10, False), (10, 0, False),
                                        (10, -1, False), (3, 3, False), (10, None, False)):
            with self.subTest(poses=poses, warmup=warmup), tempfile.TemporaryDirectory() as directory:
                config = Path(directory) / "config.yaml"
                text = "init_num_pose: {}\n".format(poses)
                if warmup is not None:
                    text += "init_ff3d_stream_warmup_frames: {}\n".format(warmup)
                config.write_text(text, encoding="utf-8")
                result = subprocess.run(["bash", "-c", script, "preflight-test", str(config)],
                                        text=True, capture_output=True, check=False)
                self.assertEqual(result.returncode == 0, expected, result.stderr)
                if not expected:
                    self.assertIn("init_num_pose == init_ff3d_stream_warmup_frames", result.stderr)


if __name__ == "__main__":
    unittest.main()

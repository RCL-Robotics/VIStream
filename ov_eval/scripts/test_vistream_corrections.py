#!/usr/bin/env python3
"""Tests for the loop corrections table."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from vistream_corrections import Corrections


def transform(x, yaw_deg=0.0):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    T[0, 3] = x
    return T


class CorrectionsTests(unittest.TestCase):
    def test_an_empty_table_is_the_identity(self):
        table = Corrections()
        self.assertEqual(len(table), 0)
        np.testing.assert_array_equal(table.at(3.0), np.eye(4))
        np.testing.assert_array_equal(table.at([1.0, 2.0]), np.broadcast_to(np.eye(4), (2, 4, 4)))

    def test_a_time_takes_the_newest_entry_not_after_it(self):
        table = Corrections([10.0, 10.2, 10.4], [transform(1), transform(2), transform(3)])
        np.testing.assert_array_equal(table.rows([9.0, 10.0, 10.1, 10.2, 10.39, 10.4, 99.0]), [0, 0, 0, 1, 1, 2, 2])
        np.testing.assert_array_equal(table.at(10.3), transform(2))
        self.assertEqual(table.at([10.0, 11.0]).shape, (2, 4, 4))

    def test_a_timestamp_rounded_on_its_way_is_still_its_frame(self):
        stamp = 1791977807.123456789
        table = Corrections([stamp - 0.2, stamp, stamp + 0.2], [transform(1), transform(2), transform(3)])
        for seen in (stamp - 3e-7, stamp + 3e-7, round(stamp, 6)):
            np.testing.assert_array_equal(table.at(seen), transform(2))

    def test_entries_come_in_time_order(self):
        with self.assertRaises(ValueError):
            Corrections([1.0, 1.0], [np.eye(4), np.eye(4)])
        with self.assertRaises(ValueError):
            Corrections([1.0, 2.0], [np.eye(4)])

    def test_a_corrections_file_gives_new_over_old(self):
        old = np.array([transform(0), transform(1, 10), transform(2, 20)])
        moves = np.array([transform(0.5, 5), transform(0.7, 6), transform(0.9, 7)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrections.npz"
            np.savez(path, frame_index=np.arange(3), timestamp_camera=[5.0, 6.0, 7.0], T_old=old, T_new=moves @ old)
            table = Corrections.load(path)
        np.testing.assert_array_equal(table.stamps, [5.0, 6.0, 7.0])
        np.testing.assert_allclose(table.transforms, moves, atol=1e-12)
        np.testing.assert_allclose(table.at(6.5) @ old[1], moves[1] @ old[1], atol=1e-12)


if __name__ == "__main__":
    unittest.main()

import numpy as np
import pytest

from inference.schema import UnifiedPrediction, camera_z_depth_from_world_points


def test_prediction_accepts_point_cloud_without_intensity():
    prediction = UnifiedPrediction(
        world_points=np.zeros((1, 2, 3, 3), dtype=np.float32),
        extr_w2c=np.zeros((1, 3, 4), dtype=np.float32),
        intr=np.eye(3, dtype=np.float32)[None],
        intensity=None,
        depth=np.ones((1, 2, 3), dtype=np.float32),
        depth_conf=np.full((1, 2, 3), 2.0, dtype=np.float32),
    )

    assert prediction.intensity is None
    assert prediction.depth is not None
    assert prediction.depth_conf is not None


def test_camera_z_depth_is_derived_with_world_to_camera_extrinsics():
    points = np.array(
        [
            [
                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
            ]
        ],
        dtype=np.float32,
    )
    extrinsics = np.array(
        [[[1.0, 0.0, 0.0, 10.0], [0.0, 0.0, -1.0, 20.0], [0.0, 1.0, 0.0, 30.0]]],
        dtype=np.float32,
    )
    depth = camera_z_depth_from_world_points(points, extrinsics)
    np.testing.assert_allclose(depth, [[[32.0, 35.0], [38.0, 41.0]]])
    assert depth.dtype == np.float32


def test_camera_z_depth_rejects_inconsistent_shapes():
    with pytest.raises(ValueError, match="world_points"):
        camera_z_depth_from_world_points(np.zeros((2, 3, 3)), np.zeros((2, 3, 4)))
    with pytest.raises(ValueError, match="extr_w2c"):
        camera_z_depth_from_world_points(np.zeros((2, 3, 4, 3)), np.zeros((1, 3, 4)))

import numpy as np
import pytest

from inference.confidence import (
    apply_confidence_gate_to_points,
    expp1_confidence_to_logit,
)


def test_expp1_confidence_to_logit_recovers_logits_and_rejects_invalid_values():
    confidence = np.array(
        [[[
            1.0,
            1.0 + np.exp(-2.0),
            1.0 + np.exp(3.0),
            0.5,
            np.nan,
            np.inf,
        ]]],
        dtype=np.float64,
    )

    logits = expp1_confidence_to_logit(confidence)

    assert logits.dtype == np.float32
    assert logits[0, 0, 0] == pytest.approx(np.log(1e-6))
    assert logits[0, 0, 1] == pytest.approx(-2.0)
    assert logits[0, 0, 2] == pytest.approx(3.0)
    assert np.isnan(logits[0, 0, 3:]).all()


@pytest.mark.parametrize("epsilon", [0.0, -1.0, np.nan, np.inf, [1e-6], "1e-6"])
def test_expp1_confidence_to_logit_rejects_invalid_epsilon(epsilon):
    with pytest.raises((TypeError, ValueError)):
        expp1_confidence_to_logit(np.ones((1, 2, 3)), epsilon)


@pytest.mark.parametrize(
    "confidence",
    [
        np.ones((2, 3)),
        np.ones((1, 2, 3, 2)),
        np.ones((1, 2, 3, 1, 1)),
        np.ones((0, 2, 3)),
    ],
)
def test_expp1_confidence_to_logit_rejects_invalid_shapes(confidence):
    with pytest.raises(ValueError):
        expp1_confidence_to_logit(confidence)


def test_expp1_confidence_to_logit_rejects_non_numeric_confidence():
    confidence = np.full((1, 2, 3), "high")

    with pytest.raises(TypeError, match="real numeric"):
        expp1_confidence_to_logit(confidence)


def test_apply_gate_invalidates_rejected_points_without_mutating_input():
    points = np.arange(24, dtype=np.float32).reshape(1, 2, 4, 3)
    original = points.copy()
    gate = np.array([[[1.0, 0.0, np.nan, 1.0], [0.0, 1.0, 1.0, 0.0]]])

    filtered = apply_confidence_gate_to_points(points, gate)

    np.testing.assert_array_equal(points, original)
    np.testing.assert_array_equal(filtered[0, 0, 0], original[0, 0, 0])
    np.testing.assert_array_equal(filtered[0, 0, 1], 0.0)
    np.testing.assert_array_equal(filtered[0, 0, 2], 0.0)
    np.testing.assert_array_equal(filtered[0, 1, 1], original[0, 1, 1])


@pytest.mark.parametrize(
    ("points", "gate", "error"),
    [
        (np.ones((1, 2, 3)), np.ones((1, 2, 3)), "points must have shape"),
        (np.ones((1, 2, 3, 2)), np.ones((1, 2, 3)), "points must have shape"),
        (np.ones((1, 2, 3, 3)), np.ones((1, 2, 4)), "do not match"),
        (np.full((1, 2, 3, 3), "point"), np.ones((1, 2, 3)), "real numeric"),
    ],
)
def test_apply_gate_rejects_invalid_inputs(points, gate, error):
    with pytest.raises((TypeError, ValueError), match=error):
        apply_confidence_gate_to_points(points, gate)

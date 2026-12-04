import pytest
import numpy as np
from robotics_visualisation.trajectory_utils import (
    interpolate_trajectory,
    interpolate_trajectory_3D,
    get_trajectory_rectangles_coords_3d,
    get_trajectory_rectangle_coords,
)


def test_interpolate_trajectory():
    trajectory = np.array([[0, 0], [1, 1], [2, 0]])

    # Test with samples = 1
    expected_output_1 = np.array(
        [[0, 0], [0.5, 0.5], [1, 1], [1.5, 0.5], [2, 0]]
    )
    output_1 = interpolate_trajectory(trajectory, samples=1)
    np.testing.assert_array_almost_equal(output_1, expected_output_1)

    # Test with samples = 2
    expected_output_2 = np.array(
        [
            [0, 0],
            [0.33333334, 0.33333334],
            [0.66666667, 0.66666667],
            [1, 1],
            [1.33333334, 0.66666667],
            [1.66666667, 0.33333334],
            [2, 0],
        ]
    )
    output_2 = interpolate_trajectory(trajectory, samples=2)
    np.testing.assert_array_almost_equal(output_2, expected_output_2)


def test_interpolate_trajectory_3D():
    trajectory = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])

    # Test with samples = 1
    expected_output_1 = np.array(
        [[0, 0, 0], [0.5, 0.5, 0.5], [1, 1, 1], [1.5, 1.5, 1.5], [2, 2, 2]]
    )
    output_1 = interpolate_trajectory_3D(trajectory, samples=1)
    np.testing.assert_array_almost_equal(output_1, expected_output_1)


def test_get_trajectory_rectangles_coords_3d():
    Pi = np.array([1, 0, 1, 1])
    Pj = np.array([2, 0, 2, 1])
    width = 1.0

    # Expect four rectangle corners in the same 3D space with width 1.0
    output = get_trajectory_rectangles_coords_3d(Pi, Pj, width)
    assert output.shape == (4, 4)
    assert np.all(output[:, 1] == Pi[1])  # y coordinate should be unchanged
    assert np.all(output[:, 3] == Pi[3])  # w coordinate should be unchanged


def test_get_trajectory_rectangle_coords():
    x_i, y_i, x_j, y_j = 1.0, 1.0, 4.0, 1.0
    width = 1.0

    # Manually calculated rectangle coordinates
    expected_output = np.array(
        [
            [1.381966, -0.118034],
            [1.381966, 2.118034],
            [3.618034, 2.118034],
            [3.618034, -0.118034],
        ]
    )

    output = get_trajectory_rectangle_coords(x_i, y_i, x_j, y_j, width)
    np.testing.assert_array_almost_equal(output, expected_output)


def test_exceptions():
    # Test for empty input trajectory
    with pytest.raises(AssertionError):
        interpolate_trajectory(np.array([]), samples=1)


if __name__ == "__main__":
    pytest.main()

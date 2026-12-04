"""
Test cases for simplified trajectory visualization functions.
"""

import pytest
import numpy as np
import os
import tempfile
import shutil

from robotics_visualisation.simple_trajectory import (
    plot_3D_trajectory,
    create_concentric_circles,
    plot_concentric_circles,
)
from robotics_visualisation.camera import estimate_intrinsics


@pytest.fixture
def sample_image():
    """Create a sample white image for testing."""
    return np.ones((200, 300, 3), dtype=np.uint8) * 255


@pytest.fixture
def sample_3d_trajectory():
    """Create a sample 3D trajectory for testing."""
    # Simple straight line trajectory along z-axis
    z_values = np.arange(1, 10, 1.0)
    x_values = np.zeros_like(z_values)
    y_values = np.zeros_like(z_values)
    return np.column_stack((x_values, y_values, z_values))


@pytest.fixture
def camera_matrices():
    """Create sample camera matrices for testing."""
    # Basic camera parameters
    height, width = 200, 300
    fov_x, fov_y = 60, 45

    # Camera positioned slightly above ground looking forward
    intrinsic_matrix = estimate_intrinsics(
        fov_x=fov_x, fov_y=fov_y, height=height, width=width
    )

    extrinsic_matrix = np.array(
        [
            [1, 0, 0, 0],  # No horizontal offset
            [0, 1, 0, -1.5],  # 1.5m above ground
            [0, 0, 1, 0],  # No forward offset
            [0, 0, 0, 1],
        ]
    )

    return {"intrinsic": intrinsic_matrix, "extrinsic": extrinsic_matrix}


def test_plot_3D_trajectory_basic(
    sample_image, sample_3d_trajectory, camera_matrices
):
    """Test basic functionality of plot_3D_trajectory."""
    result = plot_3D_trajectory(
        frame_img=sample_image,
        trajectory_3D=sample_3d_trajectory,
        intrinsic_matrix=camera_matrices["intrinsic"],
        extrinsic_matrix=camera_matrices["extrinsic"],
        color=(0, 255, 0),
        draw_line=True,
        interpolation_samples=1,
        thickness=2,
    )

    # Result should be a numpy array with same shape as input
    assert isinstance(result, np.ndarray)
    assert result.shape == sample_image.shape

    # Result should have some green pixels (not identical to input)
    assert not np.array_equal(result, sample_image)

    # Check that some pixels were colored green
    green_pixels = np.sum(np.all(result == (0, 255, 0), axis=2))
    assert green_pixels > 0, "No green pixels found in output image"


def test_plot_3D_trajectory_input_validation(sample_image, camera_matrices):
    """Test input validation of plot_3D_trajectory."""
    # Test with invalid trajectory shape
    with pytest.raises(ValueError):
        plot_3D_trajectory(
            sample_image,
            np.array([[1, 2]]),  # Missing z dimension
            camera_matrices["intrinsic"],
            camera_matrices["extrinsic"],
        )

    # Test with invalid intrinsic matrix
    with pytest.raises(ValueError):
        plot_3D_trajectory(
            sample_image,
            np.array([[1, 2, 3]]),
            np.eye(2),  # Wrong shape
            camera_matrices["extrinsic"],
        )

    # Test with invalid extrinsic matrix
    with pytest.raises(ValueError):
        plot_3D_trajectory(
            sample_image,
            np.array([[1, 2, 3]]),
            camera_matrices["intrinsic"],
            np.eye(3),  # Wrong shape
        )


def test_plot_3D_trajectory_empty_trajectory(sample_image, camera_matrices):
    """Test plot_3D_trajectory with empty trajectory."""
    empty_trajectory = np.zeros((0, 3))
    result = plot_3D_trajectory(
        sample_image,
        empty_trajectory,
        camera_matrices["intrinsic"],
        camera_matrices["extrinsic"],
    )

    # Should return image unchanged if no points to plot
    assert np.array_equal(result, sample_image)


def test_plot_3D_trajectory_points_behind_camera(
    sample_image, camera_matrices
):
    """Test plot_3D_trajectory with points behind camera."""
    # Create trajectory with points behind camera (negative z)
    behind_trajectory = np.array(
        [
            [0, 0, -5],
            [0, 0, -3],
            [0, 0, -1],
            [0, 0, 1],  # Only this point is in front
        ]
    )

    result = plot_3D_trajectory(
        sample_image,
        behind_trajectory,
        camera_matrices["intrinsic"],
        camera_matrices["extrinsic"],
    )

    # Should only draw points in front of camera
    # Count how many green points appear (should only be from the one point in front)
    green_pixels = np.sum(np.all(result == (0, 255, 0), axis=2))
    assert green_pixels == 0, "No green pixels should be plotted"


def test_create_concentric_circles():
    """Test creation of concentric circles."""
    # Test with single radius
    circles = create_concentric_circles([5])
    assert len(circles) == 1
    assert circles[0].shape[1] == 3  # 3D points
    assert circles[0].shape[0] >= 16  # At least minimum number of points

    # Test with multiple radii
    circles = create_concentric_circles([1, 2, 3])
    assert len(circles) == 3

    # Test that circles have correct radii
    for i, circle in enumerate(circles):
        # Calculate radius from x and z coordinates (y should be 0)
        radius = np.sqrt(circle[:, 0] ** 2 + circle[:, 2] ** 2)
        assert np.allclose(radius, i + 1, rtol=1e-2)
        assert np.allclose(circle[:, 1], 0)  # y should be 0


def test_plot_concentric_circles_basic(sample_image, camera_matrices):
    """Test basic functionality of plot_concentric_circles."""
    result = plot_concentric_circles(
        sample_image,
        camera_matrices["intrinsic"],
        camera_matrices["extrinsic"],
        y_height=0.0,
        min_radius=2,
        max_radius=5,
        color=(0, 0, 255),
        thickness=1,
        use_cache=False,
    )

    # Result should be a numpy array with same shape as input
    assert isinstance(result, np.ndarray)
    assert result.shape == sample_image.shape

    # Result should have some blue pixels (not identical to input)
    assert not np.array_equal(result, sample_image)

    # Check that some pixels were colored blue
    blue_pixels = np.sum(np.all(result == (0, 0, 255), axis=2))
    assert blue_pixels > 0, "No blue pixels found in output image"


@pytest.fixture
def temp_cache_dir():
    """Create a temporary directory for cache testing."""
    original_cache_dir = os.environ.get("HOME", "")
    temp_dir = tempfile.mkdtemp()

    # Set HOME to temp dir so cache uses this location
    os.environ["HOME"] = temp_dir

    yield temp_dir

    # Restore original HOME
    if original_cache_dir:
        os.environ["HOME"] = original_cache_dir

    # Clean up
    shutil.rmtree(temp_dir)


def test_plot_concentric_circles_caching(
    sample_image, camera_matrices, temp_cache_dir
):
    """Test that caching works for plot_concentric_circles."""
    # First call should create cache
    result1 = plot_concentric_circles(
        sample_image,
        camera_matrices["intrinsic"],
        camera_matrices["extrinsic"],
        y_height=0.0,
        min_radius=2,
        max_radius=5,
        color=(0, 0, 255),
        use_cache=True,
    )

    # Second call should use cache
    result2 = plot_concentric_circles(
        sample_image,
        camera_matrices["intrinsic"],
        camera_matrices["extrinsic"],
        y_height=0.0,
        min_radius=2,
        max_radius=5,
        color=(0, 0, 255),
        use_cache=True,
    )

    # Results should be identical
    assert np.array_equal(result1, result2)

    # Cache directory should exist and contain at least one file
    cache_dir = os.path.join(temp_cache_dir, ".cache", "robotics_visualisation")
    assert os.path.exists(cache_dir)
    assert len(os.listdir(cache_dir)) > 0


def test_plot_concentric_circles_different_colors(
    sample_image, camera_matrices
):
    """Test that different colors produce different outputs."""
    blue_result = plot_concentric_circles(
        sample_image,
        camera_matrices["intrinsic"],
        camera_matrices["extrinsic"],
        y_height=0.0,
        color=(0, 0, 255),
        use_cache=False,
    )

    red_result = plot_concentric_circles(
        sample_image,
        camera_matrices["intrinsic"],
        camera_matrices["extrinsic"],
        y_height=0.0,
        color=(255, 0, 0),
        use_cache=False,
    )

    # Results should not be identical
    assert not np.array_equal(blue_result, red_result)

    # Blue result should have blue pixels
    blue_pixels = np.sum(np.all(blue_result == (0, 0, 255), axis=2))
    assert blue_pixels > 0

    # Red result should have red pixels
    red_pixels = np.sum(np.all(red_result == (255, 0, 0), axis=2))
    assert red_pixels > 0


def test_plot_concentric_circles_different_heights(
    sample_image, camera_matrices
):
    """Test that different heights produce different outputs."""
    result1 = plot_concentric_circles(
        sample_image,
        camera_matrices["intrinsic"],
        camera_matrices["extrinsic"],
        y_height=0.0,
        color=(0, 255, 0),
        use_cache=False,
    )

    result2 = plot_concentric_circles(
        sample_image,
        camera_matrices["intrinsic"],
        camera_matrices["extrinsic"],
        y_height=1.0,  # Different height
        color=(0, 255, 0),  # Same color
        use_cache=False,
    )

    # Results should not be identical
    assert not np.array_equal(result1, result2)

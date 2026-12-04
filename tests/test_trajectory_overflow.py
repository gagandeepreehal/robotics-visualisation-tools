import pytest
import numpy as np
import cv2
from robotics_visualisation.trajectory import plot_steering_trajectory
from robotics_visualisation.camera import apply_transform, project_world_cam_to_image


@pytest.fixture
def problematic_inputs():
    # Create a test image
    frame_img = np.zeros((480, 640, 3), dtype=np.uint8)

    # Create a standard intrinsic matrix
    intrinsic_matrix = np.array(
        [[500, 0, 320], [0, 500, 240], [0, 0, 1]]  # fx, 0, cx  # 0, fy, cy
    )

    # Create an extrinsic matrix (camera looking slightly downward)
    extrinsic_matrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 0.866, -0.5, 1],  # 30 degree rotation around X
            [0, 0.5, 0.866, 0],
            [0, 0, 0, 1],
        ]
    )

    # Problematic trajectory points
    trajectory = np.array(
        [
            [0, 0, 10],  # Normal point
            [0, 0, 0.001],  # Almost zero Z - will cause huge projection values
            [0, 0, -5],  # Behind camera - negative Z
            [1000, 0, 0.1],  # Far point with small Z - will cause overflow
        ]
    )

    return {
        "frame_img": frame_img,
        "intrinsic_matrix": intrinsic_matrix,
        "extrinsic_matrix": extrinsic_matrix,
        "trajectory": trajectory,
    }


def test_trajectory_projection_overflow(problematic_inputs):
    """Test that trajectory projection handles edge cases without errors"""

    # Transform 3D points to camera space
    trajectory_3D_cam = apply_transform(
        problematic_inputs["trajectory"],
        problematic_inputs["extrinsic_matrix"],
    )

    # Project to 2D
    trajectory_2D = project_world_cam_to_image(
        trajectory_3D_cam, problematic_inputs["intrinsic_matrix"]
    )

    # Check for invalid values in projection
    assert np.all(
        np.isfinite(trajectory_2D)
    ), "Projection resulted in inf/nan values"


def test_plot_steering_trajectory(problematic_inputs):
    """Test that plot_steering_trajectory handles edge cases gracefully"""

    result = plot_steering_trajectory(
        frame_img=problematic_inputs["frame_img"],
        trajectory=problematic_inputs["trajectory"],
        intrinsic_matrix=problematic_inputs["intrinsic_matrix"],
        extrinsic_matrix=problematic_inputs["extrinsic_matrix"],
        color=(0, 255, 0),
        line=True,
        thickness=2,
    )

    # Check that output image is valid
    assert isinstance(result, np.ndarray), "Result should be a numpy array"
    assert (
        result.shape == problematic_inputs["frame_img"].shape
    ), "Output shape should match input shape"
    assert result.dtype == np.uint8, "Output should be uint8"

    # Check that no vertical artifacts are present
    # This checks if there are any long vertical lines of the same color
    green_mask = (
        (result[:, :, 1] == 255)
        & (result[:, :, 0] == 0)
        & (result[:, :, 2] == 0)
    )
    vertical_lines = np.sum(green_mask, axis=0)  # Sum along vertical axis

    # No vertical line should span more than 50% of the image height
    max_allowed_height = problematic_inputs["frame_img"].shape[0] * 0.5
    assert np.all(
        vertical_lines < max_allowed_height
    ), "Detected potential unwanted vertical line artifacts"


def test_trajectory_bounds(problematic_inputs):
    """Test that all drawn points are within image bounds"""

    h, w = problematic_inputs["frame_img"].shape[:2]
    result = plot_steering_trajectory(
        frame_img=problematic_inputs["frame_img"].copy(),
        trajectory=problematic_inputs["trajectory"],
        intrinsic_matrix=problematic_inputs["intrinsic_matrix"],
        extrinsic_matrix=problematic_inputs["extrinsic_matrix"],
        color=(0, 255, 0),
        line=True,
        thickness=2,
    )

    # Find all green pixels
    green_pixels = np.where(
        (result[:, :, 1] == 255)
        & (result[:, :, 0] == 0)
        & (result[:, :, 2] == 0)
    )

    # Check that all drawn points are within bounds
    assert np.all(green_pixels[0] >= 0) and np.all(
        green_pixels[0] < h
    ), "Trajectory points drawn outside vertical bounds"
    assert np.all(green_pixels[1] >= 0) and np.all(
        green_pixels[1] < w
    ), "Trajectory points drawn outside horizontal bounds"

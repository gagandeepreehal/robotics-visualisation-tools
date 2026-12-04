import pytest
import numpy as np
import cv2
from robotics_visualisation.trajectory import (
    get_camera_trajectory_cropped,
    plot_steering_trajectory,
    plot_bev_trajectory,
    rotate_image,
    plot_carstate_frame,
    plot_trajectories,
    plot_trajectories_bev,
    plot_trajectories_image,
)
from robotics_visualisation.camera import estimate_intrinsics


@pytest.fixture
def sample_trajectory():
    return np.array([[0, 0], [1, 1], [2, 2], [3, 3]])


@pytest.fixture
def sample_image():
    return np.ones((100, 100, 3), dtype=np.uint8) * 255


def test_get_camera_trajectory_cropped(sample_trajectory):
    cropped_trajectory = get_camera_trajectory_cropped(
        sample_trajectory, (0, 0, 0)
    )
    assert (
        cropped_trajectory.shape[1] == 2
    )  # Ensuring 2D coordinates are retained
    assert np.array_equal(
        cropped_trajectory, sample_trajectory
    )  # In this case, the same points


def test_plot_steering_trajectory(sample_image, sample_trajectory):

    height, width = 256, 512
    fov_x = 60
    fov_y = 30
    offsets = (0.0, 1.5, 1.5)

    extrinsic_matrix = np.array(
        [
            [1, 0, 0, offsets[0]],
            [0, 1, 0, offsets[1]],
            [0, 0, 1, offsets[2]],
            [0, 0, 0, 1],
        ]
    )
    intrinsic_matrix = estimate_intrinsics(
        fov_x=fov_x,
        fov_y=fov_y,
        height=height,
        width=width,
    )

    output_image = plot_steering_trajectory(
        sample_image,
        sample_trajectory,
        intrinsic_matrix,
        extrinsic_matrix,
    )
    assert (
        output_image.shape == sample_image.shape
    )  # Ensure image shape remains unchanged
    assert isinstance(
        output_image, np.ndarray
    )  # Ensure output type is numpy array


def test_plot_bev_trajectory(sample_trajectory):
    output_image = plot_bev_trajectory(sample_trajectory, (200, 200))
    assert output_image.shape == (
        200,
        200,
        3,
    )  # Ensure image shape as specified
    assert isinstance(
        output_image, np.ndarray
    )  # Ensure output type is numpy array


def test_rotate_image(sample_image):
    rotated_image = rotate_image(sample_image, 45)
    assert (
        rotated_image.shape == sample_image.shape
    )  # Ensure image shape remains unchanged
    assert isinstance(
        rotated_image, np.ndarray
    )  # Ensure output type is numpy array


def test_plot_carstate_frame(sample_image):
    steering_gt = 10.0
    steering_pred = -10.0
    output_image = plot_carstate_frame(
        sample_image, steering_gt, steering_pred
    )
    assert (
        output_image.shape == sample_image.shape
    )  # Ensure image shape remains unchanged
    assert isinstance(
        output_image, np.ndarray
    )  # Ensure output type is numpy array
    assert isinstance(output_image, np.ndarray)


@pytest.fixture
def sample_trajectories():
    return [
        np.array([[0, 0], [1, 1], [2, 2], [3, 3]]),
        np.array([[0, 0], [-1, -1], [-2, -2], [-3, -3]]),
    ]


@pytest.fixture
def sample_colors():
    return [(0, 255, 0), (255, 0, 0)]


def test_get_camera_trajectory_cropped(sample_trajectory):
    cropped_trajectory = get_camera_trajectory_cropped(
        sample_trajectory, (0, 0, 0)
    )
    assert (
        cropped_trajectory.shape[1] == 2
    )  # Ensuring 2D coordinates are retained
    assert np.array_equal(
        cropped_trajectory, sample_trajectory
    )  # In this case, the same points


def test_plot_steering_trajectory(sample_image, sample_trajectory):

    height, width = 256, 512
    fov_x = 60
    fov_y = 30
    offsets = (0.0, 1.5, 1.5)

    extrinsic_matrix = np.array(
        [
            [1, 0, 0, offsets[0]],
            [0, 1, 0, offsets[1]],
            [0, 0, 1, offsets[2]],
            [0, 0, 0, 1],
        ]
    )
    intrinsic_matrix = estimate_intrinsics(
        fov_x=fov_x,
        fov_y=fov_y,
        height=height,
        width=width,
    )

    output_image = plot_steering_trajectory(
        sample_image,
        sample_trajectory,
        intrinsic_matrix,
        extrinsic_matrix,
    )
    assert (
        output_image.shape == sample_image.shape
    )  # Ensure image shape remains unchanged
    assert isinstance(
        output_image, np.ndarray
    )  # Ensure output type is numpy array


def test_plot_bev_trajectory(sample_trajectory):
    output_image = plot_bev_trajectory(sample_trajectory, (200, 200))
    assert output_image.shape == (
        200,
        200,
        3,
    )  # Ensure image shape as specified
    assert isinstance(
        output_image, np.ndarray
    )  # Ensure output type is numpy array


def test_rotate_image(sample_image):
    rotated_image = rotate_image(sample_image, 45)
    assert (
        rotated_image.shape == sample_image.shape
    )  # Ensure image shape remains unchanged
    assert isinstance(
        rotated_image, np.ndarray
    )  # Ensure output type is numpy array


def test_plot_carstate_frame(sample_image):
    steering_gt = 10.0
    steering_pred = -10.0
    output_image = plot_carstate_frame(
        sample_image, steering_gt, steering_pred
    )
    assert (
        output_image.shape == sample_image.shape
    )  # Ensure image shape remains unchanged
    assert isinstance(
        output_image, np.ndarray
    )  # Ensure output type is numpy array


def test_plot_trajectories_image(
    sample_image, sample_trajectories, sample_colors
):

    height, width = 256, 512
    fov_x = 60
    fov_y = 30
    offsets = (0.0, 1.5, 1.5)

    extrinsic_matrix = np.array(
        [
            [1, 0, 0, offsets[0]],
            [0, 1, 0, offsets[1]],
            [0, 0, 1, offsets[2]],
            [0, 0, 0, 1],
        ]
    )
    intrinsic_matrix = estimate_intrinsics(
        fov_x=fov_x,
        fov_y=fov_y,
        height=height,
        width=width,
    )

    output_image = plot_trajectories_image(
        sample_image,
        sample_trajectories,
        intrinsic_matrix,
        extrinsic_matrix,
        colors=sample_colors,
    )
    assert (
        output_image.shape == sample_image.shape
    )  # Ensure image shape remains unchanged
    assert isinstance(
        output_image, np.ndarray
    )  # Ensure output type is numpy array


def test_plot_trajectories_bev(sample_trajectories, sample_colors):
    output_image = plot_trajectories_bev(
        sample_trajectories, (200, 200), sample_colors
    )
    assert output_image.shape == (
        200,
        200,
        3,
    )  # Ensure image shape as specified
    assert isinstance(
        output_image, np.ndarray
    )  # Ensure output type is numpy array


def test_plot_trajectories(sample_image, sample_trajectories, sample_colors):

    height, width = 256, 512
    fov_x = 60
    fov_y = 30
    offsets = (0.0, 1.5, 1.5)

    extrinsic_matrix = np.array(
        [
            [1, 0, 0, offsets[0]],
            [0, 1, 0, offsets[1]],
            [0, 0, 1, offsets[2]],
            [0, 0, 0, 1],
        ]
    )
    intrinsic_matrix = estimate_intrinsics(
        fov_x=fov_x,
        fov_y=fov_y,
        height=height,
        width=width,
    )

    image_trajectory, bev_trajectory = plot_trajectories(
        sample_image,
        sample_trajectories,
        intrinsic_matrix,
        extrinsic_matrix,
        colors=sample_colors,
    )

    # Ensure image trajectory shape remains unchanged
    assert image_trajectory.shape == sample_image.shape
    assert isinstance(image_trajectory, np.ndarray)

    # Ensure BEV trajectory shape is as expected
    assert bev_trajectory.shape == (
        sample_image.shape[1],
        sample_image.shape[0],
        3,
    )
    assert isinstance(bev_trajectory, np.ndarray)

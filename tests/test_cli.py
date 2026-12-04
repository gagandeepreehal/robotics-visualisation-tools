import pytest
import numpy as np
import cv2

from robotics_visualisation.cli import (
    demo_bbox3d_frame,
    demo_trajectory_frame,
)


def test_demo_bbox3d_frame():
    img_bbox = np.zeros((256, 512, 3), dtype=np.uint8)
    img_bbox_bev = np.ones((256, 512, 3), dtype=np.uint8) * 255
    intrinsic_matrix = np.eye(3)
    theta = np.pi / 6

    result = demo_bbox3d_frame(
        img_bbox,
        img_bbox_bev,
        intrinsic_matrix,
        theta,
    )

    assert result is not None
    assert result.shape == (
        256,
        1024,
        3,
    )  # Check if the concatenated image has the expected size


def test_demo_trajectory_frame():
    img = np.zeros((256, 512, 3), dtype=np.uint8)
    trajectory = np.array([(i, i) for i in range(10)])
    color = (255, 0, 0)
    intrinsic_matrix = np.eye(3)
    extrinsic_matrix = np.eye(4)

    result = demo_trajectory_frame(
        img,
        trajectory,
        color,
        intrinsic_matrix,
        extrinsic_matrix,
    )

    assert result is not None
    assert result.shape == (
        256,
        1024,
        3,
    )  # Check if the concatenated image has the expected size


@pytest.fixture(scope="function")
def setup_main_params():
    height, width = 256, 512
    fov_x = 60
    fov_y = 30
    color = (255, 0, 0)
    offsets = (0.0, -1.5, -1.5)

    extrinsic_matrix = np.array(
        [
            [1, 0, 0, -offsets[0]],
            [0, 1, 0, -offsets[1]],
            [0, 0, 1, -offsets[2]],
            [0, 0, 0, 1],
        ]
    )

    return height, width, fov_x, fov_y, color, offsets, extrinsic_matrix


def test_main_loop(setup_main_params):
    height, width, fov_x, fov_y, color, offsets, extrinsic_matrix = (
        setup_main_params
    )

    # Mock or simulate the UI elements if needed
    iterations = 5  # instead of an infinite loop
    for _ in range(iterations):
        for theta in list(range(-20, 21, 1)) + list(range(20, -21, -1)):
            theta = np.deg2rad(theta)
            x, y = 0, 0
            trajectory = []
            for i in range(10):
                x, y = x + np.sin(i * theta), y + np.cos(i * theta)
                trajectory.append((x, y))
            trajectory = np.array(trajectory)

            intrinsic_matrix = np.eye(
                3
            )  # Simplifying the intrinsic matrix for testing

            img = np.zeros((height, width, 3), dtype=np.uint8)
            vis = demo_trajectory_frame(
                img,
                trajectory,
                color,
                intrinsic_matrix,
                extrinsic_matrix,
            )

            img_bbox = np.zeros((height, width, 3), dtype=np.uint8)
            img_bbox_bev = np.ones((height, width, 3), dtype=np.uint8) * 255

            vis_bev = demo_bbox3d_frame(
                img_bbox,
                img_bbox_bev,
                intrinsic_matrix,
                theta,
            )

            assert vis is not None
            assert vis.shape == (height, width * 2, 3)
            assert vis_bev is not None
            assert vis_bev.shape == (height, width * 2, 3)

            # Simulate pressing 'q' to exit
            if _ == iterations - 1:
                break


if __name__ == "__main__":
    pytest.main()

import pytest
import numpy as np
from robotics_visualisation.camera import (
    estimate_intrinsics,
    project_world_to_image,
    create_transform,
)


def test_estimate_intrinsics_typical():
    fov_x = 60.0
    fov_y = 45.0
    height = 1920
    width = 1080

    result = estimate_intrinsics(fov_x, fov_y, height, width)

    assert result.shape == (3, 3), "Intrinsic matrix should be 3x3"
    assert result.dtype == np.float16, "Matrix should be of type np.float16"
    assert np.isclose(result[0, 0], 935.5, atol=0.1), "Incorrect f_x"
    assert np.isclose(result[1, 1], 2318.0, atol=0.1), "Incorrect f_y"
    assert np.isclose(result[0, 2], width / 2.0, atol=0.1), "Incorrect c_x"
    assert np.isclose(result[1, 2], height / 2.0, atol=0.1), "Incorrect c_y"


def test_estimate_intrinsics_zero_fov():
    fov_x = 0.0
    fov_y = 0.0
    height = 1080
    width = 1920

    with pytest.raises(ZeroDivisionError):
        estimate_intrinsics(fov_x, fov_y, height, width)


def test_estimate_intrinsics_edge_case():
    fov_x = 180.0
    fov_y = 180.0
    height = 1
    width = 1

    result = estimate_intrinsics(fov_x, fov_y, height, width)

    assert np.isclose(result[0, 0], 0), "f_x should be 0"
    assert np.isclose(result[1, 1], 0), "f_y should be 0"
    assert result[0, 2] == 0.5, "c_x should be 0.5"
    assert result[1, 2] == 0.5, "c_y should be 0.5"


def test_project_world_to_image_typical():
    trajectory_3D = np.array([[1, 0, 3], [1, 0, 3]])
    size = trajectory_3D.shape[0]
    intrinsic_matrix = np.array(
        [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]], dtype=np.float32
    )
    extrinsic_matrix = np.eye(4, dtype=np.float32)

    result = project_world_to_image(
        trajectory_3D, intrinsic_matrix, extrinsic_matrix
    )

    assert result.shape == (size, 2), "Output should be (N, 2)"
    assert np.all(
        result[:, 0] <= 1920
    ), "X coordinates should be within image width"
    assert np.all(
        result[:, 1] <= 1080
    ), "Y coordinates should be within image height"


def test_project_world_to_image_invalid_intrinsic_matrix():
    trajectory_3D = np.array([[1, 2, 3]])
    intrinsic_matrix = np.array([[1000, 0], [0, 1000], [0, 0]])
    extrinsic_matrix = np.eye(4)

    with pytest.raises(ValueError):
        project_world_to_image(
            trajectory_3D, intrinsic_matrix, extrinsic_matrix
        )


def test_project_world_to_image_invalid_extrinsic_matrix():
    trajectory_3D = np.array([[1, 2, 3]])
    intrinsic_matrix = np.eye(3)
    extrinsic_matrix = np.eye(3)

    with pytest.raises(ValueError):
        project_world_to_image(
            trajectory_3D, intrinsic_matrix, extrinsic_matrix
        )


def test_project_world_to_image_trajectory_shape_mismatch():
    trajectory_3D = np.array([[1, 2], [3, 4], [5, 6]])
    intrinsic_matrix = np.eye(3)
    extrinsic_matrix = np.eye(4)

    with pytest.raises(ValueError):
        project_world_to_image(
            trajectory_3D, intrinsic_matrix, extrinsic_matrix
        )


def test_create_transform():
    x, y, z = 1, 2, 3
    roll, pitch, yaw = 0, 1, 2

    transformation = create_transform(x, y, z, roll, pitch, yaw)

    assert transformation.shape == (4, 4)


import pytest
import numpy as np
from robotics_visualisation.camera import project_world_to_image, project_image_to_world


def test_project_world_to_image():
    # Test case 1: Basic functionality
    points_3D = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    intrinsic_matrix = np.array([[100, 0, 200], [0, 100, 200], [0, 0, 1]])
    extrinsic_matrix = np.eye(4)

    result = project_world_to_image(
        points_3D, intrinsic_matrix, extrinsic_matrix
    )

    assert result.shape == (3, 2)
    np.testing.assert_allclose(result[0], [233.33, 266.67], rtol=1e-2)

    # Test case 2: Invalid intrinsic matrix shape
    with pytest.raises(ValueError):
        project_world_to_image(points_3D, np.eye(2), extrinsic_matrix)

    # Test case 3: Empty input
    empty_points = np.array([]).reshape(0, 3)
    result = project_world_to_image(
        empty_points, intrinsic_matrix, extrinsic_matrix
    )
    assert result.shape == (0, 2)

    # Test case 4: Large numbers
    large_points = np.array([[1e5, 2e5, 3e5], [4e5, 5e5, 6e5]])
    result = project_world_to_image(
        large_points, intrinsic_matrix, extrinsic_matrix
    )
    assert result.shape == (2, 2)


@pytest.fixture
def sample_data():
    # Sample 3D points
    points_3D = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    # Sample intrinsic matrix
    intrinsic_matrix = np.array([[1000, 0, 500], [0, 1000, 500], [0, 0, 1]])

    # Sample extrinsic matrix
    extrinsic_matrix = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    )

    return points_3D, intrinsic_matrix, extrinsic_matrix


def test_project_world_to_image(sample_data):
    points_3D, intrinsic_matrix, extrinsic_matrix = sample_data

    projected_points = project_world_to_image(
        points_3D, intrinsic_matrix, extrinsic_matrix
    )

    assert projected_points.shape == (3, 2)
    assert np.allclose(projected_points[0], [833.33, 1166.67], atol=1e-2)
    assert np.allclose(
        projected_points[1], [1166.66666667, 1333.33], atol=1e-2
    )
    assert np.allclose(
        projected_points[2], [1277.77777778, 1388.88888889], atol=1e-2
    )


def test_project_world_to_image_invalid_intrinsic():
    points_3D = np.array([[1, 2, 3]])
    invalid_intrinsic = np.eye(4)
    extrinsic_matrix = np.eye(4)

    with pytest.raises(ValueError):
        project_world_to_image(points_3D, invalid_intrinsic, extrinsic_matrix)


def test_project_image_to_world():
    image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    depth = np.random.rand(100, 100).astype(np.float32) * 10
    intrinsics = np.array([[500, 0, 50], [0, 500, 50], [0, 0, 1]])

    points, colors = project_image_to_world(image, depth, intrinsics)

    assert points.shape[0] == colors.shape[0]
    assert points.shape[1] == 3
    assert colors.shape[1] == 3
    assert np.all(points[:, 2] <= 10)  # Z values should be <= 10


def test_project_image_to_world_with_mask():
    image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    depth = np.random.rand(100, 100).astype(np.float32) * 10
    intrinsics = np.array([[500, 0, 50], [0, 500, 50], [0, 0, 1]])
    mask = np.random.choice([True, False], size=(100, 100))

    points, colors = project_image_to_world(
        image, depth, intrinsics, mask=mask
    )

    assert points.shape[0] == colors.shape[0]
    assert (
        points.shape[0] <= 10000
    )  # Should be less than or equal to total pixels


def test_project_image_to_world_and_back():
    # Define image dimensions
    # TODO: test w/ larger image sizes
    height, width = 3, 3

    # Create a sample image and depth map
    image = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    depth = np.random.uniform(1, 10, (height, width)).astype(np.float32)

    # Define camera parameters
    intrinsic_matrix = estimate_intrinsics(60, 60, height, width)
    extrinsic_matrix = np.eye(4)

    # Project image to world
    points_3D, colors = project_image_to_world(image, depth, intrinsic_matrix)

    # Project 3D points back to image
    points_2D = project_world_to_image(
        points_3D, intrinsic_matrix, extrinsic_matrix
    )

    # Round 2D points to nearest integer for pixel coordinates
    points_2D_rounded = np.round(points_2D).astype(int)

    # Create reconstructed image and depth map
    reconstructed_image = np.zeros_like(image)
    reconstructed_depth = np.zeros_like(depth)

    for (x, y), point_3D, color in zip(points_2D_rounded, points_3D, colors):
        if 0 <= y < height and 0 <= x < width:
            reconstructed_image[y, x] = color
            reconstructed_depth[y, x] = point_3D[2]

    print("image", (image.min(), image.max()), image.shape)
    # Compare original and reconstructed images
    # We'll use a mean absolute error threshold
    image_mae = np.mean(
        np.abs(image.astype(float) - reconstructed_image.astype(float))
    )
    assert image_mae < 0.5, f"Image MAE too high: {image_mae}"

    # Compare original and reconstructed depth maps
    # We'll use a relative error threshold
    depth_relative_error = np.mean(
        np.abs(depth - reconstructed_depth) / (depth + 1e-6)
    )
    assert (
        depth_relative_error < 0.05
    ), f"Depth relative error too high: {depth_relative_error}"

    return

    # Verify that non-zero pixels in reconstructed image/depth correspond to original projection
    non_zero_mask = (reconstructed_image.sum(axis=2) > 0) & (
        reconstructed_depth > 0
    )
    original_points = np.column_stack(np.where(non_zero_mask))
    reprojected_points = points_2D_rounded[non_zero_mask.flatten()]

    print(
        "Original Points:", original_points, original_points.shape
    )  # Debugging
    print(
        "Reprojected Points:", reprojected_points, reprojected_points.shape
    )  # Debugging

    assert np.allclose(original_points, reprojected_points, atol=1)

    # # Verify that non-zero pixels in reconstructed image/depth correspond to original projection
    # non_zero_mask = (reconstructed_image.sum(axis=2) > 0) & (
    #     reconstructed_depth > 0
    # )
    # original_points = np.column_stack([np.where(non_zero_mask)])
    # reprojected_points = points_2D_rounded[non_zero_mask.flatten()].T

    # assert np.allclose(original_points, reprojected_points, atol=1)

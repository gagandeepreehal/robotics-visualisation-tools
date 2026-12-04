import pytest
import numpy as np
from pydantic import ValidationError

# Import the necessary functions from your file
from robotics_visualisation.bbox3d import (
    draw_bbox3d_bev,
    draw_3d_box,
    project_3d,
    draw_transparent_polygon,
    get_polygon_grid,
    in_bounds,
    draw_line,
)


def test_in_bounds():
    # Test points within bounds
    assert in_bounds((10, 10), 100, 100) is True
    assert in_bounds((0, 0), 100, 100) is True
    assert in_bounds((99, 99), 100, 100) is True

    # Test points out of bounds
    assert in_bounds((100, 100), 100, 100) is False
    assert in_bounds((101, 10), 100, 100) is False
    assert in_bounds((10, 101), 100, 100) is False
    assert in_bounds((-1, 10), 100, 100) is False
    assert in_bounds((10, -1), 100, 100) is False

    # Test invalid types
    assert in_bounds(("a", 10), 100, 100) is False
    assert in_bounds((10, "b"), 100, 100) is False
    assert in_bounds((None, 10), 100, 100) is False
    assert in_bounds((10, None), 100, 100) is False
    assert in_bounds(("a", "b"), 100, 100) is False
    assert in_bounds((None, None), 100, 100) is False


@pytest.mark.parametrize(
    "v1,v2",
    [
        ((10, 20), "invalid_type"),  # v2 is not a tuple of floats
        ((10, 20), (30, "invalid_type")),  # v2 contains an invalid type
        ("invalid_type", (30, 40)),  # v1 is not a tuple of floats
        ((10, "invalid_type"), (30, 40)),  # v1 contains an invalid type
        ((10,), (30, 40)),  # v1 is not a proper tuple
        ((10, 20, 30), (40, 50, 60)),  # v1 and v2 are not 2D points
        (None, (30, 40)),  # v1 is None
        ((10, 20), None),  # v2 is None
    ],
)
def test_draw_line_invalid_input(v1, v2):
    # Create a dummy image
    im = np.zeros((100, 100, 3), dtype=np.uint8)

    # Clone the original image to compare after calling the function
    original_image = im.copy()

    with pytest.raises((ValidationError)):
        # Attempt to draw line with invalid inputs
        draw_line(im, v1, v2)

    # Since invalid input should not change the image, they should be identical
    assert np.array_equal(
        im, original_image
    ), f"Image data changed for invalid input v1={v1}, v2={v2}"


@pytest.mark.parametrize(
    "v1,v2",
    [
        ((np.nan, 20), (30, 40)),  # v1 contains NaN
        ((10, 20), (np.nan, 40)),  # v2 contains NaN
    ],
)
def test_draw_line_valid_input_no_crash(v1, v2):
    # Create a dummy image
    im = np.zeros((100, 100, 3), dtype=np.uint8)

    # Clone the original image to compare after calling the function
    original_image = im.copy()

    draw_line(im, v1, v2)

    # Since invalid input should not change the image, they should be identical
    assert np.array_equal(
        im, original_image
    ), f"Image data changed for invalid input v1={v1}, v2={v2}"


def test_project_3d_with_single_object():
    # Define example inputs
    intrinsic_matrix = np.eye(3)
    x3d = np.array([1.0])
    y3d = np.array([1.0])
    z3d = np.array([1.0])
    w3d = np.array([1.0])
    h3d = np.array([1.0])
    l3d = np.array([1.0])
    ry3d = np.array([np.pi / 4])

    # Call function
    verts3d, corners_3d = project_3d(
        intrinsic_matrix, x3d, y3d, z3d, w3d, h3d, l3d, ry3d, return_3d=True
    )

    # Check shapes
    assert verts3d.shape == (1, 4, 8)
    assert corners_3d.shape == (1, 4, 8)


def test_draw_3d_box():
    # Create a blank image
    height, width = (500, 500)
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Define example vertices
    verts = np.array(
        [[100, 100], [200, 100], [200, 200], [100, 200], [100, 100]]
    )

    # Call function
    draw_3d_box(img, verts, color=(255, 0, 0), thickness=2)

    # Check if lines are drawn by checking pixel values
    assert img[100, 100, 0] == 255  # Blue channel


def test_get_polygon_grid():
    # Create a blank image
    height, width = (10, 10)
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Define example polygon
    poly_verts = np.array([[2, 2], [7, 2], [7, 7], [2, 7]])

    # Call function
    grid = get_polygon_grid(img, poly_verts)

    # Check if the grid is properly created
    assert grid[2, 2] == False
    assert grid[7, 7] == True
    assert grid[0, 0] == False


def test_draw_bbox3d_bev():
    # Create a blank canvas
    height, width = (500, 500)
    canvas_bev = np.zeros((height, width, 3), dtype=np.uint8)

    # Define example inputs
    z3d = 1.0
    l3d = 4.0
    w3d = 2.0
    x3d = 3.0
    ry3d = 0.5

    # Call function
    draw_bbox3d_bev(
        canvas_bev, z3d, l3d, w3d, x3d, ry3d, color=(255, 0, 0), scale=10
    )

    # Check if something is drawn by ensuring some pixel values have changed
    assert np.any(canvas_bev != 0)


def test_draw_transparent_polygon():
    # Create a blank image
    height, width = (500, 500)
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Define example vertices
    verts = np.array(
        [[100, 100], [200, 100], [200, 200], [100, 200], [100, 100]]
    )

    # Call function
    draw_transparent_polygon(img, verts, blend=0.5, color=(0, 255, 0))

    # Check if the polygon was drawn
    assert np.any(img[100:200, 100:200, 1] != 0)  # Green channel


if __name__ == "__main__":
    pytest.main()

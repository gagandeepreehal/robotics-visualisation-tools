import pytest
import numpy as np
import cv2
from robotics_visualisation.telemetry import draw_steering_wheel


def test_draw_steering_wheel_basic():
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    result = draw_steering_wheel(img.copy(), 0)

    # Check if the image is modified
    assert not np.array_equal(img, result)

    # Check if the circle is drawn
    assert np.sum(result) > 0


def test_draw_steering_wheel_inplace():
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    result = draw_steering_wheel(img, 0)

    # Check if the image is modified
    assert np.array_equal(img, result)

    # Check if the circle is drawn
    assert np.sum(img) > 0


def test_draw_steering_wheel_angle():
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    angle = 45
    result = draw_steering_wheel(img.copy(), angle)

    # Check if the rotated radius is drawn correctly
    center = (150, 150)
    end_x = int(center[0] + 80 * np.sin(np.radians(angle)))
    end_y = int(center[1] + 80 * np.cos(np.radians(angle)))

    assert result[end_y, end_x].any() > 0


def test_draw_steering_wheel_custom_params():
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    center = (200, 200)
    radius = 100
    thickness = 5
    color = (0, 255, 0)

    result = draw_steering_wheel(
        img.copy(), 90, center, radius, thickness, color
    )

    # Check if the custom color is used
    assert (result == color).any()

    # Check if the circle is drawn with the correct radius
    assert np.sum(result[200, 300]) > 0  # Right edge of the circle


def test_draw_steering_wheel_return_type():
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    result = draw_steering_wheel(img.copy(), 0)

    assert isinstance(result, np.ndarray)
    assert result.shape == img.shape
    assert result.dtype == img.dtype


@pytest.mark.parametrize("angle", [-180, -90, 0, 90, 180, 270, 360])
def test_draw_steering_wheel_various_angles(angle):
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    result = draw_steering_wheel(img.copy(), angle)

    # Check if the image is modified for all angles
    assert not np.array_equal(img, result)


if __name__ == "__main__":
    pytest.main()

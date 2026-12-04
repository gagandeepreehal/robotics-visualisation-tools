import math
from typing import Tuple

import cv2
import numpy as np


def draw_steering_wheel(
    img: np.ndarray,
    theta: float,  # degrees
    center: Tuple[int, int] = (150, 150),  # px
    radius: int = 80,  # px
    thickness: int = 10,
    color: Tuple[int, int, int] = (255, 255, 255),  # px
) -> np.ndarray:
    """
    Draw a steering wheel on the image at a specified angle

    :param img: Input image on which to draw the steering wheel
    :type img: np.ndarray
    :param theta: Angle of the steering wheel in degrees
    :type theta: float
    :param center: Center coordinates of the steering wheel (x, y)
    :type center: Tuple[int, int]
    :param radius: Radius of the steering wheel in pixels
    :type radius: int
    :param thickness: Thickness of the lines in pixels
    :type thickness: int
    :param color: Color of the steering wheel (B, G, R)
    :type color: Tuple[int, int, int]
    :returns: Image with the drawn steering wheel
    :rtype: np.ndarray

    The function draws a steering wheel representation on the input image:
    - A circle at the specified center and radius
    - One horizontal line across the diameter
    - One perpendicular radius rotated to the specified angle
    """
    # Step 1: Draw the circle
    cv2.circle(img, center, radius, color, thickness)

    # Step 2: Draw the horizontal line across the diameter
    theta_rad = math.radians(theta)
    left_point = (
        int(center[0] + radius * math.sin(theta_rad + math.pi / 2)),
        int(center[1] + radius * math.cos(theta_rad + math.pi / 2)),
    )
    right_point = (
        int(center[0] + radius * math.sin(theta_rad - math.pi / 2)),
        int(center[1] + radius * math.cos(theta_rad - math.pi / 2)),
    )
    cv2.line(img, left_point, right_point, color, thickness)

    # Step 3: Calculate the end point of the rotated radius
    end_x = int(center[0] + radius * math.sin(theta_rad))
    end_y = int(center[1] + radius * math.cos(theta_rad))

    # Step 4: Draw the rotated radius
    cv2.line(img, center, (end_x, end_y), color, thickness)

    return img

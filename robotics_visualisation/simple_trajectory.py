"""
Simplified trajectory visualization utilities.

This module provides clean, focused functions for visualizing 3D
trajectories and  concentric circles in camera space.

Inspiration
trajectory plotting utils: https://github.com/AdityaNG/general-navigation/blob/306fd4eed07a54b0fbc5b6df0ecd1dc78f8ba497/general_navigation/models/model_utils.py  # noqa
"""

import hashlib
from typing import Dict, Tuple

import cv2
import numpy as np

from .cache import load_array, save_array
from .camera import apply_transform, project_world_cam_to_image
from .trajectory import create_concentric_circles
from .trajectory_utils import interpolate_trajectory_3D


def plot_points_on_image(
    frame_img: np.ndarray,
    points_2D: np.ndarray,  # Shape (N, 2)
    color: Tuple[int, int, int] = (0, 255, 0),
    draw_line: bool = True,
    thickness: int = 2,
) -> np.ndarray:
    """
    Plot 2D points onto an image, optionally connecting them with lines.

    Parameters:
        frame_img: Image to plot on
        points_2D: 2D points in image space, shape (N, 2)
        color: RGB color tuple for the points and lines
        draw_line: Whether to connect points with lines
        thickness: Thickness of points and lines

    Returns:
        Image with plotted points
    """
    # Create output image (don't modify input)
    result_img = frame_img.copy()
    h, w = result_img.shape[:2]

    # Draw points
    for i, (px, py) in enumerate(points_2D):
        # Skip invalid points
        if not (np.isfinite(px) and np.isfinite(py)):
            continue

        # Skip points outside image
        if not (0 <= px < w and 0 <= py < h):
            continue

        # Draw point
        point = (int(px), int(py))
        cv2.circle(result_img, point, thickness, color, -1)

        # Draw line to previous point if requested
        if draw_line and i > 0:
            prev_px, prev_py = points_2D[i - 1]

            # Skip if previous point is invalid or outside image
            if not (np.isfinite(prev_px) and np.isfinite(prev_py)):
                continue

            prev_point = (int(prev_px), int(prev_py))
            cv2.line(result_img, prev_point, point, color, thickness)

    return result_img


def plot_3D_trajectory(
    frame_img: np.ndarray,
    trajectory_3D: np.ndarray,  # Shape (N, 3)
    intrinsic_matrix: np.ndarray,  # Shape (3, 3)
    extrinsic_matrix: np.ndarray,  # Shape (4, 4)
    color: Tuple[int, int, int] = (0, 255, 0),
    draw_line: bool = False,
    thickness: int = 2,
    interpolation_samples: int = 0,
) -> np.ndarray:
    """
    Plot a 3D trajectory onto an image.

    Coordinate frames:
    - 3D world coordinates:
        x: horizontal right
        y: vertical down
        z: depth into the camera (forward)
    - Image coordinates:
        u: horizontal right (pixels)
        v: vertical down (pixels)

    Parameters:
        frame_img: Image to plot on
        trajectory_3D: 3D trajectory points, shape (N, 3)
        intrinsic_matrix: Camera intrinsic matrix (3x3)
        extrinsic_matrix: Camera extrinsic matrix (4x4)
        color: RGB color tuple for the trajectory
        draw_line: Whether to connect points with lines
        thickness: Thickness of points and lines

    Returns:
        Image with plotted trajectory
    """
    # Validate inputs
    if not (trajectory_3D.ndim == 2 and trajectory_3D.shape[1] == 3):
        raise ValueError(
            f"Trajectory must have shape (N, 3), got {trajectory_3D.shape}"
        )

    if intrinsic_matrix.shape != (3, 3):
        raise ValueError(
            f"Intrinsic matrix must have shape (3, 3), got {intrinsic_matrix.shape}"  # noqa
        )

    if extrinsic_matrix.shape != (4, 4):
        raise ValueError(
            f"Extrinsic matrix must have shape (4, 4), got {extrinsic_matrix.shape}"  # noqa
        )

    if draw_line:
        assert (
            interpolation_samples > 0
        ), "draw_line requires a supersampled trajectory"

    trajectory_3D = interpolate_trajectory_3D(
        trajectory_3D, samples=interpolation_samples
    )

    # Transform points to camera space
    trajectory_cam = apply_transform(trajectory_3D, extrinsic_matrix)

    # Filter points behind the camera
    in_front_mask = (
        trajectory_cam[:, 2] > 0.0
    )  # Small threshold to avoid near-zero z issues
    trajectory_cam_filtered = trajectory_cam[in_front_mask]

    if len(trajectory_cam_filtered) == 0:
        return frame_img.copy()  # Nothing to draw

    # Project 3D points to image
    trajectory_2D = project_world_cam_to_image(
        trajectory_cam_filtered, intrinsic_matrix
    )

    # Use the plot_points_on_image function to draw the points
    return plot_points_on_image(
        frame_img,
        trajectory_2D,
        color=color,
        draw_line=draw_line,
        thickness=thickness,
    )


# In-memory cache for circle images
_circle_cache: Dict[str, np.ndarray] = {}


def plot_concentric_circles(
    frame_img: np.ndarray,
    intrinsic_matrix: np.ndarray,
    extrinsic_matrix: np.ndarray,  # Shape (4, 4)
    y_height: float,
    min_radius: int = 6,
    max_radius: int = 18,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 1,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Plot concentric circles on an image at specified y-height.

    Parameters:
        frame_img: Image to plot on
        intrinsic_matrix: Camera intrinsic matrix (3x3)
        extrinsic_matrix: 3D transform matrix (4x4)
        y_height: Height in y-coordinate where circles should be placed
        min_radius: Minimum circle radius in meters
        max_radius: Maximum circle radius in meters
        color: RGB color tuple for the circles
        thickness: Line thickness for circles
        use_cache: Whether to use caching for performance

    Returns:
        Image with plotted concentric circles
    """
    global _circle_cache

    h, w = frame_img.shape[:2]
    result_img = frame_img.copy()

    if use_cache:
        # Create cache key from parameters
        cache_key = hashlib.md5(
            str(
                (
                    frame_img.shape,
                    np.round(intrinsic_matrix, 3).tobytes(),
                    (min_radius, max_radius),
                    round(y_height, 3),
                    thickness,
                )
            ).encode()
        ).hexdigest()

        # Check in-memory cache
        if cache_key in _circle_cache:
            circle_mask = _circle_cache[cache_key]
            result_img[circle_mask] = color
            return result_img

        circle_mask = load_array(cache_key)
        if circle_mask is not None:
            _circle_cache[cache_key] = circle_mask
            result_img[circle_mask] = color
            return result_img

    # Create circles and temporary image for mask
    circles = create_concentric_circles(
        list(range(min_radius, max_radius)),
    )
    circle_img = np.zeros_like(frame_img)

    inv_extrinsic_matrix = np.linalg.inv(extrinsic_matrix)

    # Plot each circle
    for circle in circles:
        # Set y-coordinate to desired height
        circle_3d = circle.copy()
        circle_3d[:, 1] = y_height

        # Draw circle on temporary image
        circle_img = plot_3D_trajectory(
            frame_img=circle_img,
            trajectory_3D=circle_3d,
            intrinsic_matrix=intrinsic_matrix,
            extrinsic_matrix=inv_extrinsic_matrix,
            color=(255, 255, 255),
            draw_line=True,
            thickness=thickness,
            interpolation_samples=1,
        )

    forward_line = []
    for i in range(min_radius, max_radius):
        forward_line.append([0, y_height, i])
    forward_line_np = np.array(forward_line)

    # Draw forward line on temporary image
    circle_img = plot_3D_trajectory(
        frame_img=circle_img,
        trajectory_3D=forward_line_np,
        intrinsic_matrix=intrinsic_matrix,
        extrinsic_matrix=inv_extrinsic_matrix,
        color=(255, 255, 255),
        draw_line=True,
        thickness=thickness,
        interpolation_samples=1,
    )

    # Create mask from circle image
    circle_mask = np.all(circle_img == (255, 255, 255), axis=2)

    # Cache the mask if requested
    if use_cache:
        _circle_cache[cache_key] = circle_mask
        save_array(cache_key, circle_mask)

    # Apply mask to result image
    result_img[circle_mask] = color

    return result_img

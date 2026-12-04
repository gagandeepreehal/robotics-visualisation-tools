"""

trajectory plotting utils: https://github.com/AdityaNG/general-navigation/blob/306fd4eed07a54b0fbc5b6df0ecd1dc78f8ba497/general_navigation/models/model_utils.py  # noqa
"""

import hashlib
import os
from typing import Dict, List, Optional, Tuple, cast

import cv2
import numpy as np

from .cache import load_array, save_array
from .camera import apply_transform, project_world_cam_to_image
from .trajectory_utils import (
    get_trajectory_rectangles_coords_3d,
    interpolate_trajectory,
    interpolate_trajectory_3D,
)


def get_camera_trajectory_cropped(
    trajectory: np.ndarray,
    offsets: Tuple[float, float, float] = (0.0, 5.0, 3.0),
) -> np.ndarray:
    """
    Coordinate Frames:
        3D:
            x: horizontal plane
            y: vertical into the ground
            z: depth into the camera
        2D Image:
            px: x axis
            py: y axis
        2D Trajectory:
            xt -> x
            yt -> z
            height -> y

      Plots a trajectory onto a given frame image.
    """
    # trajectory_3D is (N,3)
    trajectory_3D = np.array(
        [
            trajectory[:, 0],
            np.zeros_like(trajectory[:, 0]),
            trajectory[:, 1],
        ]
    ).T

    extrinsics = np.array(
        [
            [1, 0, 0, -offsets[0]],
            [0, 1, 0, -offsets[1]],
            [0, 0, 1, -offsets[2]],
            [0, 0, 0, 1],
        ]
    )

    trajectory_3D_transformed = apply_transform(trajectory_3D, extrinsics)

    behind_cam = trajectory_3D_transformed[:, 2] < 0.0

    trajectory_3D = trajectory_3D[~behind_cam]

    trajectory_cropped = trajectory[~behind_cam]

    return trajectory_cropped


def create_concentric_circles(
    radii: List[float], points_per_meter: float = 10.0
) -> List[np.ndarray]:
    """
    Create a list of concentric circles in the x-z plane.

    Parameters:
        radii: List of circle radii (in meters)
        points_per_meter: Density of points along circle circumference

    Returns:
        List of circles, each a numpy array of shape (N, 3) containing
        3D points
    """
    circles = []

    for radius in radii:
        # Calculate points needed for sufficient density
        circumference = 2 * np.pi * radius
        num_points = max(32, int(np.ceil(circumference * points_per_meter)))

        # Generate evenly spaced angles
        angles = np.linspace(-np.pi, np.pi, num_points, endpoint=False)

        # Create circle points (in x-z plane, y=0)
        x = radius * np.cos(angles)
        z = radius * np.sin(angles)
        y = np.zeros_like(x)

        # Combine into array
        circle_points = np.column_stack((x, y, z))
        circles.append(circle_points)

    return circles


# Global in-memory cache
__conc_circles_memory_cache: Dict[str, np.ndarray] = {}


def get_cached_frame_img_circles(
    frame_img: np.ndarray,
    intrinsic_matrix: np.ndarray,
    grid_range_img: Tuple[int, int],
    average_height: float,
    method: str,
):
    # Image shape
    shape = [int(i) for i in frame_img.shape]

    # Round intrinsic matrix to 3 decimals
    rounded_intrinsic_matrix = np.round(intrinsic_matrix, decimals=3)

    # Ensure grid_range_img is a tuple of ints
    grid_range_img_tuple = tuple(map(int, grid_range_img))

    # Round average height to 3 decimals
    rounded_average_height = round(average_height, 3)

    hash_args = (
        shape,
        rounded_intrinsic_matrix.tobytes(),
        grid_range_img_tuple,
        rounded_average_height,
        method,
    )
    hash_val = hashlib.md5(str(hash_args).encode()).hexdigest()

    if hash_val in __conc_circles_memory_cache:
        return __conc_circles_memory_cache[hash_val]

    frame_img_circles = load_array(hash_val)
    if frame_img_circles is None:
        intrinsic_matrix = np.array(intrinsic_matrix)
        frame_img_circles = np.zeros_like(frame_img)
        circles = create_concentric_circles(
            list(range(grid_range_img[0], grid_range_img[1])),
            1.0,
        )
        for circle in circles:
            circle[:, 1] = average_height
            plot_steering_trajectory(
                frame_img=frame_img_circles,
                trajectory=circle,
                intrinsic_matrix=intrinsic_matrix,
                extrinsic_matrix=np.eye(4),
                color=(255, 255, 255),
                method=method,
                track=False,
                line=True,
                draw_grid=False,
                interpolation_samples=0,
                thickness=1,
            )
        save_array(hash_val, frame_img_circles)

    __conc_circles_memory_cache[hash_val] = frame_img_circles
    return frame_img_circles


def plot_steering_trajectory(
    frame_img: np.ndarray,
    trajectory: np.ndarray,
    intrinsic_matrix: np.ndarray,
    extrinsic_matrix: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    method: str = "add_weighted",
    track: bool = False,
    line: bool = False,
    draw_grid: bool = False,
    grid_range_img: Tuple[int, int] = (6, 18),
    track_width: float = 1.5,
    interpolation_samples: int = 0,
    thickness: int = 2,
) -> np.ndarray:
    """
    Coordinate Frames:
        3D:
            x: horizontal plane
            y: vertical into the ground
            z: depth into the camera
        2D Image:
            px: x axis
            py: y axis
        2D Trajectory:
            xt -> x
            yt -> z
            height -> y

      Plots a trajectory onto a given frame image.
    """
    assert method in ("overlay", "mask", "add_weighted")

    h, w = frame_img.shape[:2]

    assert intrinsic_matrix.shape == (
        3,
        3,
    ), f"Incorrect shape: {intrinsic_matrix.shape}"

    assert extrinsic_matrix.shape == (
        4,
        4,
    ), f"Incorrect shape: {extrinsic_matrix.shape}"

    if trajectory.shape[1] == 2:
        # 2D input
        trajectory = interpolate_trajectory(
            trajectory, samples=interpolation_samples
        )

        # trajectory_3D is (N,3)
        trajectory_3D = np.array(
            [
                trajectory[:, 0],
                np.zeros_like(trajectory[:, 0]),
                trajectory[:, 1],
            ]
        ).T
    elif trajectory.shape[1] == 3:
        # 3D input
        # trajectory_3D is (N,3)
        trajectory_3D = interpolate_trajectory_3D(
            trajectory, samples=interpolation_samples
        )
    else:
        raise Exception(
            f"Trajectory must be 2D or 3D, got: {trajectory.shape}"
        )

    trajectory_3D_cam = apply_transform(trajectory_3D, extrinsic_matrix)
    trajectory_2D = project_world_cam_to_image(
        trajectory_3D_cam, intrinsic_matrix
    )
    trajectory_2D = cast(np.ndarray, trajectory_2D)

    rect_frame = np.zeros_like(frame_img)

    max_int16 = np.iinfo(np.int16).max
    min_int16 = np.iinfo(np.int16).min

    for point_index in range(1, trajectory_2D.shape[0]):
        px, py = trajectory_2D[point_index]
        px_p, py_p = trajectory_2D[point_index - 1]
        point_3D = trajectory_3D_cam[point_index]
        prev_point_3D = trajectory_3D_cam[point_index - 1]

        # Check for invalid values first
        if not (
            np.isfinite(px)
            and np.isfinite(py)
            and np.isfinite(px_p)
            and np.isfinite(py_p)
        ):
            continue

        # Not in uint16 range, can't plot
        if not (
            (min_int16 <= px <= max_int16) and (min_int16 <= py <= max_int16)
        ):
            continue

        # Check if current point is in image plane in float format
        in_range = (0 <= px_p < w) and (0 <= py_p < h)
        in_range_c = (0 <= px < w) and (0 <= py < h)
        in_front = (
            point_3D[2] > 0.1 and prev_point_3D[2] > 0.1
        )  # Add small threshold
        only_one_in_front = point_3D[2] > 0.1 and prev_point_3D[2] <= 0.1
        only_one_in_range = in_range_c and not in_range

        # Bound check before casting to avoid overflow
        # px = min(max(px, -1), w + 1)
        # py = min(max(py, -1), h + 1)
        # px_p = min(max(px_p, -1), w + 1)
        # py_p = min(max(py_p, -1), h + 1)

        # Now safe to cast to int
        px, py = int(px), int(py)
        px_p, py_p = int(px_p), int(py_p)

        if track and in_range:
            rect_coords_3D = get_trajectory_rectangles_coords_3d(
                point_3D, prev_point_3D, track_width
            )
            behind_cam_poly = rect_coords_3D[:, 2] < 0.0
            if behind_cam_poly.sum() == 0:
                rect_coords = project_world_cam_to_image(
                    rect_coords_3D,
                    intrinsic_matrix,
                )
                rect_coords = cast(np.ndarray, rect_coords)
                rect_coords = rect_coords.astype(np.int32)
                rect_frame = cv2.fillPoly(
                    rect_frame, pts=[rect_coords], color=color  # type: ignore
                )

        if line and in_range and in_front:
            frame_img = cv2.line(
                frame_img, (px_p, py_p), (px, py), color, thickness * 2
            )
            rect_frame = cv2.line(
                rect_frame, (px_p, py_p), (px, py), color, thickness * 2
            )

        if line and only_one_in_range and in_front:
            frame_img = cv2.line(
                frame_img, (px_p, py_p), (px, py), color, thickness * 2
            )
            rect_frame = cv2.line(
                rect_frame, (px_p, py_p), (px, py), color, thickness * 2
            )

        if line and only_one_in_front and point_index < 2:
            py_p = h + py_p
            frame_img = cv2.line(
                frame_img, (px_p, py_p), (px, py), color, thickness * 2
            )
            rect_frame = cv2.line(
                rect_frame, (px_p, py_p), (px, py), color, thickness * 2
            )

        if in_front and in_range_c:
            cv2.circle(frame_img, (px, py), thickness, color, -1)

    if method == "mask":
        mask = np.logical_and(
            rect_frame[:, :, 0] == color[0],
            rect_frame[:, :, 1] == color[1],
            rect_frame[:, :, 2] == color[2],
        )
        frame_img[mask] = color
    elif method == "overlay":
        frame_img += (0.2 * rect_frame).astype(np.uint8)
    elif method == "add_weighted":
        cv2.addWeighted(frame_img, 1.0, rect_frame, 0.5, 0.0, frame_img)

    if draw_grid:
        # When drawing grid, 0th point is taken to gauge camera height
        circles_height = trajectory_3D_cam[0, 1]
        frame_img_circles = get_cached_frame_img_circles(
            frame_img,
            intrinsic_matrix,
            grid_range_img,
            circles_height,
            method,
        )

        mask = np.logical_and(
            frame_img_circles[:, :, 0] == 255,
            frame_img_circles[:, :, 1] == 255,
            frame_img_circles[:, :, 2] == 255,
        )
        frame_img[mask] = color

    return frame_img


def plot_bev_trajectory(
    trajectory: np.ndarray,
    image_size: Tuple[int, int],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    grid_range: float = 20,  # meters
    line: bool = False,
    draw_grid_bev: bool = False,
    traj_plot: Optional[np.ndarray] = None,  # image to write to
) -> np.ndarray:
    """
    Plots out a trajectory in BEV space
    3D Trajectory:
        x: horizontal plane
        y: vertical into the ground
        z: depth into the camera
    2D Trajectory:
        x: horizontal plane
        y: depth into the camera
    """
    WIDTH, HEIGHT = image_size

    if traj_plot is None:
        traj_plot = np.ones((HEIGHT, WIDTH, 3), dtype=np.uint8) * 255
    else:
        assert (
            traj_plot.shape[:2] == image_size[::-1]
        ), f"Incorrect shape: {traj_plot.shape}, expected {image_size[::-1]}"

    if trajectory.shape[1] == 2:
        # 2D input

        Z = trajectory[:, 1]
        X = trajectory[:, 0]
    elif trajectory.shape[1] == 3:
        # 3D input

        Z = trajectory[:, 2]
        X = trajectory[:, 0]
    else:
        raise Exception(
            f"Trajectory must be 2D or 3D, got: {trajectory.shape}"
        )

    X_min, X_max = -grid_range, grid_range
    Z_min, Z_max = -0.1 * grid_range, grid_range
    X = (X - X_min) / (X_max - X_min)
    Z = (Z - Z_min) / (Z_max - Z_min)

    for traj_index in range(0, X.shape[0]):
        u = int(round(np.clip((X[traj_index] * (WIDTH - 1)), -1, WIDTH + 1)))
        v = int(round(np.clip((Z[traj_index] * (HEIGHT - 1)), -1, HEIGHT + 1)))
        u_p = int(
            round(np.clip((X[traj_index - 1] * (WIDTH - 1)), -1, WIDTH + 1))
        )
        v_p = int(
            round(np.clip((Z[traj_index - 1] * (HEIGHT - 1)), -1, HEIGHT + 1))
        )

        if u not in range(WIDTH) or v not in range(HEIGHT):
            continue

        cv2.circle(traj_plot, (u, v), thickness, color, -1)

        if line and traj_index > 0:
            cv2.line(traj_plot, (u_p, v_p), (u, v), color, thickness)

    if draw_grid_bev:
        # Horizontal lines
        for i in range(round(X_min), round(X_max), 1):
            p = (i - X_min) / (X_max - X_min)
            u = int(round(np.clip((p * (WIDTH - 1)), -1, WIDTH + 1)))
            v = 0
            u_p = u
            v_p = HEIGHT

            cv2.line(
                traj_plot, (u_p, v_p), (u, v), color, max(1, thickness // 4)
            )

        # Vertical lines
        for i in range(round(Z_min), round(Z_max), 1):
            p = (i - Z_min) / (Z_max - Z_min)
            u = 0
            v = int(round(np.clip((p * (HEIGHT - 1)), -1, HEIGHT + 1)))
            u_p = WIDTH
            v_p = v

            cv2.line(
                traj_plot, (u_p, v_p), (u, v), color, max(1, thickness // 4)
            )

    px = (0 - X_min) / (X_max - X_min)
    py = (0 - Z_min) / (Z_max - Z_min)
    u = int(round(np.clip((px * (WIDTH - 1)), -1, WIDTH + 1)))
    v = int(round(np.clip((py * (HEIGHT - 1)), -1, HEIGHT + 1)))
    cv2.circle(traj_plot, (u, v), thickness * 3, color, -1)

    traj_plot = cast(np.ndarray, cv2.flip(traj_plot, 0))
    return traj_plot


def rotate_image(image: np.ndarray, angle: float):
    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    result = cv2.warpAffine(
        image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR
    )
    return result


STEERING_IMG_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "media/steering.png")
)


def plot_carstate_frame(
    frame_img: np.ndarray,
    steering_gt: float = 0.0,
    steering_pred: float = 0.0,
    steering_img_path: str = STEERING_IMG_PATH,
) -> np.ndarray:

    frame_img_steering = np.zeros_like(frame_img)

    steering_dim = round(frame_img.shape[0] * 0.2)

    # Draw Steering GT
    assert os.path.isfile(
        steering_img_path
    ), f"File not found: {steering_img_path}"
    steering_img = cv2.imread(steering_img_path)
    steering_img = rotate_image(steering_img, round(steering_gt))
    x_steering_start = round(frame_img_steering.shape[0] * 0.1)
    y_steering_start = (
        (frame_img_steering.shape[1] // 2) - (steering_dim // 2) - steering_dim
    )
    frame_img_steering[
        x_steering_start : x_steering_start + steering_dim,
        y_steering_start : y_steering_start + steering_dim,
    ] = cv2.resize(steering_img, (steering_dim, steering_dim))
    frame_img = cv2.addWeighted(frame_img, 1.0, frame_img_steering, 2.5, 0.0)

    # Draw Steering Pred
    steering_img = cv2.imread(steering_img_path)
    steering_img = rotate_image(steering_img, round(steering_pred))
    x_steering_start = round(frame_img_steering.shape[0] * 0.1)
    y_steering_start = (
        (frame_img_steering.shape[1] // 2) - (steering_dim // 2) + steering_dim
    )
    frame_img_steering[
        x_steering_start : x_steering_start + steering_dim,
        y_steering_start : y_steering_start + steering_dim,
    ] = cv2.resize(steering_img, (steering_dim, steering_dim))
    frame_img = cv2.addWeighted(frame_img, 1.0, frame_img_steering, -2.5, 0.0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    fontScale = 0.4
    color = (255, 0, 0)
    thickness = 1

    frame_img = cv2.putText(
        frame_img,
        "steering_gt: " + str(round(steering_gt, 2)),
        (10, 15),
        font,
        fontScale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    frame_img = cv2.putText(
        frame_img,
        "steer_pred: " + str(round(steering_pred, 2)),
        (10, 25),
        font,
        fontScale,
        color,
        thickness,
        cv2.LINE_AA,
    )

    return frame_img


###############################################################################
# Batch trajectory plotting
###############################################################################


def plot_trajectories_image(
    frame_img: np.ndarray,
    trajectories: List[np.ndarray],
    intrinsic_matrix: np.ndarray,
    extrinsic_matrix: np.ndarray,
    colors: List[Tuple[int, int, int]] = [(0, 255, 0)],
    method: str = "add_weighted",
    track: bool = False,
    line: bool = False,
    draw_grid: bool = False,
    grid_range_img: Tuple[int, int] = (6, 18),
    track_width: float = 1.5,
    interpolation_samples: int = 0,
    thickness: int = 2,
) -> np.ndarray:
    assert len(trajectories) == len(
        colors
    ), "Each trajectory must have a corresponding color"

    for trajectory, color in zip(trajectories, colors):
        frame_img = plot_steering_trajectory(
            frame_img,
            trajectory,
            intrinsic_matrix,
            extrinsic_matrix,
            color=color,
            method=method,
            track=track,
            line=line,
            draw_grid=draw_grid,
            grid_range_img=grid_range_img,
            track_width=track_width,
            interpolation_samples=interpolation_samples,
            thickness=thickness,
        )
    return frame_img


def plot_trajectories_bev(
    trajectories: List[np.ndarray],
    image_size: Tuple[int, int],
    colors: List[Tuple[int, int, int]] = [(0, 255, 0)],
    thickness: int = 2,
    grid_range: float = 20,  # meters
    line: bool = False,
    draw_grid_bev: bool = False,
) -> np.ndarray:
    assert len(trajectories) == len(
        colors
    ), "Each trajectory must have a corresponding color"

    bev_img = np.ones((image_size[1], image_size[0], 3), dtype=np.uint8) * 255

    for trajectory, color in zip(trajectories, colors):
        bev_img = cast(np.ndarray, cv2.flip(bev_img, 0))
        bev_img = plot_bev_trajectory(
            trajectory,
            image_size,
            color=color,
            thickness=thickness,
            grid_range=grid_range,
            line=line,
            draw_grid_bev=draw_grid_bev,
            traj_plot=bev_img,
        )

    return bev_img


def plot_trajectories(
    frame_img: np.ndarray,
    trajectories: List[np.ndarray],
    intrinsic_matrix: np.ndarray,
    extrinsic_matrix: np.ndarray,
    colors: List[Tuple[int, int, int]] = [(0, 255, 0)],
    method: str = "add_weighted",
    track: bool = False,
    line: bool = False,
    draw_grid: bool = False,
    draw_grid_bev: bool = False,
    track_width: float = 1.5,
    interpolation_samples: int = 0,
    thickness: int = 2,
    thickness_bev: int = 2,
    grid_range: float = 20,
    grid_range_img: Tuple[int, int] = (6, 18),
) -> Tuple[np.ndarray, np.ndarray]:
    image_trajectory = plot_trajectories_image(
        frame_img,
        trajectories,
        intrinsic_matrix,
        extrinsic_matrix,
        colors=colors,
        method=method,
        track=track,
        line=line,
        draw_grid=draw_grid,
        track_width=track_width,
        interpolation_samples=interpolation_samples,
        thickness=thickness,
        grid_range_img=grid_range_img,
    )

    bev_trajectory = plot_trajectories_bev(
        trajectories,
        (frame_img.shape[1], frame_img.shape[0]),
        colors=colors,
        thickness=thickness_bev,
        grid_range=grid_range,
        line=line,
        draw_grid_bev=draw_grid_bev,
    )

    return image_trajectory, bev_trajectory

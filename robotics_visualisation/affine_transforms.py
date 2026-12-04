"""
2D <-> 3D Affine Transforms for image-trajectory dataset augmentation

https://github.com/AdityaNG/TrajNet/blob/dd26da7b552495de51e81ca311b58bc565a2057b/TrajNet/scripts/simulator_rl.py#L442-L458
https://github.com/AdityaNG/TrajNet/blob/dd26da7b552495de51e81ca311b58bc565a2057b/TrajNet/utils/trajectory.py#L72-L80
https://github.com/AdityaNG/TrajNet/blob/dd26da7b552495de51e81ca311b58bc565a2057b/TrajNet/utils/trajectory.py#L42-L69
"""

from typing import Tuple

import cv2
import numpy as np


def compute_m3d_numpy(
    M_2D: np.ndarray, intrinsic_matrix: np.ndarray  # 3x3
) -> np.ndarray:
    K = np.eye(4)
    K[:3, :3] = intrinsic_matrix
    K_inv = np.linalg.inv(K)

    M_2D_ext = np.eye(4)
    M_2D_ext[:3, :3] = M_2D

    M_3D = np.linalg.inv(K_inv @ M_2D_ext @ K)
    return M_3D


def compute_m3d_derived(
    M_2D: np.ndarray, intrinsic_matrix: np.ndarray  # 3x3
) -> np.ndarray:
    # fx, fy = intrinsic_matrix[0, 0], intrinsic_matrix[1, 1]
    cx, cy = intrinsic_matrix[0, 2], intrinsic_matrix[1, 2]

    a, b, c = M_2D[0]
    d, e, f = M_2D[1]
    g, h, i = M_2D[2]

    m11 = a - g * cx
    m12 = b - h * cx
    m13 = c - i * cx
    m14 = cx * (i - 1)

    m21 = d - g * cy
    m22 = e - h * cy
    m23 = f - i * cy
    m24 = cy * (i - 1)

    m31 = g
    m32 = h
    m33 = i
    m34 = 1 - i

    return np.array(
        [
            [m11, m12, m13, m14],
            [m21, m22, m23, m24],
            [m31, m32, m33, m34],
            [0, 0, 0, 1],
        ]
    )


def compute_m2d_numpy(
    M_3D: np.ndarray, intrinsic_matrix: np.ndarray  # 3x3
) -> np.ndarray:
    """
    Takes a 3D Affine transform as input (4x4)
    Returns the corresponding 2D affine transform of a camera in the scene
    Uses numpy to multiply the intrinsic matrix with the 3D transform

    Coordinate Frames:
    Camera Image 2D Coordinate Frame
    - x: Right
    - y: Down

    Camera 3D Coordinate Frame
    - x: Right
    - y: Down
    - z: Depth away from camera

    Args:
        M_3D (np.ndarray): A 4x4 numpy array representing the 3D affine \
            transformation matrix.
        intrinsic_matrix (np.ndarray): A 3x3 numpy array representing the \
            intrinsic matrix of the camera.

    Returns:
        np.ndarray: A 3x3 numpy array representing the corresponding \
            2D affine transformation.
    """
    K = np.eye(4)
    K[:3, :3] = intrinsic_matrix
    K_inv = np.linalg.inv(K)
    M_2D_full = K @ M_3D @ K_inv
    return M_2D_full[:3, :3]


def compute_m2d_derived(
    M_3D: np.ndarray, intrinsic_matrix: np.ndarray  # 3x3
) -> np.ndarray:
    """
    Takes a 3D Affine transform as input (4x4)
    Returns the corresponding 2D affine transform of a camera in the scene
    Uses a derived formula to generate the 2D transform from the 3D transform

    Coordinate Frames:
    Camera Image 2D Coordinate Frame
    - x: Right
    - y: Down

    Camera 3D Coordinate Frame
    - x: Right
    - y: Down
    - z: Depth away from camera

    Args:
        M_3D (np.ndarray): A 4x4 numpy array representing the 3D affine \
            transformation matrix.
        intrinsic_matrix (np.ndarray): A 3x3 numpy array representing the \
            intrinsic matrix of the camera.

    Returns:
        np.ndarray: A 3x3 numpy array representing the corresponding 2D \
            affine transformation.
    """
    fx, fy = intrinsic_matrix[0, 0], intrinsic_matrix[1, 1]
    cx, cy = intrinsic_matrix[0, 2], intrinsic_matrix[1, 2]

    m11, m12, m13, m14 = M_3D[0]
    m21, m22, m23, m24 = M_3D[1]
    m31, m32, m33, m34 = M_3D[2]

    a = m11 - m14 * cx + cx * m31 / fx - cx * m34 * cx / fx
    b = m12 * fx / fy - m14 * cx * cy / fy + cx * m32 / fy - cx * m34 * cy / fy
    c = fx * m13 - fx * m14 + cx * m33 - cx * m34 + cx
    d = m21 * fy / fx - m24 * cy * cx / fx + cy * m31 / fx - cy * m34 * cx / fx
    e = m22 - m24 * cy + cy * m32 / fy - cy * m34 * cy / fy
    f = fy * m23 - fy * m24 + cy * m33 - cy * m34 + cy
    g = m31 / fx - m34 * cx / fx
    h = m32 / fy - m34 * cy / fy
    i = m33 - m34

    return np.array([[a, b, c], [d, e, f], [g, h, i]])


def warp_y_2D(warp_y: float) -> np.ndarray:
    M_2D = np.array(
        [
            [1.0, warp_y, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return M_2D


def apply_affine_transform_on_image_and_trajectory(
    image: np.ndarray,
    trajectory: np.ndarray,
    M_2D: np.ndarray,
    intrinsic_matrix: np.ndarray,
    height: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Takes a 2D Affine transform as input (3x3) along with a trajectory
    Returns the image and trajectory after applying the transform

    Args:
        image (np.ndarray): Image
        trajectory (np.ndarray): List of 2D points
        M_2D (np.ndarray): 2D affine transform 3x3
        intrinsic_matrix (np.ndarray): Camera Intrinsics 3x3

    Returns:
        Tuple[np.ndarray, np.ndarray]: image, trajectory
    """
    # Compute 3D affine transform matrix
    M_3D = compute_m3d_numpy(M_2D, intrinsic_matrix)

    # Apply the transform to the trajectory in one line
    trajectory_homo = np.hstack(
        (
            trajectory[:, [0]] * 1,
            np.ones((trajectory.shape[0], 1)) * height,
            trajectory[:, [1]] * 1,
            np.ones((trajectory.shape[0], 1)),
        )
    )
    trajectory_transformed_homo = (np.linalg.inv(M_3D) @ trajectory_homo.T).T
    trajectory_transformed = np.hstack(
        (
            trajectory_transformed_homo[:, [0]],
            trajectory_transformed_homo[:, [2]],
        )
    )

    # Apply affine transform to the image
    image_transformed = cv2.warpAffine(
        image, M_2D[:2, :3], (image.shape[1], image.shape[0])
    )

    return image_transformed, trajectory_transformed


# Demo
def run_demo():
    from robotics_visualisation.camera import estimate_intrinsics
    from robotics_visualisation.cli import demo_bbox3d_frame, demo_trajectory_frame
    from robotics_visualisation.trajectory import get_camera_trajectory_cropped

    height, width = 256 * 2, 512 * 2
    fov_x = 60
    fov_y = 30
    color = (0, 0, 255)
    offsets = (0.0, 1.5, 1.5)

    extrinsic_matrix = np.array(
        [
            [1, 0, 0, offsets[0]],
            [0, 1, 0, offsets[1]],
            [0, 0, 1, offsets[2]],
            [0, 0, 0, 1],
        ]
    )

    theta = np.deg2rad(3)

    x, y = 0, 0
    trajectory = []
    for i in range(10):  # meters
        x, y = x + np.sin(i * theta), y + np.cos(i * theta)
        trajectory.append((x, y))
    trajectory = np.array(trajectory)

    trajectory = get_camera_trajectory_cropped(
        trajectory,
        offsets,
    )

    intrinsic_matrix = estimate_intrinsics(
        fov_x=fov_x,
        fov_y=fov_y,
        height=height,
        width=width,
    )

    img = np.ones((height, width, 3), dtype=np.uint8) * 120

    intrinsic_matrix_homo = np.zeros((4, 4))
    intrinsic_matrix_homo[:3, :3] = intrinsic_matrix

    img_bbox_bev = np.ones((height, width, 3), dtype=np.uint8) * 120

    vis_bev = demo_bbox3d_frame(
        img,
        img_bbox_bev,
        intrinsic_matrix,
        theta + np.pi / 4,
    )

    img = vis_bev[:height, :width, :]

    # Load a dummy RGB image
    # img = cv2.imread('path_to_your_image.jpg')
    if img is None:
        print("Error: Could not load image. Please check the file path.")
        return

    # exit()

    cv2.namedWindow("Warping Demo", cv2.WINDOW_NORMAL)

    bounds = 0.5

    while True:
        for i in list(np.arange(-bounds, bounds, 0.01)) + list(
            np.arange(bounds, -bounds, -0.01)
        ):

            M_2D = warp_y_2D(i)
            # M_3D = compute_m3d_numpy(M_2D, fx, fy, cx, cy)

            img_transformed, trajectory_transformed = (
                apply_affine_transform_on_image_and_trajectory(
                    img.copy(),
                    trajectory.copy(),
                    M_2D,
                    intrinsic_matrix,
                    offsets[1],
                )
            )

            vis = demo_trajectory_frame(
                img_transformed,
                trajectory_transformed,
                # trajectory,
                color,
                intrinsic_matrix,
                extrinsic_matrix,
            )

            img_transformed = vis[:height, :width, :]

            text = f"warp_y: [{str(round(i, 3))}]"
            cv2.putText(
                vis,
                text,
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2,
            )

            cv2.imshow("Warping Demo", vis)
            key = cv2.waitKey(100)

            if key == ord("q"):
                cv2.destroyAllWindows()
                exit()


if __name__ == "__main__":
    run_demo()

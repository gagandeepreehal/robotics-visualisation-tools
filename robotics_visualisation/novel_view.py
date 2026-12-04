from typing import Tuple

import cv2
import numpy as np

from .camera import project_image_to_world, project_world_to_image


def novel_view(
    image: np.ndarray,
    depth: np.ndarray,
    trajectory: np.ndarray,
    intrinsic_matrix: np.ndarray,
    transform_matrix: np.ndarray,
    inpaint_enabled: bool = True,
    blur_enabled: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Computes the novel view from the given transformation matrix.

    Args:
        image (np.ndarray): (HxWx3) uint8 RGB image.
        depth (np.ndarray): (HxW) float32 depth map in meters.
        trajectory (np.ndarray): (Nx2) meters BEV trajectory \
            [(x1,z1),...,(xn,zn)].
        intrinsic_matrix (np.ndarray): (3x3) camera intrinsic matrix.
        transform_matrix (np.ndarray): (4x4) 3D transform augmentation matrix.
        inpaint_enabled (bool): use cv2 to inpaint
        blur_enabled (bool): use cv2 to blur

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, float]: transformed \
            image, depth, trajectory and blank_area.
    """
    height, width = image.shape[:2]

    # Project image to 3D pointcloud
    points, colors = project_image_to_world(image, depth, intrinsic_matrix)

    # Add homogenous coordinate for transformation
    points_homo = np.hstack((points, np.ones((points.shape[0], 1))))

    # Apply the transformation matrix
    transformed_points_homo = (transform_matrix @ points_homo.T).T
    # Remove homogeneous coordinate
    transformed_points = transformed_points_homo[:, :3]

    # Project back to 2D image plane
    transformed_image_points_2D = project_world_to_image(
        transformed_points, intrinsic_matrix, np.eye(4)
    )

    # Round 2D points to nearest integer for pixel coordinates
    points_2D_rounded = np.round(transformed_image_points_2D).astype(int)

    # Reshape back into image dimensions
    img_points_x = points_2D_rounded[:, 0].reshape((height, width))
    img_points_y = points_2D_rounded[:, 1].reshape((height, width))
    new_depth = transformed_points[:, 2].reshape((height, width))

    # Interpolating colors and depths
    valid_mask = (
        (img_points_x >= 0)
        & (img_points_x < width)
        & (img_points_y >= 0)
        & (img_points_y < height)
        & (new_depth > 0)
    )
    valid_mask_flat = valid_mask.reshape((height * width))

    # Pre-filter data using valid_mask
    valid_points_2D_rounded = points_2D_rounded[valid_mask_flat]
    valid_transformed_points = transformed_points[valid_mask_flat]
    valid_colors = colors[valid_mask_flat]

    # Create reconstructed image and depth map
    transformed_image = np.zeros_like(image)
    transformed_depth = np.zeros_like(depth).astype(np.float32)

    # Vectorized pixel assignment (replacing the for loop)
    # Extract coordinates
    px_coords = valid_points_2D_rounded[:, 0]
    py_coords = valid_points_2D_rounded[:, 1]

    # Assign colors and depths using advanced indexing
    transformed_image[py_coords, px_coords] = valid_colors
    transformed_depth[py_coords, px_coords] = valid_transformed_points[:, 2]

    # Create mask for black pixels (holes that need filling)
    # Convert to grayscale to detect black pixels
    gray_transformed = cv2.cvtColor(transformed_image, cv2.COLOR_RGB2GRAY)
    mask = np.array(gray_transformed == 0).astype(np.uint8) * 255

    blank_area = np.sum(mask > 0) / (height * width)

    if inpaint_enabled:
        # Inpaint holes in the transformed image
        # Inpaint the image to fill holes
        if np.any(mask):  # Only inpaint if there are holes to fill
            transformed_image = cv2.inpaint(
                transformed_image,
                mask,
                inpaintRadius=3,
                flags=cv2.INPAINT_TELEA,
            )

        # Inpaint depth map as well
        depth_mask = (transformed_depth == 0).astype(np.uint8) * 255
        if np.any(depth_mask):
            # Convert depth to uint8 for inpainting, then convert back
            depth_normalized = cv2.normalize(  # type: ignore
                transformed_depth,
                None,
                0,
                255,
                cv2.NORM_MINMAX,
                dtype=cv2.CV_8U,
            )
            depth_inpainted = cv2.inpaint(
                depth_normalized,
                depth_mask,
                inpaintRadius=3,
                flags=cv2.INPAINT_TELEA,
            )
            # Convert back to original depth scale
            transformed_depth = depth_inpainted.astype(np.float32) * (
                np.max(transformed_depth) / 255.0
            )

    if blur_enabled:
        transformed_image = cv2.blur(transformed_image, (8, 8))

    # Apply the transform to the trajectory
    trajectory_homo = np.hstack(
        (
            trajectory[:, [0]],
            np.zeros((trajectory.shape[0], 1)),
            trajectory[:, [1]],
            np.ones((trajectory.shape[0], 1)),
        )
    )
    trajectory_transformed_homo = (transform_matrix @ trajectory_homo.T).T
    trajectory_transformed = trajectory_transformed_homo[:, [0, 2]]

    return (
        transformed_image,
        transformed_depth,
        trajectory_transformed,
        float(blank_area),
    )

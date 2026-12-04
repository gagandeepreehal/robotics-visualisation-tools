"""
Canonical camera transforms

Inspiration:
https://github.com/YvanYin/Metric3D/blob/main/training/mono/utils/transform.py
"""

from typing import Dict, Tuple

import cv2
import numpy as np

DEFAULT_CANONICAL_SPACE = dict(
    img_size=(512, 960),
    focal_length=1000.0,
)


def to_canonical(
    img: np.ndarray,
    label: np.ndarray,
    intrinsics: np.ndarray,
    canonical_space: Dict = DEFAULT_CANONICAL_SPACE,
    depth_range=(0, 1),
    depth_normalize=(0.3, 150),
    crop_size=(512, 1088),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    # Extract intrinsics
    fx, fy, cx, cy = intrinsics

    # Calculate scaling factor
    scale = canonical_space["focal_length"] / fx

    # Resize image and depth
    h, w = img.shape[:2]
    new_h, new_w = int(h * scale), int(w * scale)
    img_resized = cv2.resize(
        img, (new_w, new_h), interpolation=cv2.INTER_LINEAR
    )
    label_resized = cv2.resize(
        label, (new_w, new_h), interpolation=cv2.INTER_NEAREST
    )

    # Scale depth values
    label_resized = label_resized * scale

    # Normalize depth
    label_resized = (label_resized - depth_normalize[0]) / (
        depth_normalize[1] - depth_normalize[0]
    )
    label_resized = np.clip(label_resized, depth_range[0], depth_range[1])

    # Adjust intrinsics
    new_intrinsics = np.array(
        [
            canonical_space["focal_length"],
            canonical_space["focal_length"],
            cx * scale,
            cy * scale,
        ]
    )

    # Crop
    start_h = max(0, (new_h - crop_size[0]) // 2)
    start_w = max(0, (new_w - crop_size[1]) // 2)
    img_cropped = img_resized[
        start_h : start_h + crop_size[0], start_w : start_w + crop_size[1]
    ]
    label_cropped = label_resized[
        start_h : start_h + crop_size[0], start_w : start_w + crop_size[1]
    ]

    # Adjust intrinsics for crop
    new_intrinsics[2] -= start_w
    new_intrinsics[3] -= start_h

    # Pad to ensure dimensions are multiples of 32
    pad_h = (32 - img_cropped.shape[0] % 32) % 32
    pad_w = (32 - img_cropped.shape[1] % 32) % 32
    img_padded = cv2.copyMakeBorder(
        img_cropped, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0,)
    )
    label_padded = cv2.copyMakeBorder(
        label_cropped, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0,)
    )

    # Adjust intrinsics for padding
    new_intrinsics[2] += pad_w // 2
    new_intrinsics[3] += pad_h // 2

    return img_padded, label_padded, new_intrinsics


# Demo
def run_demo():
    from robotics_visualisation.camera import estimate_intrinsics
    from robotics_visualisation.cli import demo_bbox3d_frame, demo_trajectory_frame
    from robotics_visualisation.trajectory import get_camera_trajectory_cropped

    def interpolate_intrinsics(initial_intrinsics, final_intrinsics, factor):
        return initial_intrinsics * (1 - factor) + final_intrinsics * factor

    height, width = 512, 1088
    fov_x = 40
    fov_y = 20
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
    for i in range(10):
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
    vis = demo_trajectory_frame(
        img,
        trajectory,
        color,
        intrinsic_matrix,
        extrinsic_matrix,
    )

    img = vis[:height, :width, :]
    # img = vis[:width, :height, :]

    intrinsic_matrix_homo = np.zeros((4, 4))
    intrinsic_matrix_homo[:3, :3] = intrinsic_matrix

    img_bbox_bev = np.ones((height, width, 3), dtype=np.uint8) * 255

    vis_bev = demo_bbox3d_frame(
        img,
        img_bbox_bev,
        intrinsic_matrix_homo,
        theta + np.pi / 4,
    )

    img = vis_bev[:height, :width, :]

    # Load a dummy RGB image
    # img = cv2.imread('path_to_your_image.jpg')
    if img is None:
        print("Error: Could not load image. Please check the file path.")
        return

    # Create a dummy depth map (you may want to load a real one if available)
    # depth = np.random.rand(*img.shape[:2]).astype(np.float32)
    depth = img[:, :, 2].copy()

    # Set initial camera intrinsics (adjust these to match your image)
    initial_intrinsics = np.array(
        [
            intrinsic_matrix[0, 0],
            intrinsic_matrix[1, 1],
            img.shape[1] / 2,
            img.shape[0] / 2,
        ]
    )

    print("initial_intrinsics", initial_intrinsics)

    # Set canonical space parameters
    canonical_space = dict(
        img_size=(512, 960),
        focal_length=1000.0,
    )

    # Calculate final intrinsics
    final_intrinsics = to_canonical(
        img, depth, initial_intrinsics, canonical_space
    )[2]

    print("final_intrinsics", final_intrinsics)

    # exit()

    cv2.namedWindow("Canonical Transform Demo", cv2.WINDOW_NORMAL)

    while True:
        for i in list(range(101)) + list(range(100, 0, -1)):  # 0 to 100%
            scale_factor = i / 100.0

            # Interpolate intrinsics
            current_intrinsics = interpolate_intrinsics(
                initial_intrinsics, final_intrinsics, scale_factor
            )

            img_transformed, depth_transformed, new_intrinsics = to_canonical(
                img,
                depth,
                current_intrinsics,
                canonical_space,
            )

            # Normalize depth for visualization
            depth_vis = cv2.normalize(
                depth_transformed, None, 0, 255, cv2.NORM_MINMAX
            )
            depth_vis = cv2.applyColorMap(
                depth_vis.astype(np.uint8), cv2.COLORMAP_JET
            )

            # Combine RGB and depth visualization side by side
            combined = np.hstack((img_transformed, depth_vis))

            # Add text to show progress
            j = 100 - i
            text = f"Transform: {j}%"
            cv2.putText(
                combined,
                text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2,
            )

            def str_of(data):
                return str(round(data))

            initial_intrinsics_str = " ".join(map(str_of, initial_intrinsics))
            final_intrinsics_str = " ".join(map(str_of, final_intrinsics))
            text = (
                f"initial: [{initial_intrinsics_str}] -> "
                f"final: [{final_intrinsics_str}]"
            )
            cv2.putText(
                combined,
                text,
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2,
            )

            cv2.imshow("Canonical Transform Demo", combined)
            key = cv2.waitKey(100)

            if key == ord("q"):
                cv2.destroyAllWindows()
                exit()


if __name__ == "__main__":
    run_demo()

"""CLI interface for robotics_visualisation project

Demo script for the trajectory visualization
"""

import time
from typing import Tuple

import cv2
import numpy as np

from robotics_visualisation.bbox3d import draw_3d_box, draw_bbox3d_bev, project_3d
from robotics_visualisation.camera import estimate_intrinsics
from robotics_visualisation.trajectory import plot_trajectories


def demo_bbox3d_frame(
    img_bbox: np.ndarray,
    img_bbox_bev: np.ndarray,
    intrinsic_matrix: np.ndarray,
    theta: float,
) -> np.ndarray:
    x3d = 1.5
    y3d = 0.0
    z3d = 10.0
    w3d = 1.0
    h3d = 1.5
    l3d = 2.5
    ry3d = theta * 3

    verts_cur, _ = project_3d(
        intrinsic_matrix=intrinsic_matrix,
        x3d=x3d,
        y3d=y3d,
        z3d=z3d,
        w3d=w3d,
        h3d=h3d,
        l3d=l3d,
        ry3d=ry3d,
        return_3d=True,
    )
    draw_3d_box(
        img_bbox,
        verts_cur,
        color=(0, 0, 255),
        thickness=2,
    )
    draw_bbox3d_bev(
        img_bbox_bev,
        z3d=z3d,
        l3d=l3d,
        w3d=w3d,
        x3d=x3d,
        ry3d=ry3d,
        color=(0, 0, 255),
        scale=12,
        thickness=2,
        text=None,
    )

    vis_bev = np.hstack((img_bbox, img_bbox_bev))
    return vis_bev


def demo_trajectory_frame(
    img: np.ndarray,
    trajectory: np.ndarray,
    color: Tuple[int, int, int],
    intrinsic_matrix: np.ndarray,
    extrinsic_matrix: np.ndarray,
) -> np.ndarray:
    img_trajectory, bev_image = plot_trajectories(
        frame_img=img,
        trajectories=[trajectory],
        colors=[color],
        intrinsic_matrix=intrinsic_matrix,
        extrinsic_matrix=extrinsic_matrix,
        method="add_weighted",
        track=True,
        line=True,
        draw_grid=True,
        draw_grid_bev=True,
        track_width=1.5,
        grid_range=10,
        interpolation_samples=4,
        thickness=1,
        grid_range_img=(3, 9),
    )

    vis = np.hstack((img_trajectory, bev_image))
    return vis


def main(argv=None):  # pragma: no cover
    """
    The main function executes on commands:
    `python -m robotics_visualisation` and `$ robotics-visualise `.

    Demo script for the trajectory visualization
    """

    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Render synthetic trajectories and 3D boxes.")
    parser.add_argument("--output", type=Path, help="Write a PNG demo without opening a window.")
    args = parser.parse_args(argv)
    if args.output:
        img = np.full((360, 640, 3), 120, dtype=np.uint8)
        intrinsic = estimate_intrinsics(fov_x=90, fov_y=60, height=360, width=640)
        extrinsic = np.eye(4)
        extrinsic[1, 3] = 1.5
        trajectory = np.array([(0.04 * i * i, i + 2) for i in range(12)])
        rendered = demo_trajectory_frame(img, trajectory, (0, 255, 0), intrinsic, extrinsic)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), rendered):
            raise OSError(f"Could not write {args.output}")
        print(args.output)
        return

    use_fn_intrinsics = True
    height, width = 900, 1600
    fov_x = 110
    fov_y = 70
    color = (255, 0, 0)
    offsets = (0.0, 0.22 + 1.8, 0.75)

    extrinsic_matrix = np.array(
        [
            [1, 0, 0, offsets[0]],
            [0, 1, 0, offsets[1]],
            [0, 0, 1, offsets[2]],
            [0, 0, 0, 1],
        ]
    )

    while True:
        for theta in list(range(-20, 21, 1)) + list(range(20, -21, -1)):
            theta = np.deg2rad(theta)

            x, y = 0, 0
            trajectory = []
            for i in range(10):
                x, y = x + np.sin(i * theta), y + np.cos(i * theta)
                trajectory.append((x, y))
            trajectory = np.array(trajectory)

            if use_fn_intrinsics:
                intrinsic_matrix = estimate_intrinsics(
                    fov_x=fov_x,
                    fov_y=fov_y,
                    height=height,
                    width=width,
                )
            else:
                intrinsic_matrix = np.array(
                    [
                        [1.12363e03, 0.00000000e00, 971.3295],
                        [0.00000000e00, 1.1371e03, 527.6848],
                        [0.00000000e00, 0.00000000e00, 1.00000000e00],
                    ]
                )

            img = np.ones((height, width, 3), dtype=np.uint8) * 120
            start_time = time.time()
            vis = demo_trajectory_frame(
                img,
                trajectory,
                color,
                intrinsic_matrix,
                extrinsic_matrix,
            )
            end_time = time.time()
            time_duration = end_time - start_time
            fps = 1.0 / time_duration
            print("FPS", fps)

            img_bbox = np.ones((height, width, 3), dtype=np.uint8) * 120
            img_bbox_bev = np.ones((height, width, 3), dtype=np.uint8) * 255

            vis_bev = demo_bbox3d_frame(
                img_bbox,
                img_bbox_bev,
                intrinsic_matrix,
                theta,
            )

            cv2.imshow("trajectory", vis)
            cv2.imshow("bbox3d", vis_bev)
            key = cv2.waitKey(1)

            if key == ord("q"):
                exit()

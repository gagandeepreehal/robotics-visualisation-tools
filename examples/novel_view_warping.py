"""Warp a synthetic RGB-D scene on CPU, without external models or datasets."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from robotics_visualisation.camera import estimate_intrinsics
from robotics_visualisation.novel_view import novel_view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('novel_view.png'))
    args = parser.parse_args()
    height, width = 240, 320
    y, x = np.indices((height, width))
    image = np.stack((x % 256, y % 256, np.full_like(x, 100)), axis=-1).astype(np.uint8)
    depth = np.full((height, width), 10, dtype=np.float32)
    intrinsic = estimate_intrinsics(fov_x=90, fov_y=60, height=height, width=width)
    transform = np.eye(4)
    transform[0, 3] = 0.5
    trajectory = np.array([[0, 2], [0, 5], [0, 10]], dtype=float)
    warped, _, _, _ = novel_view(image, depth, trajectory, intrinsic, transform)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), np.hstack((image, warped))):
        raise OSError(f'Could not write {args.output}')
    print(args.output)


if __name__ == '__main__':
    main()

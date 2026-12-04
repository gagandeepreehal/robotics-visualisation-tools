import numpy as np
import pytest
import cv2
from robotics_visualisation.canonical_camera_transform import (
    to_canonical,
    DEFAULT_CANONICAL_SPACE,
)


def create_test_data(img_size=(480, 640), depth_value=5):
    """Helper function to create dummy images and depths"""
    img = np.random.rand(*img_size, 3).astype(np.float32) * 255
    depth = np.ones(img_size).astype(np.float32) * depth_value
    intrinsics = np.array(
        [1200.0, 1200.0, img_size[1] / 2, img_size[0] / 2], dtype=np.float32
    )
    return img, depth, intrinsics


def test_to_canonical_padding():
    img, label, intrinsics = create_test_data(img_size=(760, 1020))
    img_canon, label_canon, _ = to_canonical(img, label, intrinsics)

    pad_h = (32 - img_canon.shape[0] % 32) % 32
    pad_w = (32 - img_canon.shape[1] % 32) % 32

    assert img_canon.shape[0] % 32 == 0
    assert img_canon.shape[1] % 32 == 0
    assert label_canon.shape[0] % 32 == 0
    assert label_canon.shape[1] % 32 == 0


if __name__ == "__main__":
    pytest.main()

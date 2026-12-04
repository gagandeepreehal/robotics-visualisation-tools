import pytest
import numpy as np
from robotics_visualisation.affine_transforms import (
    compute_m2d_derived,
    compute_m2d_numpy,
    compute_m3d_derived,
    compute_m3d_numpy,
)


@pytest.fixture
def sample_intrinsics():
    fx, fy, cx, cy = 500, 500, 320, 240
    return np.array(
        [
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ]
    )


def test_m2d_computation(sample_intrinsics):
    # Define test inputs
    M_3D = np.array(
        [
            [0.9, -0.1, 0.0, 10],
            [0.1, 0.9, 0.0, 20],
            [0.0, 0.0, 1.0, 30],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    # Compute M_2D using both methods
    M_2D_numpy = compute_m2d_numpy(M_3D, sample_intrinsics)
    M_2D_derived = compute_m2d_derived(M_3D, sample_intrinsics)

    # Check if the results are equal within a small tolerance
    if np.allclose(M_2D_numpy, M_2D_derived, atol=1e-8):
        print("Test passed: Both methods produce the same result.")
    else:
        print("Test failed: Results differ.")
        print("M_2D (NumPy method):")
        print(M_2D_numpy)
        print("M_2D (Derived method):")
        print(M_2D_derived)


def test_m3d_computation(sample_intrinsics):
    # Define test inputs
    M_2D = np.array([[0.9, -0.1, 50], [0.1, 0.9, 30], [0.001, 0.001, 1]])

    # Compute M_3D using both methods
    M_3D_numpy = compute_m3d_numpy(M_2D, sample_intrinsics)
    M_3D_derived = compute_m3d_derived(M_2D, sample_intrinsics)

    # Check if the results are equal within a small tolerance
    if np.allclose(M_3D_numpy, M_3D_derived, atol=1e-8):
        print("Test passed: Both methods produce the same result.")
    else:
        print("Test failed: Results differ.")
        print("M_3D (NumPy method):")
        print(M_3D_numpy)
        print("M_3D (Derived method):")
        print(M_3D_derived)

    # Additional test: Convert M_3D back to M_2D and compare with original
    def compute_m2d_from_m3d(M_3D, intrinsic_matrix):
        K = np.eye(4)
        K[:3, :3] = intrinsic_matrix
        M_2D_full = K @ M_3D @ np.linalg.inv(K)
        return M_2D_full[:3, :3]

    M_2D_reconstructed = compute_m2d_from_m3d(M_3D_numpy, sample_intrinsics)

    if np.allclose(M_2D, M_2D_reconstructed, atol=1e-8):
        print(
            "Reconstruction test passed: M_2D -> M_3D -> M_2D preserves the original transformation."
        )
    else:
        print(
            "Reconstruction test failed: M_2D -> M_3D -> M_2D does not preserve the original transformation."
        )
        print("Original M_2D:")
        print(M_2D)
        print("Reconstructed M_2D:")
        print(M_2D_reconstructed)

"""
Unit tests for the coordinate_transform module.
"""

import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from coordinate_transform import (
    angle_to_direction_vector,
    deskewed_to_sample_coords,
    sample_to_slm_coords,
    compute_slm_normal,
    full_transform_pipeline,
)


def test_angle_to_direction_vector_known_angles():
    """Verify direction vectors for the three configured angles."""
    # Objective at 60° → (0, cos60, sin60) = (0, 0.5, 0.866)
    v = angle_to_direction_vector(60)
    np.testing.assert_allclose(v, [0, 0.5, np.sqrt(3)/2], atol=1e-10)

    # LLSM laser at 150° → (0, cos150, sin150) = (0, -√3/2, 0.5)
    v = angle_to_direction_vector(150)
    np.testing.assert_allclose(v, [0, -np.sqrt(3)/2, 0.5], atol=1e-10)

    # SLM at 270° → (0, cos270, sin270) = (0, 0, -1)
    v = angle_to_direction_vector(270)
    np.testing.assert_allclose(v, [0, 0, -1], atol=1e-10)


def test_angle_to_direction_vector_cardinal():
    """Test cardinal directions."""
    # 0° = horizontal right → (0, 1, 0)
    v = angle_to_direction_vector(0)
    np.testing.assert_allclose(v, [0, 1, 0], atol=1e-10)

    # 90° = straight up → (0, 0, 1)
    v = angle_to_direction_vector(90)
    np.testing.assert_allclose(v, [0, 0, 1], atol=1e-10)

    # 180° = horizontal left → (0, -1, 0)
    v = angle_to_direction_vector(180)
    np.testing.assert_allclose(v, [0, -1, 0], atol=1e-10)


def test_angle_to_direction_vector_unit_length():
    """All direction vectors should be unit length."""
    for angle in [0, 30, 45, 60, 90, 120, 150, 180, 270, 315, 359]:
        v = angle_to_direction_vector(angle)
        assert abs(np.linalg.norm(v) - 1.0) < 1e-10, f"Angle {angle}: norm={np.linalg.norm(v)}"


def test_deskewed_to_sample_coords_scaling():
    """Voxel coords should scale by physical pixel sizes."""
    points = np.array([[10, 20, 5]], dtype=float)
    dx = 0.104  # µm
    dz = 0.5    # µm
    angle = 31.5

    result = deskewed_to_sample_coords(points, angle, dx, dz)

    # X and Y should scale by dx
    np.testing.assert_allclose(result[0, 0], 10 * dx, atol=1e-10)
    np.testing.assert_allclose(result[0, 1], 20 * dx, atol=1e-10)

    # Z should scale by dz * sin(angle)
    dz_eff = dz * np.sin(np.radians(angle))
    np.testing.assert_allclose(result[0, 2], 5 * dz_eff, atol=1e-10)


def test_deskewed_to_sample_coords_single_point():
    """Should handle a single point passed as 1D array."""
    point = np.array([10, 20, 5], dtype=float)
    result = deskewed_to_sample_coords(point, 31.5, 0.104, 0.5)
    assert result.shape == (1, 3)


def test_sample_to_slm_coords_identity():
    """When objective and SLM angles are the same, output should equal input."""
    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    result = sample_to_slm_coords(points, 60, 60)  # same angle
    np.testing.assert_allclose(result, points, atol=1e-10)


def test_sample_to_slm_coords_90_rotation():
    """A 90° rotation about X should swap Y and Z with sign changes."""
    points = np.array([[1.0, 0.0, 0.0]])
    # Rotation by 90° about X: (x, y, z) → (x, -z, y)
    result = sample_to_slm_coords(points, 0, 90)  # 90° difference
    # x stays same, y → -z=0, z → y=0
    np.testing.assert_allclose(result[0, 0], 1.0, atol=1e-10)

    points2 = np.array([[0.0, 1.0, 0.0]])
    result2 = sample_to_slm_coords(points2, 0, 90)
    # (0, 1, 0) → (0, cos90*1 - sin90*0, sin90*1 + cos90*0) = (0, 0, 1)
    np.testing.assert_allclose(result2[0], [0, 0, 1], atol=1e-10)


def test_compute_slm_normal():
    """SLM normal should match angle_to_direction_vector."""
    for angle in [0, 60, 90, 150, 270]:
        normal = compute_slm_normal(angle)
        expected = angle_to_direction_vector(angle)
        np.testing.assert_allclose(normal, tuple(expected), atol=1e-10)


def test_full_pipeline_preserves_x():
    """The X coordinate should be unaffected by rotations in the YZ plane."""
    # Point at (100, 0, 0) in voxel space → after scaling, X is 100*dx
    # The YZ rotation should not change X
    points = np.array([[100, 0, 0]], dtype=float)
    result = full_transform_pipeline(
        points,
        deskew_angle_deg=31.5,
        dx_um=0.104,
        dz_um=0.5,
        objective_angle_deg=60,
        slm_angle_deg=270
    )
    np.testing.assert_allclose(result[0, 0], 100 * 0.104, atol=1e-10)


def test_full_pipeline_origin():
    """Origin point should map to origin (within floating point)."""
    points = np.array([[0, 0, 0]], dtype=float)
    result = full_transform_pipeline(
        points, 31.5, 0.104, 0.5, 60, 270
    )
    np.testing.assert_allclose(result[0], [0, 0, 0], atol=1e-10)


if __name__ == "__main__":
    tests = [
        test_angle_to_direction_vector_known_angles,
        test_angle_to_direction_vector_cardinal,
        test_angle_to_direction_vector_unit_length,
        test_deskewed_to_sample_coords_scaling,
        test_deskewed_to_sample_coords_single_point,
        test_sample_to_slm_coords_identity,
        test_sample_to_slm_coords_90_rotation,
        test_compute_slm_normal,
        test_full_pipeline_preserves_x,
        test_full_pipeline_origin,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {test.__name__}: {e}")
            failed += 1

    print(f"\n{passed}/{passed+failed} tests passed")
    if failed:
        sys.exit(1)

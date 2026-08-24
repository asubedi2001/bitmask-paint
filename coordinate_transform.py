"""
Coordinate transform utilities for mapping between reference frames in the LLSM + SLM system.

Three coordinate frames are involved:
  1. Deskewed image space — voxel indices (x, y, z) in the processed 3D TIFF
  2. Physical sample space — real-world coordinates in µm at the sample
  3. SLM beam space — coordinates as seen along the SLM beam axis

All angles are measured from the horizontal/coverslip plane using the unit-circle convention
(counter-clockwise from the positive-X axis in the YZ plane):
  - Objective at 60°  → detection direction
  - LLSM laser at 150° → excitation direction
  - SLM at 270°       → SLM beam direction (straight down)
"""

import numpy as np


def angle_to_direction_vector(angle_degrees):
    """
    Convert a unit-circle angle (measured from horizontal in the YZ plane)
    to a 3D direction vector.

    The X axis is perpendicular to the optical plane (left-right),
    Y is horizontal, Z is vertical. The angle rotates in the YZ plane.

    Args:
        angle_degrees (float): Angle in degrees, measured counter-clockwise
                               from the positive-Y (horizontal) axis.

    Returns:
        np.ndarray: Unit direction vector (x, y, z) with x=0.
    """
    angle_rad = np.radians(angle_degrees)
    return np.array([0.0, np.cos(angle_rad), np.sin(angle_rad)])


def deskewed_to_sample_coords(points_xyz, deskew_angle_deg, dx_um, dz_um):
    """
    Map voxel coordinates selected in a deskewed/deconvolved image to
    physical sample-space coordinates (in µm).

    The deskewing process corrects for the oblique angle of LLSM acquisition
    by applying a shear transform. This function converts voxel indices back
    to physical positions.

    After deskewing, the image voxels are axis-aligned, but the voxel sizes
    in X/Y and Z may differ. This function simply scales by the physical
    voxel dimensions.

    Args:
        points_xyz (np.ndarray): Array of shape (N, 3) with voxel indices
                                 in the deskewed image (x, y, z).
        deskew_angle_deg (float): The deskew angle used during processing (degrees).
        dx_um (float): XY pixel size in µm.
        dz_um (float): Z step size of the raw data in µm.

    Returns:
        np.ndarray: Array of shape (N, 3) with physical positions in µm.
    """
    points = np.asarray(points_xyz, dtype=float)
    if points.ndim == 1:
        points = points.reshape(1, 3)

    # After deskewing, the effective Z voxel size is dz * sin(angle)
    # because the raw stage step dz projects onto the true Z axis
    deskew_angle_rad = np.radians(deskew_angle_deg)
    dz_effective = dz_um * np.sin(deskew_angle_rad)

    # Scale voxel coordinates to physical µm
    scale = np.array([dx_um, dx_um, dz_effective])
    return points * scale


def sample_to_slm_coords(points_xyz_um, objective_angle_deg, slm_angle_deg):
    """
    Rotate physical sample coordinates from the objective's imaging frame
    into the SLM beam's reference frame.

    The objective defines the 'viewing' direction — the deskewed image is
    oriented along this axis. The SLM beam enters from a different direction.
    We need to re-express the target positions as seen from the SLM.

    Args:
        points_xyz_um (np.ndarray): Array of shape (N, 3) with physical
                                     positions in µm (sample space).
        objective_angle_deg (float): Objective angle in degrees (e.g. 60°).
        slm_angle_deg (float): SLM beam angle in degrees (e.g. 270°).

    Returns:
        np.ndarray: Array of shape (N, 3) with positions in the SLM frame.
    """
    points = np.asarray(points_xyz_um, dtype=float)
    if points.ndim == 1:
        points = points.reshape(1, 3)

    # Compute the rotation needed to go from objective frame to SLM frame
    # Both directions are in the YZ plane, so we need a rotation about the X axis
    rotation_angle = np.radians(slm_angle_deg - objective_angle_deg)

    # Rotation matrix about the X axis
    cos_a = np.cos(rotation_angle)
    sin_a = np.sin(rotation_angle)
    rot_matrix = np.array([
        [1.0, 0.0,   0.0],
        [0.0, cos_a, -sin_a],
        [0.0, sin_a,  cos_a]
    ])

    # Apply rotation to each point
    return (rot_matrix @ points.T).T


def compute_slm_normal(slm_angle_deg):
    """
    Compute the SLM beam direction vector for use with hologram_generator.py's
    slm_normal parameter.

    Args:
        slm_angle_deg (float): SLM beam angle in degrees (e.g. 270° for straight down).

    Returns:
        tuple: (x, y, z) direction vector.
    """
    vec = angle_to_direction_vector(slm_angle_deg)
    return tuple(vec)


def full_transform_pipeline(points_voxel, deskew_angle_deg, dx_um, dz_um,
                             objective_angle_deg, slm_angle_deg):
    """
    Complete coordinate transform: deskewed image voxel indices → SLM beam space.

    This is the main entry point for converting user-selected points in the
    processed LLSM image into coordinates suitable for phase mask generation.

    Args:
        points_voxel (np.ndarray): Array of shape (N, 3), voxel indices (x, y, z)
                                   selected in the deskewed image.
        deskew_angle_deg (float): Deskew angle in degrees.
        dx_um (float): XY pixel size in µm.
        dz_um (float): Z step size in µm.
        objective_angle_deg (float): Objective angle in degrees.
        slm_angle_deg (float): SLM angle in degrees.

    Returns:
        np.ndarray: Array of shape (N, 3) with positions in SLM frame (µm).
    """
    # Step 1: Voxel indices → physical sample coordinates
    sample_coords = deskewed_to_sample_coords(
        points_voxel, deskew_angle_deg, dx_um, dz_um
    )

    # Step 2: Sample coordinates → SLM beam frame
    slm_coords = sample_to_slm_coords(
        sample_coords, objective_angle_deg, slm_angle_deg
    )

    return slm_coords

import numpy as np
import warnings
from slmsuite.holography.algorithms import CompressedSpotHologram
from slmsuite.hardware.slms.simulated import SimulatedSLM
from slmsuite.hardware.cameras.simulated import SimulatedCamera
from slmsuite.hardware.cameraslms import FourierSLM
from slmsuite.holography.toolbox import convert_vector

# suppress warnings handled internally by slmsuite
warnings.filterwarnings("ignore", category=UserWarning, module="slmsuite")
warnings.filterwarnings("ignore", category=RuntimeWarning)

def generate_phase_mask_from_bitmask(bitmask_zyx, wav_um=0.488, pitch_um=(5, 5), z_scale=1e-9, maxiter=20, fs=None, slm_shape=None, slm_normal=(0, 0, 1)):
    """
    Generates 2D phase mask from a 3D bitmask using slmsuite's CompressedSpotHologram.
    
    Args:
        bitmask (np.ndarray): 3D numpy array (z, y, x) where non-zero elements represent trap locations.
        wav_um (float): Wavelength of the laser in micrometers (default 488 nm).
        pitch_um (tuple): Pixel pitch of the SLM and Camera in micrometers.
        z_scale (float): Scaling factor to convert Z indices to focal power.
        maxiter (int): Maximum iterations for the WGS-Leonardo optimization.
        fs (FourierSLM, optional): FourierSLM object. If None, it will be created.
        slm_shape (tuple, optional): Target SLM resolution (width, height). If None, defaults to 
                                     2x the bitmask dimensions.
        slm_normal (tuple): Vector representing the direction the SLM beam travels into the volume.
    Returns:
        np.ndarray: 2d phase mask correlating to input bitmask.
    """

    # Find the indices of all desired trap locations in the bitmask
    z_idx, y_idx, x_idx = np.nonzero(bitmask_zyx)
    
    if len(z_idx) == 0:
        raise ValueError("The provided bitmask is empty (no traps found).")

    # ---------------------------------------
    # code to reorient coordinates according to placement of slm in 3D space
    shape_z, shape_y, shape_x = bitmask_zyx.shape
    cz, cy, cx = shape_z / 2.0, shape_y / 2.0, shape_x / 2.0
    
    z_centered = z_idx - cz
    y_centered = y_idx - cy
    x_centered = x_idx - cx
    
    coords = np.vstack((x_centered, y_centered, z_centered))
    
    # Define SLM basis vectors based on normal
    z_slm = np.array(slm_normal, dtype=float)
    z_slm /= np.linalg.norm(z_slm)
    
    # Default 'up' is Y. If SLM is mounted along Y, use X as 'up' to prevent cross-product collapse.
    u_vec = np.array([1, 0, 0]) if np.allclose(np.abs(z_slm), [0, 1, 0]) else np.array([0, 1, 0])
    
    x_slm = np.cross(u_vec, z_slm)
    x_slm /= np.linalg.norm(x_slm)
    y_slm = np.cross(z_slm, x_slm)
    
    # Project coordinates onto the new SLM orientation
    x_oriented = np.dot(x_slm, coords)
    y_oriented = np.dot(y_slm, coords)
    z_oriented = np.dot(z_slm, coords)
    
    # Un-center to return to positive index values for slmsuite
    x_idx = x_oriented + cx
    y_idx = y_oriented + cy
    z_idx = z_oriented + cz
    # --------------------------------------- 


    

    # initialize simulated hardware if None passed
    if fs is None:
        # use passed slm_shape for target_shape, 
        # default to 2x the bitmask shape for edge buffering if None passed
        if slm_shape is None:
            target_shape = (bitmask_zyx.shape[2] * 2, bitmask_zyx.shape[1] * 2)
        else:
            target_shape = slm_shape
            
        slm = SimulatedSLM(target_shape, pitch_um=pitch_um, wav_um=wav_um)
        cam = SimulatedCamera(slm, pitch_um=pitch_um)
        fs = FourierSLM(cam, slm)
        fs.fourier_calibrate(plot=False)
    
    # offset target coordinates to center bitmask in SLM view 
    # Done to avoid ValueError from traps being too close to the edge

    # convert from (height, width) to (width, height)
    target_slm_shape = fs.slm.shape  # (height, width)
    y_offset = (target_slm_shape[0] - bitmask_zyx.shape[1]) // 2
    x_offset = (target_slm_shape[1] - bitmask_zyx.shape[2]) // 2
    
    y_idx += y_offset
    x_idx += x_offset
    
    trap_locs_ij = np.vstack((x_idx, y_idx, np.zeros_like(x_idx)))

    # convert from ij to zernike
    trap_locs_zernike = convert_vector(trap_locs_ij, from_units="ij", to_units="zernike", hardware=fs)

    # apply appropriate z_scale
    trap_locs_zernike[2, :] = z_idx * z_scale
    
    hologram = CompressedSpotHologram(
        spot_vectors=trap_locs_zernike,
        basis="zernike",
        cameraslm=fs
    )
    
    hologram.optimize(method="WGS-Leonardo", maxiter=maxiter)
    
    return hologram.get_phase()


def generate_phase_mask_from_points(points_xyz, wav_um=0.488, pitch_um=(5, 5),
                                     z_scale=1e-9, maxiter=20, fs=None,
                                     slm_shape=None, slm_normal=(0, 0, 1)):
    """
    Generate a 2D phase mask from a list of 3D target point coordinates.

    Unlike generate_phase_mask_from_bitmask, this accepts pre-computed point
    coordinates directly (e.g. from the coordinate transform pipeline),
    avoiding the need to create a large sparse 3D bitmask volume.

    Args:
        points_xyz (np.ndarray): Array of shape (N, 3) with target positions.
                                 X and Y are in pixel units, Z is in physical
                                 units (will be scaled by z_scale).
        wav_um (float): Wavelength of the laser in micrometers (default 488 nm).
        pitch_um (tuple): Pixel pitch of the SLM and Camera in micrometers.
        z_scale (float): Scaling factor for Z coordinates to focal power.
        maxiter (int): Maximum iterations for the WGS-Leonardo optimization.
        fs (FourierSLM, optional): FourierSLM object. If None, it will be created.
        slm_shape (tuple, optional): Target SLM resolution (width, height).
        slm_normal (tuple): Vector representing the SLM beam direction.

    Returns:
        np.ndarray: 2D phase mask.
    """
    points = np.asarray(points_xyz, dtype=float)
    if points.ndim == 1:
        points = points.reshape(1, 3)

    if len(points) == 0:
        raise ValueError("No target points provided.")

    x_coords = points[:, 0]
    y_coords = points[:, 1]
    z_coords = points[:, 2]

    # Determine bounding box of points for SLM sizing
    x_range = x_coords.max() - x_coords.min() + 1
    y_range = y_coords.max() - y_coords.min() + 1

    # Initialize simulated hardware if None passed
    if fs is None:
        if slm_shape is None:
            # Size the SLM to accommodate the points with edge buffering
            target_shape = (int(max(x_range, 64) * 2), int(max(y_range, 64) * 2))
        else:
            target_shape = slm_shape

        slm = SimulatedSLM(target_shape, pitch_um=pitch_um, wav_um=wav_um)
        cam = SimulatedCamera(slm, pitch_um=pitch_um)
        fs = FourierSLM(cam, slm)
        fs.fourier_calibrate(plot=False)

    # Center points within SLM field of view
    target_slm_shape = fs.slm.shape  # (height, width)
    x_center = (x_coords.max() + x_coords.min()) / 2
    y_center = (y_coords.max() + y_coords.min()) / 2

    x_offset = target_slm_shape[1] / 2 - x_center
    y_offset = target_slm_shape[0] / 2 - y_center

    x_centered = x_coords + x_offset
    y_centered = y_coords + y_offset

    # --- Reorient coordinates according to SLM orientation ---
    # Apply the same projection as generate_phase_mask_from_bitmask
    cx = target_slm_shape[1] / 2.0
    cy = target_slm_shape[0] / 2.0

    x_rel = x_centered - cx
    y_rel = y_centered - cy

    coords = np.vstack((x_rel, y_rel, np.zeros(len(x_coords))))

    z_slm = np.array(slm_normal, dtype=float)
    z_slm /= np.linalg.norm(z_slm)

    u_vec = np.array([1, 0, 0]) if np.allclose(np.abs(z_slm), [0, 1, 0]) else np.array([0, 1, 0])

    x_slm = np.cross(u_vec, z_slm)
    x_slm /= np.linalg.norm(x_slm)
    y_slm = np.cross(z_slm, x_slm)

    x_oriented = np.dot(x_slm, coords) + cx
    y_oriented = np.dot(y_slm, coords) + cy

    trap_locs_ij = np.vstack((x_oriented, y_oriented, np.zeros_like(x_oriented)))

    # Convert from ij to zernike
    trap_locs_zernike = convert_vector(trap_locs_ij, from_units="ij", to_units="zernike", hardware=fs)

    # Apply z focal power
    trap_locs_zernike[2, :] = z_coords * z_scale

    hologram = CompressedSpotHologram(
        spot_vectors=trap_locs_zernike,
        basis="zernike",
        cameraslm=fs
    )

    hologram.optimize(method="WGS-Leonardo", maxiter=maxiter)

    return hologram.get_phase()

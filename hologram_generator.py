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

def generate_phase_mask_from_bitmask(bitmask, wav_um=0.532, pitch_um=(5, 5), z_scale=1e-9, maxiter=20, fs=None, slm_shape=None):
    """
    Generates 2D phase mask from a 3D bitmask using slmsuite's CompressedSpotHologram.
    
    Args:
        bitmask (np.ndarray): 3D numpy array (X, Y, Z) where non-zero elements represent trap locations.
        wav_um (float): Wavelength of the laser in micrometers (default 532 nm).
        pitch_um (tuple): Pixel pitch of the SLM and Camera in micrometers.
        z_scale (float): Scaling factor to convert Z indices to focal power.
        maxiter (int): Maximum iterations for the WGS-Leonardo optimization.
        fs (FourierSLM, optional): FourierSLM object. If None, it will be created.
        slm_shape (tuple, optional): Target SLM resolution (width, height). If None, defaults to 
                                     2x the bitmask dimensions.
                                   
    Returns:
        np.ndarray: 2d phase mask correlating to input bitmask.
    """
    # Find the indices of all desired trap locations in the bitmask
    x_idx, y_idx, z_idx = np.nonzero(bitmask)
    
    if len(x_idx) == 0:
        raise ValueError("The provided bitmask is empty (no traps found).")

    # initialize simulated hardware if None passed
    if fs is None:
        # use passed slm_shape for target_shape, 
        # default to 2x the bitmask shape for edge buffering if None passed
        if slm_shape is None:
            target_shape = (bitmask.shape[1] * 2, bitmask.shape[0] * 2)
        else:
            target_shape = slm_shape
            
        slm = SimulatedSLM((target_shape[1], target_shape[0]), pitch_um=pitch_um, wav_um=wav_um)
        cam = SimulatedCamera(slm, pitch_um=pitch_um)
        fs = FourierSLM(cam, slm)
        fs.fourier_calibrate(plot=False)
    
    trap_locs_ij = np.vstack((x_idx, y_idx))
    trap_locs_z = z_idx
    
    # offset target coordinates to center bitmask in SLM view 
    # Done to avoid ValueError from traps being too close to the edge

    # convert from (height, width) to (width, height)
    target_slm_shape = fs.slm.shape[::-1]
    x_offset = (target_slm_shape[0] - bitmask.shape[0]) // 2
    y_offset = (target_slm_shape[1] - bitmask.shape[1]) // 2
    trap_locs_ij = trap_locs_ij + np.array([[x_offset], [y_offset]])
    
    # convert z coordinates to focal power
    trap_locs_focal_power = trap_locs_z * z_scale
    
    # convert coordinates according to what slmsuite expects
    trap_locs_kxy = convert_vector(
        trap_locs_ij,
        from_units="ij",
        to_units="kxy",
        hardware=fs
    )
    
    trap_locs_kxyz = np.vstack((trap_locs_kxy, trap_locs_focal_power))
    
    trap_locs_zernike = convert_vector(
        trap_locs_kxyz,
        from_units="kxy",
        to_units="zernike",
        hardware=fs
    )
    
    # create and optimize CompressedSpotHologram using Zernike basis (x/y tilt and focus)
    hologram = CompressedSpotHologram(
        spot_vectors=trap_locs_zernike,
        basis=[2, 1, 4], 
        cameraslm=fs
    )
    
    hologram.optimize(method="WGS-Leonardo", maxiter=maxiter)
    
    return hologram.get_phase()

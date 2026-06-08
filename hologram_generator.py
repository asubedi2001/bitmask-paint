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

def generate_phase_mask_from_bitmask(bitmask_zyx, wav_um=0.488, pitch_um=(5, 5), z_scale=1e-9, maxiter=20, fs=None, slm_shape=None):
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
                                   
    Returns:
        np.ndarray: 2d phase mask correlating to input bitmask.
    """
    # Find the indices of all desired trap locations in the bitmask
    z_idx, y_idx, x_idx = np.nonzero(bitmask_zyx)
    
    if len(z_idx) == 0:
        raise ValueError("The provided bitmask is empty (no traps found).")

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
    
    y_idx = y_idx + y_offset
    x_idx = x_idx + x_offset
    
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

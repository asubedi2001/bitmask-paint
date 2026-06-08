import warnings
import numpy as np
from slmsuite.hardware.slms.simulated import SimulatedSLM
from slmsuite.hardware.cameras.simulated import SimulatedCamera
from slmsuite.hardware.cameraslms import FourierSLM
from slmsuite.holography.toolbox.phase import zernike

def reconstruct(phase_mask, wav_um=0.488, pitch_um=(5, 5), z_scale=1e-9, fs=None, slm_shape=None, num_z_slices=1):
    """
    Takes a phase mask, simulates the far-field Fourier reconstruction across multiple z-slices,
    and returns the reconstructed 3D image volume.
    """
    height, width = phase_mask.shape

    # suppress verbose warnings from slmsuite
    warnings.filterwarnings("ignore", category=UserWarning, module="slmsuite")
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    # initialize simulated hardware if none is provided
    if fs is None:
        slm_shape = slm_shape if slm_shape else (width, height)
        slm = SimulatedSLM(slm_shape, pitch_um=pitch_um, wav_um=wav_um)
        cam = SimulatedCamera(slm, pitch_um=pitch_um)
        fs = FourierSLM(cam, slm)
        fs.fourier_calibrate(plot=False)

    reconstructed_volume = []
    ansi_z4_basis = zernike(fs.slm, 4)
    
    for z in range(num_z_slices):
        if num_z_slices > 1:
            # We want to reconstruct at slice z. The original phase mask has traps
            # encoded with focal_power = z * z_scale.
            # To bring the slice z into focus on the simulated camera (z=0),
            # we need to subtract that focal power from the phase mask.
            focal_power = z * z_scale
            defocus = focal_power * ansi_z4_basis
            slice_phase = np.mod(phase_mask - defocus, 2 * np.pi)
        else:
            slice_phase = phase_mask
            
        fs.slm.write(slice_phase)
        fs.cam.flush()
        reconstructed_img = fs.cam.get_image()
        reconstructed_volume.append(reconstructed_img)

    return np.array(reconstructed_volume)

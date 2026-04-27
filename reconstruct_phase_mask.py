import warnings
import numpy as np
from slmsuite.hardware.slms.simulated import SimulatedSLM
from slmsuite.hardware.cameras.simulated import SimulatedCamera
from slmsuite.hardware.cameraslms import FourierSLM

def reconstruct(phase_mask, wav_um=0.532, pitch_um=(5, 5), z_scale=1e-9, fs=None, slm_shape=None):
    """
    Takes a phase mask, simulates the far-field Fourier reconstruction,
    and returns the reconstructed image array.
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

    # get simulated camera capture
    fs.slm.write(phase_mask)
    fs.cam.flush()
    reconstructed_img = fs.cam.get_image()

    return reconstructed_img

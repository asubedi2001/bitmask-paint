"""
LLSM raw data processing module wrapping pycudadecon.

Provides functions for:
  - Converting a PSF TIFF file to an OTF file
  - Deskewing raw LLSM data (shear correction only)
  - Full deskew + Richardson-Lucy deconvolution pipeline

Requires pycudadecon (conda install -c conda-forge pycudadecon)
and an NVIDIA GPU with CUDA drivers.
"""

import os
import numpy as np
import tifffile as tiff

# Lazy import pycudadecon — let callers handle the ImportError
_PYCUDADECON_AVAILABLE = False
_PYCUDADECON_ERROR = None

try:
    from pycudadecon import decon, make_otf, RLContext, rl_decon
    _PYCUDADECON_AVAILABLE = True
except ImportError as e:
    _PYCUDADECON_ERROR = str(e)
except Exception as e:
    _PYCUDADECON_ERROR = str(e)


def is_available():
    """Check whether pycudadecon is importable."""
    return _PYCUDADECON_AVAILABLE


def get_import_error():
    """Return the import error message, or None if pycudadecon loaded fine."""
    return _PYCUDADECON_ERROR


def _require_pycudadecon():
    """Raise a clear error if pycudadecon isn't available."""
    if not _PYCUDADECON_AVAILABLE:
        raise RuntimeError(
            f"pycudadecon is not available: {_PYCUDADECON_ERROR}\n"
            "Install with: conda install -c conda-forge pycudadecon\n"
            "Requires an NVIDIA GPU with CUDA drivers."
        )


def make_otf_from_psf(psf_path, dz_psf=0.1, dx_psf=0.104):
    """
    Convert a PSF TIFF file to an OTF file using pycudadecon.make_otf().

    The OTF file is saved alongside the PSF with a .otf extension.

    Args:
        psf_path (str): Path to the PSF TIFF file.
        dz_psf (float): Z step size of the PSF in µm (default: 0.1).
        dx_psf (float): XY pixel size of the PSF in µm (default: 0.104).

    Returns:
        str: Path to the generated OTF file.

    Raises:
        RuntimeError: If pycudadecon is not available.
        FileNotFoundError: If psf_path doesn't exist.
    """
    _require_pycudadecon()

    if not os.path.isfile(psf_path):
        raise FileNotFoundError(f"PSF file not found: {psf_path}")

    # Generate OTF path next to PSF file
    base, _ = os.path.splitext(psf_path)
    otf_path = base + ".otf"

    make_otf(
        psf_path,
        otf_path,
        dzpsf=dz_psf,
        dxpsf=dx_psf
    )

    return otf_path


def process_raw_llsm(raw_data, otf_path, dz_data=0.5, dx_data=0.104,
                      deskew_angle=31.5, n_iters=10):
    """
    Deskew and deconvolve a raw LLSM stack using pycudadecon.

    Args:
        raw_data (np.ndarray or str): 3D numpy array (Z, Y, X) or path to a TIFF file.
        otf_path (str): Path to the OTF file (generated from PSF via make_otf_from_psf).
        dz_data (float): Z step size of the raw data in µm (default: 0.5).
        dx_data (float): XY pixel size of the raw data in µm (default: 0.104).
        deskew_angle (float): Deskew angle in degrees (default: 31.5).
        n_iters (int): Number of Richardson-Lucy iterations (default: 10).

    Returns:
        np.ndarray: Deskewed and deconvolved 3D volume (Z, Y, X).

    Raises:
        RuntimeError: If pycudadecon is not available.
    """
    _require_pycudadecon()

    # Load data if path is provided
    if isinstance(raw_data, str):
        raw_data = tiff.imread(raw_data)

    if not os.path.isfile(otf_path):
        raise FileNotFoundError(f"OTF file not found: {otf_path}")

    # Use the decon() convenience function which handles GPU context management
    result = decon(
        raw_data,
        otf_path,
        dzdata=dz_data,
        dxdata=dx_data,
        deskew=deskew_angle,
        n_iters=n_iters
    )

    return result


def deskew_only(raw_data, dz_data=0.5, dx_data=0.104, deskew_angle=31.5):
    """
    Deskew a raw LLSM stack without deconvolution.

    This performs only the geometric shear correction and does not
    require a PSF/OTF file.

    Args:
        raw_data (np.ndarray or str): 3D numpy array (Z, Y, X) or path to a TIFF file.
        dz_data (float): Z step size of the raw data in µm (default: 0.5).
        dx_data (float): XY pixel size of the raw data in µm (default: 0.104).
        deskew_angle (float): Deskew angle in degrees (default: 31.5).

    Returns:
        np.ndarray: Deskewed 3D volume (Z, Y, X).

    Raises:
        RuntimeError: If pycudadecon is not available.
    """
    _require_pycudadecon()

    # Load data if path is provided
    if isinstance(raw_data, str):
        raw_data = tiff.imread(raw_data)

    # pycudadecon's deskew is accessible through affine transforms
    # or through the decon function with 0 iterations
    # Using decon with n_iters=0 and a dummy OTF effectively just deskews
    # However, a cleaner approach is to use the affine_deskew if available,
    # or compute the shear transform manually

    # Use scipy's affine transform as a fallback that doesn't require an OTF
    from scipy.ndimage import affine_transform

    deskew_angle_rad = np.radians(deskew_angle)

    # The shear factor: how many pixels each Z slice shifts in X
    shear_factor = (dz_data * np.cos(deskew_angle_rad)) / dx_data

    nz, ny, nx = raw_data.shape

    # After deskewing, the X dimension grows
    new_nx = int(nx + abs(shear_factor) * (nz - 1)) + 1

    # Build the affine matrix (inverse mapping for scipy)
    # For each output voxel (z, y, x), the source voxel is at:
    #   z_src = z
    #   y_src = y
    #   x_src = x - shear_factor * z
    matrix = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
    ], dtype=float)

    offset = np.array([0, 0, 0], dtype=float)

    # Apply shear: x_src = x_out - shear * z_out
    # In scipy's affine_transform, we specify the mapping from output to input
    matrix_shear = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [-shear_factor, 0, 1]
    ], dtype=float)

    deskewed = affine_transform(
        raw_data,
        matrix_shear,
        offset=offset,
        output_shape=(nz, ny, new_nx),
        order=1,  # linear interpolation
        mode='constant',
        cval=0
    )

    return deskewed

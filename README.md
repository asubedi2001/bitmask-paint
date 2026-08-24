# slm-holography-gui

A desktop tool for generating spatial light modulator (SLM) phase masks from 3D fluorescence microscopy data. Designed for use with lattice light sheet microscopy (LLSM) and holographic optical trapping workflows built on slmsuite.

The tool allows a researcher to load a 3D TIFF volume, paint a bitmask over regions of interest across Z slices, and compute a phase mask that steers the SLM beam toward those locations in physical sample space. The coordinate system accounts for the angular offsets between the detection objective, the LLSM illumination path, and the SLM beam path.

## Features

**3D image viewer**

- Load any 3D TIFF stack (Z, Y, X)
- Scroll through Z slices with a slider or trackpad
- Zoom and pan with mouse or keyboard modifiers
- Red overlay indicates the active bitmask region

**Bitmask editing**

- Paint voxels onto the current Z slice with left click
- Erase voxels with right click
- Import and export bitmasks as TIFF or NumPy files
- Delete or toggle the mask overlay at any time

**Phase mask generation**

- Generates a 2D SLM phase mask from the painted bitmask using slmsuite's WGS-Leonardo holography algorithm
- SLM beam orientation is configurable via the Processing Settings dialog (default: objective at 60 degrees, LLSM laser at 150 degrees, SLM at 270 degrees)
- Export the phase mask as a TIFF or NumPy file for use with hardware

**Hologram reconstruction**

- Reconstructs the expected 3D intensity volume from a generated phase mask for verification

**LLSM raw data processing**

- Load a raw LLSM TIFF stack and a PSF TIFF file
- Run deskew and Richardson-Lucy deconvolution using pycudadecon (requires NVIDIA GPU)
- Run deskew only using scipy (no GPU required)
- The processed result is loaded into the viewer identically to loading a pre-processed TIFF

**Configurable geometry**

- Processing Settings dialog exposes all acquisition parameters: XY pixel size, Z step size, PSF voxel sizes, deskew angle, and iteration count
- Geometry angles are adjustable to match the physical layout of the microscope

## Requirements

Python 3.10 or later.

Install dependencies with uv:

```
uv sync
```

For GPU-accelerated deconvolution, install pycudadecon separately via conda:

```
conda install -c conda-forge pycudadecon
```

pycudadecon requires an NVIDIA GPU with CUDA drivers. The deskew-only path works without it.

## Usage

```
uv run python main.py
```

Load a 3D TIFF file using the "Load 3D .tif file" button, or load raw LLSM data and process it first. Paint the bitmask over the regions of interest, then click "Generate Phase Mask".

## PSF File Format

The PSF file must be a 3D TIFF stack (Z, Y, X) captured from a sub-resolution fluorescent bead under the same optical conditions as the data. Pixel sizes for the PSF are set separately in the Processing Settings dialog and do not need to be embedded in the file metadata.

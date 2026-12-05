"""A small image dataset with known motion, for the image-motion check's tests: dots of different sizes on texture, 320 x 240 px, six cubes at
three wavelengths. The sample is still, except that **cube 3 is moved** by `JUMP_SHIFT` (and is back in cube 4) and **one frame, cube 5 at 600 nm,
is moved** by `FRAME_SHIFT`. Imports the app: call `ensure_repo_paths` and put the LSPRi source on the path first."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

from lspr_core import ImagingAcquisitionMetadata, ImagingCubeTiming, ImagingPlan, ImagingPlanStep
from lspr_imaging_app.dataset.model import ImageDataset, ImageKey, ImageRecord

H, W = 240, 320
PAD = 24
CUBES = tuple(range(6))
WAVELENGTHS = (540.0, 570.0, 600.0)
JUMP_CUBE, JUMP_SHIFT = 3, (1.5, -0.8)
FRAME_KEY, FRAME_SHIFT = (5, 600.0), (0.9, 0.0)
T0 = 1_700_000_000_000
CUBE_MS = 3_000


def _scene() -> np.ndarray:
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0 : H + 2 * PAD, 0 : W + 2 * PAD]
    scene = np.full(xx.shape, 2400.0)
    for cy in range(12, H + 2 * PAD, 26):
        for cx in range(12, W + 2 * PAD, 30):
            scene[(xx - cx - rng.uniform(-4, 4)) ** 2 + (yy - cy - rng.uniform(-4, 4)) ** 2 < rng.uniform(5, 8) ** 2] = 1400.0
    texture = ndimage.gaussian_filter(rng.normal(0, 1, xx.shape), 2.5)
    return ndimage.gaussian_filter(scene + 90 * texture / texture.std(), 1.1)


SCENE = _scene()


def truth(cube: int, wavelength: float) -> tuple[float, float]:
    """The motion of a frame against cube 0 at its wavelength."""
    if cube == JUMP_CUBE:
        return JUMP_SHIFT
    return FRAME_SHIFT if (cube, wavelength) == FRAME_KEY else (0.0, 0.0)


def image(cube: int, wavelength: float) -> np.ndarray:
    dx, dy = truth(cube, wavelength)
    k = WAVELENGTHS.index(wavelength)
    moved = ndimage.shift(SCENE, (dy + 0.6 * k, dx + 1.1 * k), order=5, mode="reflect")[PAD : PAD + H, PAD : PAD + W]  # k: chromatic offset
    noise = np.random.default_rng(100 * cube + k).normal(0, 6, moved.shape)
    return np.clip(np.rint(moved * (1.0 - 0.2 * k) + noise), 0, 65535).astype(np.uint16)


def write_dataset(root: Path) -> ImageDataset:
    records, timings = [], []
    for cube in CUBES:
        for k, wavelength in enumerate(WAVELENGTHS):
            path = Path(root) / f"cube{cube}_wl{int(wavelength)}.tif"
            tifffile.imwrite(str(path), image(cube, wavelength))
            records.append(ImageRecord(key=ImageKey(wavelength_nm=wavelength, spectral_cube_index=cube), path=path))
            timings.append(ImagingCubeTiming(spectral_cube_index=cube, wavelength_nm=wavelength, acquired_at_unix_ms=T0 + CUBE_MS * cube + 100 * k))
    steps = [
        ImagingPlanStep(step=1, label="H2O", start_unix_ms=T0, end_unix_ms=T0 + 3 * CUBE_MS),  # cubes 0 - 2
        ImagingPlanStep(step=2, label="EG", start_unix_ms=T0 + 3 * CUBE_MS, end_unix_ms=T0 + 6 * CUBE_MS + 100),  # cubes 3 - 5
    ]
    metadata = ImagingAcquisitionMetadata(source_format="test", image_timings=timings, plan=ImagingPlan(steps=steps))
    return ImageDataset(folder=Path(root), records=records, source_format="image_stack", acquisition_metadata=metadata)

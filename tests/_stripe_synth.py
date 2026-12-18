"""Synthetic striped images for the Stripes tests (`test_lspri_stripe_finder.py`, `test_lspri_stripe_find.py`)."""

from __future__ import annotations

import numpy as np


def striped(
    *, height: int = 400, width: int = 300, first: float = 20.0, period: float = 40.0, stripe: float = 20.0, count: int = 9, tilt_px: float = 0.0,
    ruler_gap: int | None = None, dark: float = 300.0, bright: float = 1000.0, noise: float = 5.0, seed: int = 1,
) -> np.ndarray:
    """Horizontal dark stripes (``count``, ``stripe`` px high, every ``period`` px from ``first``) on a bright background with soft edges, a linear
    illumination change along x, noise, and optionally a darker gap (a ruler) after stripe ``ruler_gap``. ``tilt_px``: how far the stripes drop over the width."""
    y = np.arange(height, dtype=np.float64)[:, None]
    x = np.arange(width, dtype=np.float64)[None, :]
    shift = tilt_px * x / max(width - 1, 1)
    film = np.zeros((height, width))
    for k in range(count):
        top = first + k * period + shift
        bottom = top + stripe
        film = np.maximum(film, np.clip(np.minimum(y - top + 0.5 + 1.0, bottom - y + 0.5 + 1.0) / 2.0, 0.0, 1.0))  # ~2 px soft edges
    image = bright - (bright - dark) * film
    if ruler_gap is not None:
        top = first + ruler_gap * period + stripe + shift
        image -= 230.0 * ((y > top + 3) & (y < top + period - stripe - 3))
    image *= 1.0 + 0.2 * x / width  # illumination
    return image + np.random.default_rng(seed).normal(0.0, noise, image.shape)

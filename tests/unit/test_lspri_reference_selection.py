from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

import numpy as np

from lspr_imaging_app.processing.reference_selection import spot_peak_separation


def _bimodal_image(background: float, spot_value: float, *, spot_fraction: float = 0.05) -> np.ndarray:
    rng = np.random.default_rng(0)
    image = np.full((200, 200), background, dtype=np.float32)
    image += rng.normal(0.0, background * 0.002, image.shape).astype(np.float32)
    spot_count = int(image.size * spot_fraction)
    flat = image.reshape(-1)
    flat[:spot_count] = spot_value
    return image


class TestSpotPeakSeparation(unittest.TestCase):
    def test_uniform_image_has_no_contrast(self) -> None:
        image = np.full((100, 100), 40000.0, dtype=np.float32)
        self.assertEqual(spot_peak_separation(image), 0.0)

    def test_deeper_dark_spots_score_higher(self) -> None:
        shallow = _bimodal_image(background=50000.0, spot_value=40000.0)
        deep = _bimodal_image(background=50000.0, spot_value=20000.0)
        self.assertAlmostEqual(spot_peak_separation(shallow), 0.2, delta=0.01)
        self.assertAlmostEqual(spot_peak_separation(deep), 0.6, delta=0.01)

    def test_score_is_illumination_invariant(self) -> None:
        # This is the property that matters: two images with the same *relative*
        # spot depth but very different overall brightness (e.g. two wavelengths
        # where the light source/filter throughput differs) must score the same.
        # A raw min/max or percentile-range score would incorrectly favor the
        # brighter one instead of the one with the strongest true absorbance.
        dim = _bimodal_image(background=20000.0, spot_value=10000.0)
        bright = _bimodal_image(background=60000.0, spot_value=30000.0)
        self.assertAlmostEqual(spot_peak_separation(dim), spot_peak_separation(bright), places=2)

    def test_a_dark_band_darker_than_the_spot_floor_is_not_taken_for_the_spots(self) -> None:
        """04_Bulk (2026-12-16): a dark strip along the image bottom (~2-6 % of the background) formed the darkest peak and the
        old rule scored it (~0.97 at every wavelength) instead of the particles."""
        image = _bimodal_image(background=50000.0, spot_value=30000.0, spot_fraction=0.08)
        image[-30:, :] = np.random.default_rng(1).normal(2000.0, 300.0, (30, 200)).astype(np.float32)  # 15 % of the rows
        self.assertAlmostEqual(spot_peak_separation(image), 0.4, delta=0.01)

    def test_spots_only_darker_than_the_floor_give_no_score(self) -> None:
        image = _bimodal_image(background=50000.0, spot_value=5000.0)  # 10 % of the background: unlit, not spots
        self.assertEqual(spot_peak_separation(image), 0.0)


if __name__ == "__main__":
    unittest.main()

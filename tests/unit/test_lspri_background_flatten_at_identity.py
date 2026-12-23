"""`flatten_background_at` (the analysis scan's per-frame background removal) gives the same bytes on every input route.

For a camera frame (integer) it reuses its own float32 copy as the estimate's masked image and skips the "no value" check;
for a float32 frame it takes the ordinary route. These tests pin that both routes, and the whole-image `flatten_background`,
agree bit for bit, that no caller's array is written to, and that the no-valid-pixel fallback still reads the real values.
"""

from __future__ import annotations

import sys
import unittest

import numpy as np

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.image_tools.background.apply import apply_background, apply_background_at
    from lspr_imaging_app.image_tools.background.estimate import (
        BackgroundWeightsCache,
        RoiExclusion,
        flatten_background,
        flatten_background_at,
        grow_exclusion,
    )
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


def _frame(seed: int = 0, height: int = 120, width: int = 200) -> np.ndarray:
    """A 12-bit-like camera frame: smooth gain over a bright substrate, dark spots, noise, stored as uint16 multiples of 16."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:height, :width]
    level = 2400.0 * (1.0 + 0.05 * np.sin(xx / 40.0) + 0.04 * (yy / height - 0.5))
    for cy, cx in ((30, 40), (60, 120), (90, 170)):
        level[np.hypot(xx - cx, yy - cy) <= 8] *= 0.6
    noisy = level + rng.normal(0.0, 30.0, level.shape)
    return (np.clip(np.round(noisy / 16.0) * 16.0, 0, 65535)).astype(np.uint16)


def _exclusion(shape: tuple[int, int], seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    mask = np.zeros(shape, dtype=bool)
    for _ in range(25):
        mask |= np.hypot(xx - rng.integers(0, shape[1]), yy - rng.integers(0, shape[0])) <= rng.integers(3, 7)
    return mask


class FlattenAtIdentityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = _frame()
        self.shape = self.raw.shape
        self.excl = _exclusion(self.shape)
        self.ignore = np.zeros(self.shape, dtype=bool)
        self.ignore[10:25, 60:110] = True
        rng = np.random.default_rng(2)
        self.flat = np.sort(rng.choice(self.raw.size, self.raw.size // 3, replace=False))

    def _cases(self):
        for image_name, image in (("contiguous", self.raw), ("flipped view", self.raw[::-1, ::-1])):
            for dilation in (0, 2):
                grown = RoiExclusion(grow_exclusion(self.excl, dilation), dilation)
                for roi_name, roi in (("RoiExclusion", grown), ("plain array", self.excl)):
                    for ignore in (None, self.ignore):
                        yield f"{image_name}, dilation {dilation}, {roi_name}, ignore {ignore is not None}", image, dilation, roi, ignore

    def test_integer_route_equals_float_route_and_whole_image(self) -> None:
        for label, image, dilation, roi, ignore in self._cases():
            with self.subTest(label):
                kwargs = dict(sigma_px=24.0, binning=4, external_mask=ignore, exclusion_dilation_px=dilation, roi_exclusion=roi)
                at_int = flatten_background_at(image, self.flat, weights_cache=BackgroundWeightsCache(), **kwargs)
                at_float = flatten_background_at(image.astype(np.float32), self.flat, **kwargs)
                whole = flatten_background(image, **kwargs).reshape(-1)[self.flat]
                self.assertEqual(at_int.dtype, np.float32)
                self.assertEqual(at_int.tobytes(), at_float.tobytes())
                self.assertEqual(at_int.tobytes(), whole.tobytes())

    def test_weights_cache_hit_gives_same_bytes(self) -> None:
        cache = BackgroundWeightsCache()
        roi = RoiExclusion(self.excl, 0)
        first = flatten_background_at(self.raw, self.flat, sigma_px=24.0, binning=4, roi_exclusion=roi, weights_cache=cache)
        second = flatten_background_at(self.raw, self.flat, sigma_px=24.0, binning=4, roi_exclusion=roi, weights_cache=cache)
        self.assertEqual(cache.hits, 1)
        self.assertEqual(first.tobytes(), second.tobytes())

    def test_callers_arrays_are_not_written(self) -> None:
        raw_before = self.raw.copy()
        as_float = self.raw.astype(np.float32)
        float_before = as_float.copy()
        roi = RoiExclusion(self.excl.copy(), 0)
        roi.mask.setflags(write=False)  # as the scan shares it between frames
        flatten_background_at(self.raw, self.flat, sigma_px=24.0, binning=4, roi_exclusion=roi, external_mask=self.ignore)
        flatten_background_at(as_float, self.flat, sigma_px=24.0, binning=4, roi_exclusion=roi, external_mask=self.ignore)
        np.testing.assert_array_equal(self.raw, raw_before)
        np.testing.assert_array_equal(as_float, float_before)
        np.testing.assert_array_equal(roi.mask, self.excl)

    def test_no_valid_pixel_falls_back_to_the_real_values(self) -> None:
        everything = np.ones(self.shape, dtype=bool)
        at_int = flatten_background_at(self.raw, self.flat, sigma_px=24.0, binning=4, roi_exclusion=everything)
        at_float = flatten_background_at(self.raw.astype(np.float32), self.flat, sigma_px=24.0, binning=4, roi_exclusion=everything)
        self.assertEqual(at_int.tobytes(), at_float.tobytes())
        self.assertTrue(np.all(np.isfinite(at_int)))  # a zeroed image would have given no positive background

    def test_apply_at_equals_whole_apply(self) -> None:
        background = self.raw.astype(np.float32) * np.float32(0.97)
        background[5, :] = 0.0  # no positive background there: NaN
        whole = apply_background(self.raw, background, 2350.5).reshape(-1)[self.flat]
        at = apply_background_at(self.raw, background, 2350.5, self.flat)
        self.assertEqual(whole.tobytes(), at.tobytes())


if __name__ == "__main__":
    unittest.main()

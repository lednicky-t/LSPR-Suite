"""Display-side speed-ups of the Histogram / Image panels (2026-12-16, `docs/histogram_perf_audit_2026-12-16.md`):

- `step_decimation.decimate_steps`: what the Histogram plot draws when a curve has many more bins than pixels. It must
  leave ordinary curves untouched and keep the full curve's bounds exactly (the Y fit depends on them).
- `render.same_pixels` / `ImageRenderer._reuse_if_unchanged`: a re-render with bit-identical pixels hands back the
  previous array object, and anything else does not.
"""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace

import numpy as np

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.panels.histogram import compute
    from lspr_imaging_app.panels.histogram.step_decimation import MIN_BINS_PER_PIXEL, decimate_steps
    from lspr_imaging_app.panels.image.render import ImageRenderer, same_pixels
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


def _curve(bin_width: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    values = np.concatenate([rng.normal(30000, 2500, 200_000), rng.normal(42000, 3000, 600_000)])
    edges = compute.histogram_edges(bin_width)
    return edges, compute.population_counts(values, edges)


class DecimateStepsTest(unittest.TestCase):
    def test_few_bins_per_pixel_are_drawn_as_they_are(self) -> None:
        edges, values = _curve(64.0)  # 1024 bins
        width = values.size / MIN_BINS_PER_PIXEL  # just at the limit: fewer than the limit per pixel
        got_edges, got_values = decimate_steps(edges, values, (0.0, 65535.0), width + 1)
        self.assertIs(got_edges, edges)
        self.assertIs(got_values, values)

    def test_many_bins_keep_the_curves_bounds_and_only_its_own_values(self) -> None:
        edges, values = _curve(1.0)  # 65 535 bins
        for x_range in ((0.0, 65535.0), (20000.0, 21000.0), (-5.0, 70000.0)):
            with self.subTest(x_range=x_range):
                got_edges, got_values = decimate_steps(edges, values, x_range, 600)
                self.assertEqual(got_edges.size, got_values.size + 1)
                self.assertLess(got_values.size, values.size / 10)
                self.assertEqual((got_edges[0], got_edges[-1]), (edges[0], edges[-1]))
                self.assertEqual((got_values.min(), got_values.max()), (values.min(), values.max()))
                self.assertTrue(np.all(np.diff(got_edges) >= 0))
                self.assertTrue(np.isin(got_values, values).all())
                self.assertTrue(np.isin(got_edges, edges).all())  # only real bin edges

    def test_every_drawn_value_is_a_bin_less_than_a_pixel_away(self) -> None:
        """Whole range on 600 px: each drawn step carries the value of a real bin within one pixel of it (a block is at
        most one pixel wide; its lowest / highest bin may sit in the block's other half), and each block's lowest and
        highest bin are drawn, so no peak or dip is lost."""
        edges, values = _curve(1.0, seed=4)
        got_edges, got_values = decimate_steps(edges, values, (0.0, 65535.0), 600)
        pixel = (edges[-1] - edges[0]) / 600
        for left, right, value in zip(got_edges[:-1], got_edges[1:], got_values, strict=True):
            first = int(np.searchsorted(edges, left - pixel, side="left"))
            last = int(np.searchsorted(edges, right + pixel, side="right"))
            self.assertIn(value, values[max(0, first - 1) : last])
        block = int(np.floor(values.size / 600))  # the block size `decimate_steps` uses for the whole range
        for start in range(0, values.size, block):
            chunk = values[start : start + block]
            self.assertIn(chunk.max(), got_values)
            self.assertIn(chunk.min(), got_values)

    def test_zooming_in_gives_the_exact_bins_inside_the_view(self) -> None:
        edges, values = _curve(1.0)
        got_edges, got_values = decimate_steps(edges, values, (30000.0, 30400.0), 600)  # 400 bins on 600 px
        inside = (got_edges[:-1] >= 30000.0) & (got_edges[1:] <= 30400.0)
        np.testing.assert_array_equal(got_values[inside], values[30000:30400])


class SamePixelsTest(unittest.TestCase):
    def test_equal_frames_and_their_nan_are_the_same(self) -> None:
        a = np.random.default_rng(1).normal(1000, 50, (40, 50)).astype(np.float32)
        a[:3, :4] = np.nan
        self.assertTrue(same_pixels(a, a.copy()))

    def test_one_changed_pixel_shape_or_dtype_is_not_the_same(self) -> None:
        a = np.random.default_rng(1).normal(1000, 50, (40, 50)).astype(np.float32)
        b = a.copy()
        b[20, 20] = np.nextafter(b[20, 20], np.float32(np.inf))  # one ulp
        self.assertFalse(same_pixels(a, b))
        self.assertFalse(same_pixels(a, a.astype(np.float64)))
        self.assertFalse(same_pixels(a, a[:, :49].copy()))
        self.assertTrue(same_pixels(a[:, ::2], a[:, ::2].copy()))  # not contiguous: the plain comparison

    def test_the_renderer_hands_back_the_previous_frame_only_when_nothing_changed(self) -> None:
        holder = SimpleNamespace(_last_processed=None)
        reuse = ImageRenderer._reuse_if_unchanged
        request = SimpleNamespace(cube_index=0, wavelength_nm=500.0)
        first = np.arange(12, dtype=np.float32).reshape(3, 4)
        self.assertEqual(reuse(holder, request, first), (first, False))
        again, unchanged = reuse(holder, request, first.copy())  # e.g. a Display-range edit rendered the frame again
        self.assertIs(again, first)
        self.assertTrue(unchanged)
        changed = first + 1
        self.assertIs(reuse(holder, request, changed)[0], changed)
        other_frame = SimpleNamespace(cube_index=1, wavelength_nm=500.0)  # same pixels, another frame: not reused
        copy = changed.copy()
        self.assertIs(reuse(holder, other_frame, copy)[0], copy)


if __name__ == "__main__":
    unittest.main()

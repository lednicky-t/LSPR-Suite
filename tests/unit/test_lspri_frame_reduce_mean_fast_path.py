"""The mean-only fast path of `frame_reduce.reduce_frame` (the scan's case: a cached layout and the values at its pixels) gives, **bit for bit**,
what the general path gives (a whole processed frame), so a scan stays "same hash => same numbers" and `SCAN_ALGORITHM_VERSION` needs no bump.

Why a test of its own: the fast path (`_reduce_mean_from_layout`) re-implements the counting, the ignore-mask and NaN handling and the mean / standard
deviation arithmetic to save memory traffic (docs/scan_speed_2026-11-28.md). Every case below runs both paths on the same pixels and compares the
bytes of every result array, for the situations the shortcuts distinguish: nothing dropped, an ignore mask that touches no ROI pixel, one that does,
NaN pixels, a ROI with no or one valid pixel, reference ROIs, ROIs small and large (the two ways the mean is taken off), float64 input, and work
arrays reused from a bigger frame to a smaller one. No Qt, no files, small synthetic images.
"""

from __future__ import annotations

import sys
import threading
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import frame_reduce as fr
    from lspr_imaging_app.domain.roi_model import AreaRoi
    from lspr_imaging_app.domain.roi_shapes import Border, Circle
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

HEIGHT, WIDTH = 120, 170
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
CHROMATIC = np.array([[1.004, 0.0021, -2.4], [-0.0017, 0.9985, 1.3]])
BORDER = Border(4.0, 4.0)


def _roi_grid(diameter: float, rows: int = 3, cols: int = 4, references: tuple[int, ...] = ()) -> list[AreaRoi]:
    rois = []
    for r in range(rows):
        for c in range(cols):
            k = r * cols + c + 1
            rois.append(AreaRoi(k, (c + 1) * WIDTH / (cols + 1), (r + 1) * HEIGHT / (rows + 1), Circle(diameter), role="reference" if k in references else "sample"))
    return rois


def _image(seed: int = 0, dtype=np.float32) -> np.ndarray:
    return np.random.default_rng(seed).normal(1000.0, 60.0, (HEIGHT, WIDTH)).astype(dtype)


def _both(rois, image, ignore=None, affine=IDENTITY, exclusion=fr.EXCLUDE_ALL_SAMPLE_ROIS):
    """(general path result, fast path result) on the same pixels."""
    rs = fr.build_roi_set(rois, BORDER)
    layout = fr.build_layout(rs, affine, image.shape, exclusion)
    general = fr.reduce_frame(rs, image, ignore, affine, ("mean",), exclusion_mode=exclusion, layout=layout)
    fast = fr.reduce_frame(rs, None, ignore, affine, ("mean",), exclusion_mode=exclusion, layout=layout, layout_values=image.reshape(-1)[layout.needed_flat])
    return general, fast


class MeanFastPathTests(unittest.TestCase):
    def assert_same(self, general: fr.FrameReduction, fast: fr.FrameReduction) -> None:
        self.assertEqual(general.methods, fast.methods)
        pairs = {"mean": (general.values["mean"], fast.values["mean"]), "std": (general.std, fast.std), "n_valid": (general.n_valid, fast.n_valid),
                 "n_nominal": (general.n_nominal, fast.n_nominal), "n_masked": (general.n_masked, fast.n_masked)}
        for name, (a, b) in pairs.items():
            self.assertEqual(a.dtype, b.dtype, name)
            self.assertEqual(a.shape, b.shape, name)
            self.assertEqual(a.tobytes(), b.tobytes(), f"{name} differs")  # bytes, not allclose: the point is that nothing moved

    def test_nothing_dropped(self):
        for diameter in (6.0, 12.0, 24.0):  # ROIs of tens of pixels (gather) and of hundreds (block by block)
            with self.subTest(diameter=diameter):
                self.assert_same(*_both(_roi_grid(diameter), _image(1), affine=CHROMATIC))

    def test_ignore_mask_touching_no_roi_pixel(self):
        ignore = np.zeros((HEIGHT, WIDTH), dtype=bool)
        ignore[0:2, 0:2] = True  # a corner no ROI reaches
        general, fast = _both(_roi_grid(14.0), _image(2), ignore)
        self.assert_same(general, fast)
        self.assertEqual(int(fast.n_masked.sum()), 0)

    def test_ignore_mask_over_some_rois(self):
        ignore = np.zeros((HEIGHT, WIDTH), dtype=bool)
        ignore[20:60, 30:90] = True
        for diameter in (6.0, 14.0, 24.0):
            with self.subTest(diameter=diameter):
                general, fast = _both(_roi_grid(diameter), _image(3), ignore, CHROMATIC)
                self.assert_same(general, fast)
                self.assertGreater(int(fast.n_masked.sum()), 0)  # the mask really removed pixels in this case

    def test_ignore_mask_of_another_shape_is_ignored_as_before(self):
        self.assert_same(*_both(_roi_grid(14.0), _image(4), np.ones((10, 10), dtype=bool)))

    def test_nan_pixels(self):
        image = _image(5)
        image[30:50, 40:80] = np.nan  # a block over several ROIs
        image[::7, ::5] = np.nan  # scattered
        general, fast = _both(_roi_grid(16.0), image, affine=CHROMATIC)
        self.assert_same(general, fast)
        self.assertTrue((fast.n_valid < fast.n_nominal).any())

    def test_nan_and_ignore_together(self):
        image = _image(6)
        image[25:40, 20:60] = np.nan
        ignore = np.zeros((HEIGHT, WIDTH), dtype=bool)
        ignore[35:70, 50:110] = True
        self.assert_same(*_both(_roi_grid(18.0), image, ignore, CHROMATIC))

    def test_roi_without_valid_pixel_and_roi_with_one(self):
        rois = _roi_grid(10.0, rows=1, cols=3)
        image = _image(7)
        rs = fr.build_roi_set(rois, BORDER)
        layout = fr.build_layout(rs, IDENTITY, image.shape, fr.EXCLUDE_ALL_SAMPLE_ROIS)
        flat = image.reshape(-1)
        first = layout.sample_flat[layout.sample_roi == 0]
        flat[first] = np.nan  # ROI 0: no valid sample pixel
        second = layout.sample_flat[layout.sample_roi == 1]
        flat[second[1:]] = np.nan  # ROI 1: exactly one valid sample pixel
        general, fast = _both(rois, image)
        self.assert_same(general, fast)
        self.assertEqual(int(fast.n_valid[1, fr.SAMPLE]), 1)
        self.assertTrue(np.isnan(fast.values["mean"][0, fr.SAMPLE]))

    def test_reference_rois(self):
        rois = _roi_grid(12.0, references=(2, 7))
        ignore = np.zeros((HEIGHT, WIDTH), dtype=bool)
        ignore[10:50, 60:120] = True
        self.assert_same(*_both(rois, _image(8), ignore))

    def test_no_exclusion_mode(self):
        self.assert_same(*_both(_roi_grid(14.0), _image(9), exclusion="none"))

    def test_float64_input_keeps_its_precision(self):
        self.assert_same(*_both(_roi_grid(14.0), _image(10, np.float64)))

    def test_work_arrays_reused_from_a_bigger_frame(self):
        fr.release_scratch()
        self.assert_same(*_both(_roi_grid(24.0), _image(11)))  # makes the arrays big
        self.assert_same(*_both(_roi_grid(6.0, rows=2, cols=2), _image(12)))  # then small ones inside them
        self.assert_same(*_both(_roi_grid(20.0, rows=4, cols=5), _image(13)))  # then bigger again

    def test_threads_do_not_share_work_arrays(self):
        results: dict[int, tuple] = {}

        def run(seed: int) -> None:
            for _ in range(20):
                results[seed] = _both(_roi_grid(16.0), _image(seed), affine=CHROMATIC)
                self.assertEqual(results[seed][0].values["mean"].tobytes(), results[seed][1].values["mean"].tobytes())

        threads = [threading.Thread(target=run, args=(seed,)) for seed in (20, 21, 22, 23)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for general, fast in results.values():
            self.assert_same(general, fast)

    def test_other_methods_keep_the_general_path(self):
        rs = fr.build_roi_set(_roi_grid(12.0), BORDER)
        image = _image(30)
        layout = fr.build_layout(rs, IDENTITY, image.shape, fr.EXCLUDE_ALL_SAMPLE_ROIS)
        values = image.reshape(-1)[layout.needed_flat]
        methods = ("mean", "median")
        a = fr.reduce_frame(rs, image, None, IDENTITY, methods, layout=layout)
        b = fr.reduce_frame(rs, None, None, IDENTITY, methods, layout=layout, layout_values=values)
        for m in methods:
            self.assertEqual(a.values[m].tobytes(), b.values[m].tobytes())

    def test_stage_timers_are_filled(self):
        rs = fr.build_roi_set(_roi_grid(12.0), BORDER)
        image = _image(31)
        layout = fr.build_layout(rs, IDENTITY, image.shape, fr.EXCLUDE_ALL_SAMPLE_ROIS)
        timers: dict[str, float] = {}
        fr.reduce_frame(rs, None, None, IDENTITY, ("mean",), layout=layout, layout_values=image.reshape(-1)[layout.needed_flat], timers=timers)
        self.assertEqual(len(timers), 4)
        self.assertTrue(all(v >= 0.0 for v in timers.values()))


def _counts(seed: int = 0, high: int = 65535) -> np.ndarray:
    """Raw camera counts as the scan's chunk reads give them: whole numbers of 16 bits, as float32."""
    return np.random.default_rng(seed).integers(0, high + 1, (HEIGHT, WIDTH), dtype=np.uint16).astype(np.float32)


class WholeCountsSumsTests(MeanFastPathTests):
    """``whole_counts=True`` (2026-12-01): the mean's sums by ``np.add.reduceat`` instead of ``np.bincount``. The same bytes as the general path,
    because sums of whole numbers of 16 bits are exact in float64 in any order. Every case of the class above runs again on raw counts with the
    flag set (``_both`` is replaced below), plus the cases the reduceat call itself must get right: full-scale counts, empty blocks (a reference
    ROI has no ring pixels), a ROI with every pixel dropped."""

    def setUp(self) -> None:
        global _both
        self._saved_both = _both

        def both_on_counts(rois, image, ignore=None, affine=IDENTITY, exclusion=fr.EXCLUDE_ALL_SAMPLE_ROIS):
            counts = np.where(np.isnan(image), np.nan, np.rint(image)).astype(image.dtype)  # the class above's images, made whole
            rs = fr.build_roi_set(rois, BORDER)
            layout = fr.build_layout(rs, affine, counts.shape, exclusion)
            general = fr.reduce_frame(rs, counts, ignore, affine, ("mean",), exclusion_mode=exclusion, layout=layout)
            fast = fr.reduce_frame(
                rs, None, ignore, affine, ("mean",), exclusion_mode=exclusion, layout=layout,
                layout_values=counts.reshape(-1)[layout.needed_flat], whole_counts=True,
            )
            return general, fast

        _both = both_on_counts

    def tearDown(self) -> None:
        global _both
        _both = self._saved_both

    def test_full_scale_counts(self):
        ignore = np.zeros((HEIGHT, WIDTH), dtype=bool)
        ignore[20:60, 30:90] = True
        for diameter in (6.0, 24.0, 60.0):
            with self.subTest(diameter=diameter):
                self.assert_same(*_both(_roi_grid(diameter, rows=1, cols=2), np.full((HEIGHT, WIDTH), 65535.0, dtype=np.float32), ignore, CHROMATIC))
                self.assert_same(*_both(_roi_grid(diameter), _counts(40), ignore, CHROMATIC))

    def test_reference_rois_have_empty_ring_blocks(self):
        rois = _roi_grid(12.0, references=(1, 2, 12))  # the first and the last ROI too: empty blocks at both ends
        self.assert_same(*_both(rois, _counts(41)))

    def test_roi_with_every_pixel_dropped(self):
        rois = _roi_grid(10.0, rows=1, cols=3)
        rs = fr.build_roi_set(rois, BORDER)
        layout = fr.build_layout(rs, IDENTITY, (HEIGHT, WIDTH), fr.EXCLUDE_ALL_SAMPLE_ROIS)
        image = _counts(42)
        flat = image.reshape(-1)
        flat[layout.sample_flat[layout.sample_roi == 1]] = np.nan
        flat[layout.ring_flat[layout.ring_roi == 2]] = np.nan
        general, fast = _both(rois, image)
        self.assert_same(general, fast)
        self.assertTrue(np.isnan(fast.values["mean"][1, fr.SAMPLE]))

    def test_the_flag_changes_nothing_on_counts(self):
        """Flag on and off, same counts: the same bytes (this is the scan's own choice, per frame)."""
        rs = fr.build_roi_set(_roi_grid(14.0, references=(5,)), BORDER)
        layout = fr.build_layout(rs, CHROMATIC, (HEIGHT, WIDTH), fr.EXCLUDE_ALL_SAMPLE_ROIS)
        values = _counts(43).reshape(-1)[layout.needed_flat]
        on = fr.reduce_frame(rs, None, None, CHROMATIC, ("mean",), layout=layout, layout_values=values, whole_counts=True)
        off = fr.reduce_frame(rs, None, None, CHROMATIC, ("mean",), layout=layout, layout_values=values)
        self.assert_same(off, on)


if __name__ == "__main__":
    unittest.main()

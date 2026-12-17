"""Tests for `panels/histogram/compute.py`'s `redraw_counts`: the numeric half of a Histogram redraw that runs on a
worker thread (no Qt, no files). It must give exactly what the redraw used to compute inline, and never modify
what it is handed (the frame, the area-selection region and the ignore mask are shared with the GUI thread).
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
    from lspr_imaging_app.panels.histogram import compute
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


def _frame() -> np.ndarray:
    frame = np.random.default_rng(3).normal(2000.0, 300.0, (90, 120)).astype(np.float32)
    frame[:6, :10] = np.nan
    return frame


def _region() -> np.ndarray:
    region = np.zeros((90, 120), bool)
    region[20:70, 30:100] = True
    return region


def _ignore() -> np.ndarray:
    mask = np.zeros((90, 120), bool)
    mask[40:60, 50:80] = True
    return mask


def _inline(image, region, ignore_mask, edges):
    """What the panel computed inline before the worker existed (the reference)."""
    if region is not None:
        image = np.where(region, image, np.float32(np.nan))
    total = int(np.count_nonzero(np.isfinite(image)))
    return (
        image,
        total,
        compute.population_counts(image, edges),
        None if ignore_mask is None else compute.population_counts(image[ignore_mask], edges),
    )


class RedrawCountsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.edges = compute.histogram_edges(256.0, floor=0.0, ceiling=4096.0)

    def test_matches_the_inline_computation_in_every_combination(self) -> None:
        for name, region, ignore in (
            ("plain", None, None),
            ("area selection", _region(), None),
            ("ignore mask", None, _ignore()),
            ("both", _region(), _ignore()),
        ):
            with self.subTest(name):
                image, total, all_counts, ignore_counts = _inline(_frame(), region, ignore, self.edges)
                result = compute.redraw_counts(_frame(), region, ignore, self.edges)
                self.assertEqual(result.total_pixels, total)
                np.testing.assert_array_equal(result.all_counts, all_counts)
                if ignore is None:
                    self.assertIsNone(result.ignore_counts)
                else:
                    np.testing.assert_array_equal(result.ignore_counts, ignore_counts)

    def test_in_domain_is_the_selection_size_or_the_whole_frame(self) -> None:
        self.assertEqual(compute.redraw_counts(_frame(), None, None, self.edges).in_domain, 90 * 120)
        self.assertEqual(compute.redraw_counts(_frame(), _region(), None, self.edges).in_domain, 50 * 70)

    def test_pixels_outside_the_selection_count_as_no_data(self) -> None:
        frame, region = _frame(), _region()
        result = compute.redraw_counts(frame, region, None, self.edges)
        self.assertEqual(result.total_pixels, int(np.count_nonzero(np.isfinite(frame) & region)))
        expected, _ = np.histogram(frame[region & np.isfinite(frame)].astype(np.float64), bins=self.edges)
        np.testing.assert_array_equal(result.all_counts, expected)

    def test_the_counts_are_the_numpy_histogram_of_the_finite_pixels(self) -> None:
        frame = _frame()
        expected, _ = np.histogram(frame[np.isfinite(frame)].astype(np.float64), bins=self.edges)
        np.testing.assert_array_equal(compute.redraw_counts(frame, None, None, self.edges).all_counts, expected)

    def test_nothing_it_is_given_is_modified(self) -> None:
        frame, region, ignore = _frame(), _region(), _ignore()
        region.setflags(write=False)  # the shared arrays are read-only in the app; a write would raise
        ignore.setflags(write=False)
        frame.setflags(write=False)
        before = (frame.copy(), region.copy(), ignore.copy(), self.edges.copy())
        compute.redraw_counts(frame, region, ignore, self.edges)
        np.testing.assert_array_equal(frame, before[0])
        np.testing.assert_array_equal(region, before[1])
        np.testing.assert_array_equal(ignore, before[2])
        np.testing.assert_array_equal(self.edges, before[3])

    def test_extra_regions_are_counted_besides_the_whole_frame(self) -> None:
        """The "Everything" view: the frame is not narrowed, and each extra map gets the counts of its own finite pixels."""
        frame, region = _frame(), _region()
        result = compute.redraw_counts(frame, None, None, self.edges, {"selection": region})
        whole = compute.redraw_counts(frame, None, None, self.edges)
        np.testing.assert_array_equal(result.all_counts, whole.all_counts)  # the frame's curve is untouched
        inside = frame[region & np.isfinite(frame)].astype(np.float64)
        expected, _ = np.histogram(inside, bins=self.edges)
        np.testing.assert_array_equal(result.region_counts["selection"], expected)
        self.assertEqual(whole.region_counts, {})

    def test_a_frame_without_values_gives_zero_counts(self) -> None:
        result = compute.redraw_counts(np.full((20, 30), np.nan, np.float32), None, None, self.edges)
        self.assertEqual(result.total_pixels, 0)
        self.assertEqual(float(result.all_counts.sum()), 0.0)

    def test_roi_counts_equal_what_the_gui_thread_used_to_count(self) -> None:
        """The ROI curves moved to the worker (2026-12-16). The panel used to count them on the GUI thread as
        `population_counts(image[mask])` on the (selection-narrowed) frame: the same numbers, bin for bin."""
        sample, reference = np.zeros((90, 120), bool), np.zeros((90, 120), bool)
        sample[:30, :40] = True  # overlaps the NaN corner and lies partly outside the area selection
        reference[50:80, 60:110] = True
        masks = {"sample": sample, "reference": reference, "sel_sample": sample, "sel_reference": None}
        for name, region in (("whole frame", None), ("area selection", _region())):
            with self.subTest(name):
                result = compute.redraw_counts(_frame(), region, None, self.edges, roi_masks=masks)
                narrowed = _frame() if region is None else np.where(region, _frame(), np.float32(np.nan))
                for curve in ("sample", "reference", "sel_sample"):
                    old = compute.population_counts(narrowed[masks[curve]], self.edges)
                    np.testing.assert_array_equal(result.roi_counts[curve], old)
                self.assertIsNone(result.roi_counts["sel_reference"])
        self.assertEqual(compute.redraw_counts(_frame(), None, None, self.edges).roi_counts, {})


def _awkward_frame(shape: tuple[int, int], seed: int) -> np.ndarray:
    """A float32 frame with every case a bin boundary can get wrong: values exactly on edges, one float32 step either
    side of them, the last edge, below the first and above the last edge, NaN and both infinities."""
    rng = np.random.default_rng(seed)
    frame = rng.uniform(-200.0, 66000.0, shape).astype(np.float32)
    flat = frame.reshape(-1)
    edges_hit = rng.integers(0, 65536, flat.size // 4).astype(np.float32)
    flat[: edges_hit.size] = edges_hit
    near = rng.integers(1, 65536, flat.size // 8).astype(np.float32)
    flat[edges_hit.size : edges_hit.size + near.size] = np.nextafter(near, np.float32(0.0))
    after = flat.size // 2
    flat[after : after + near.size] = np.nextafter(near, np.float32(1e9))
    flat[-7:] = [np.nan, np.inf, -np.inf, 65535.0, 65536.0, 0.0, -0.0]
    flat[rng.random(flat.size) < 0.02] = np.nan
    return frame


class BinCodesTest(unittest.TestCase):
    """`bin_codes`, the counting since 2026-12-17: the same counts as the sorting path (`np.histogram`), bin for bin,
    for every bin width and every curve. A difference here would change what the Histogram shows."""

    def _assert_same(self, result: compute.RedrawCounts, reference: compute.RedrawCounts) -> None:
        self.assertEqual(result.total_pixels, reference.total_pixels)
        self.assertEqual(result.in_domain, reference.in_domain)
        np.testing.assert_array_equal(result.all_counts, reference.all_counts)
        for mine, theirs in ((result.ignore_counts, reference.ignore_counts),):
            if theirs is None:
                self.assertIsNone(mine)
            else:
                np.testing.assert_array_equal(mine, theirs)
        self.assertEqual(result.region_counts.keys(), reference.region_counts.keys())
        for name in reference.region_counts:
            np.testing.assert_array_equal(result.region_counts[name], reference.region_counts[name])
        self.assertEqual(result.roi_counts.keys(), reference.roi_counts.keys())
        for name, theirs in reference.roi_counts.items():
            if theirs is None:
                self.assertIsNone(result.roi_counts[name])
            else:
                np.testing.assert_array_equal(result.roi_counts[name], theirs)

    def test_same_counts_as_sorting_for_every_bin_width_and_curve(self) -> None:
        rng = np.random.default_rng(11)
        frame = _awkward_frame((150, 170), seed=5)
        region = rng.random(frame.shape) < 0.6
        ignore = rng.random(frame.shape) < 0.1
        extra = {"selection": rng.random(frame.shape) < 0.3, "lock": rng.random(frame.shape) < 0.5}
        rois = {"sample": rng.random(frame.shape) < 0.2, "reference": rng.random(frame.shape) < 0.05, "sel_sample": None}
        for width in (1.0, 3.0, 7.0, 16.0, 100.0, 512.0, 65535.0):
            edges = compute.histogram_edges(width)
            self.assertIsNotNone(compute.bin_codes(frame, edges))  # the fast path really ran
            for name, (reg, extras) in {"whole": (None, extra), "selection": (region, {})}.items():
                with self.subTest(width=width, view=name):
                    self._assert_same(
                        compute.redraw_counts(frame, reg, ignore, edges, extras, rois),
                        compute._redraw_counts_by_sorting(frame, reg, ignore, edges, extras, rois),
                    )

    def test_a_selection_is_counted_inside_its_bounding_box_with_the_same_counts(self) -> None:
        """With an area selection only its bounding box is coded (2026-12-17): small, irregular and empty selections."""
        rng = np.random.default_rng(12)
        frame = _awkward_frame((150, 170), seed=9)
        small = np.zeros(frame.shape, bool)
        small[40:55, 100:130] = True
        ring = np.zeros(frame.shape, bool)
        ring[10:140, 20:30] = ring[10:20, 20:160] = True
        empty = np.zeros(frame.shape, bool)
        ignore = rng.random(frame.shape) < 0.1
        rois = {"sample": rng.random(frame.shape) < 0.2, "sel_reference": None}
        edges = compute.histogram_edges(16.0)
        for name, region in (("small", small), ("irregular", ring), ("empty", empty)):
            with self.subTest(name):
                self._assert_same(
                    compute.redraw_counts(frame, region, ignore, edges, None, rois),
                    compute._redraw_counts_by_sorting(frame, region, ignore, edges, None, rois),
                )

    def test_edges_not_starting_at_zero(self) -> None:
        frame = _awkward_frame((60, 80), seed=8)
        edges = compute.histogram_edges(256.0, floor=1000.0, ceiling=40000.0)
        self.assertIsNotNone(compute.bin_codes(frame, edges))
        self._assert_same(compute.redraw_counts(frame, None, None, edges), compute._redraw_counts_by_sorting(frame, None, None, edges))

    def test_sixteen_bit_frames_count_directly(self) -> None:
        frame = np.random.default_rng(2).integers(0, 65536, (70, 90)).astype(np.uint16)
        frame.reshape(-1)[:3] = [0, 65535, 512]
        for width in (1.0, 16.0, 512.0):
            edges = compute.histogram_edges(width)
            self.assertIsNotNone(compute.bin_codes(frame, edges))
            self._assert_same(compute.redraw_counts(frame, None, None, edges), compute._redraw_counts_by_sorting(frame, None, None, edges))

    def test_falls_back_to_sorting_where_it_could_not_be_exact(self) -> None:
        """float64 pixels, a fractional bin width or uneven edges: no codes, and the counts still match `np.histogram`."""
        frame64 = _awkward_frame((40, 50), seed=4).astype(np.float64)
        frame32 = _awkward_frame((40, 50), seed=4)
        for frame, edges in (
            (frame64, compute.histogram_edges(16.0)),
            (frame32, compute.histogram_edges(2.5)),
            (frame32, np.array([0.0, 10.0, 30.0, 65535.0])),
        ):
            with self.subTest(dtype=str(frame.dtype), edges=edges[:3]):
                self.assertIsNone(compute.bin_codes(frame, edges))
                expected, _ = np.histogram(frame[np.isfinite(frame)], bins=edges)
                np.testing.assert_array_equal(compute.redraw_counts(frame, None, None, edges).all_counts, expected)

    def test_does_not_modify_its_input(self) -> None:
        frame = _awkward_frame((40, 50), seed=6)
        frame.setflags(write=False)
        before = frame.copy()
        compute.bin_codes(frame, compute.histogram_edges(16.0))
        np.testing.assert_array_equal(frame, before)


class FiniteMinMaxTest(unittest.TestCase):
    """`finite_min_max`: the Highlight range's seed and Reset (2026-12-16: no copy of the finite pixels)."""

    def test_skips_nan(self) -> None:
        frame = _frame()
        finite = frame[np.isfinite(frame)]
        self.assertEqual(compute.finite_min_max(frame), (float(finite.min()), float(finite.max())))

    def test_skips_infinite_values_too(self) -> None:
        frame = _frame()
        frame[50, 50], frame[51, 51] = np.inf, -np.inf
        finite = frame[np.isfinite(frame)]
        self.assertEqual(compute.finite_min_max(frame), (float(finite.min()), float(finite.max())))

    def test_none_without_finite_pixels(self) -> None:
        self.assertIsNone(compute.finite_min_max(np.full((4, 5), np.nan, np.float32)))
        self.assertIsNone(compute.finite_min_max(np.full((4, 5), np.inf, np.float32)))
        self.assertIsNone(compute.finite_min_max(np.zeros((0, 5), np.float32)))


if __name__ == "__main__":
    unittest.main()

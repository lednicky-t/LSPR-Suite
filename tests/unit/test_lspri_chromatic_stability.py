"""Unit tests for the chromatic stability check (`image_tools/chromatic/stability.py`): does one static correction fit every cube?

Ground truth comes from synthetic dark-disk frames with a known transform per wavelength (`tests/_lspri_chromatic_synthetic.py`). A cube
made with a different magnification per nm has a *known* difference from the others (scale difference x wavelength offset x distance from
the image centre), so the reported px shift is checked against the truth, not against another measurement.
"""

from __future__ import annotations

import sys
import unittest
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.image_tools.chromatic import auto_landmarks as al
    from lspr_imaging_app.image_tools.chromatic import stability as st
    from lspr_imaging_app.image_tools.chromatic.wavelength_interpolation import sampled_wavelengths
    from lspr_imaging_app.progress import Cancelled
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

from tests import _lspri_chromatic_synthetic as synth  # noqa: E402


def _params(count: int = 12) -> al.AutoLandmarkParams:
    wavelengths = synth.WAVELENGTHS
    samples = sampled_wavelengths(list(wavelengths), al.sample_count_for_stride(len(wavelengths), 2))
    return al.AutoLandmarkParams(
        reference_wavelength_nm=synth.REFERENCE_NM,
        all_wavelengths_nm=wavelengths,
        sample_wavelengths_nm=tuple(samples),
        landmark_count=count,
    )


def _loader(drifted_cubes: dict[int, float] | None = None):
    """Frames per (cube, wavelength). `drifted_cubes`: cube -> its own SCALE_PER_NM (the others use the module's)."""
    drifted_cubes = drifted_cubes or {}

    def load(cube: int, wavelength_nm: float) -> np.ndarray:
        if cube in drifted_cubes:
            with mock.patch.object(synth, "SCALE_PER_NM", drifted_cubes[cube]):
                return synth.make_frame(wavelength_nm, seed=cube)
        return synth.make_frame(wavelength_nm, seed=cube)

    return load


class ProbeCubesTest(unittest.TestCase):
    def test_five_evenly_spread_cubes(self) -> None:
        self.assertEqual(st.probe_cubes(range(101)), (0, 25, 50, 75, 100))
        self.assertEqual(st.probe_cubes(range(314)), (0, 78, 157, 235, 313))  # the lab dataset: round(f * 313)

    def test_a_short_run_drops_duplicates(self) -> None:
        self.assertEqual(st.probe_cubes([0, 1]), (0, 1))
        self.assertEqual(st.probe_cubes([7]), (7,))
        self.assertEqual(st.probe_cubes([]), ())

    def test_uses_the_position_in_the_list_not_the_cube_number(self) -> None:
        self.assertEqual(st.probe_cubes([10, 20, 30, 40, 50]), (10, 20, 30, 40, 50))
        self.assertEqual(st.probe_cubes([5, 9, 100]), (5, 9, 100))


class CompareTransformsTest(unittest.TestCase):
    SHAPE = (300, 450)

    def test_identical_corrections_differ_by_nothing(self) -> None:
        matrix = np.array([[1.002, 0.0, -0.4], [0.0, 1.002, 0.3]])
        rms, worst, _ = st.compare_transforms({600.0: matrix}, {600.0: matrix.copy()}, self.SHAPE, 550.0)
        self.assertEqual((rms, worst), (0.0, 0.0))

    def test_a_pure_shift_is_that_shift_everywhere(self) -> None:
        base = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        shifted = np.array([[1.0, 0.0, 0.3], [0.0, 1.0, 0.4]])
        rms, worst, at = st.compare_transforms({600.0: base}, {600.0: shifted}, self.SHAPE, 550.0)
        self.assertAlmostEqual(rms, 0.5, places=9)
        self.assertAlmostEqual(worst, 0.5, places=9)
        self.assertEqual(at, 600.0)

    def test_a_scale_difference_is_largest_at_the_corners(self) -> None:
        base = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        bigger = np.array([[1.001, 0.0, 0.0], [0.0, 1.001, 0.0]])  # about the origin: the far corner (449, 299) moves 0.001 * its distance
        _rms, worst, _ = st.compare_transforms({600.0: base}, {600.0: bigger}, self.SHAPE, 550.0)
        self.assertAlmostEqual(worst, 0.001 * float(np.hypot(449, 299)), places=6)

    def test_the_reference_wavelength_is_left_out(self) -> None:
        base = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        shifted = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 0.0]])
        self.assertEqual(st.compare_transforms({550.0: base}, {550.0: shifted}, self.SHAPE, 550.0)[:2], (0.0, 0.0))

    def test_correction_extent_is_how_far_it_moves_the_corner(self) -> None:
        grow = np.array([[1.01, 0.0, 0.0], [0.0, 1.01, 0.0]])
        self.assertAlmostEqual(st.correction_extent_px({600.0: grow}, self.SHAPE), 0.01 * float(np.hypot(449, 299)), places=6)


class LandmarkAreaGeometryTest(unittest.TestCase):
    """The 'inside the landmarks' number (2026-12-22): hull, overlap, area, and the worst point over an area."""

    SQUARE = np.array([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)])

    def test_the_hull_keeps_only_the_outer_corners(self) -> None:
        points = np.vstack([self.SQUARE, [(50.0, 50.0), (20.0, 70.0), (100.0, 50.0)]])  # inside and on an edge
        hull = st.convex_hull(points)
        self.assertEqual(sorted(map(tuple, hull)), sorted(map(tuple, self.SQUARE)))
        self.assertAlmostEqual(st.polygon_area(hull), 10000.0)

    def test_too_few_or_collinear_points_have_no_area(self) -> None:
        self.assertEqual(st.polygon_area(st.convex_hull(np.array([(0.0, 0.0), (5.0, 5.0)]))), 0.0)
        self.assertEqual(st.polygon_area(st.convex_hull(np.array([(0.0, 0.0), (5.0, 5.0), (10.0, 10.0)]))), 0.0)

    def test_the_overlap_of_two_squares(self) -> None:
        other = st.convex_hull(self.SQUARE + 50.0)
        overlap = st.intersect_convex(st.convex_hull(self.SQUARE), other)
        self.assertAlmostEqual(st.polygon_area(overlap), 2500.0)
        apart = st.intersect_convex(st.convex_hull(self.SQUARE), st.convex_hull(self.SQUARE + 500.0))
        self.assertEqual(len(apart), 0)

    def test_the_worst_point_inside_is_at_a_corner_and_matches_dense_sampling(self) -> None:
        base = {600.0: np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])}
        other = {600.0: np.array([[1.001, 0.0002, 0.05], [-0.0003, 0.999, -0.02]])}
        hull = st.convex_hull(self.SQUARE + (30.0, 10.0))
        exact = st.worst_inside_px(base, other, hull, 550.0)
        xs, ys = np.meshgrid(np.linspace(30, 130, 201), np.linspace(10, 110, 201))
        dense = np.column_stack([xs.ravel(), ys.ravel()])
        sampled = float(np.hypot(*(st._apply(other[600.0], dense) - st._apply(base[600.0], dense)).T).max())
        self.assertAlmostEqual(exact, sampled, places=9)  # the dense grid has the corners too, so they agree exactly

    def test_no_area_gives_nan_and_the_reference_wavelength_is_left_out(self) -> None:
        base = {550.0: np.eye(2, 3), 600.0: np.eye(2, 3)}
        shifted = {550.0: np.array([[1.0, 0.0, 9.0], [0.0, 1.0, 0.0]]), 600.0: np.eye(2, 3)}
        self.assertTrue(np.isnan(st.worst_inside_px(base, shifted, np.zeros((0, 2)), 550.0)))
        self.assertEqual(st.worst_inside_px(base, shifted, self.SQUARE, 550.0), 0.0)


class OddOneOutTest(unittest.TestCase):
    def _result(self, pairs) -> st.StabilityResult:
        return st.StabilityResult(0, 550.0, (), 5.0, (100, 100), pairs=tuple(pairs))

    def test_the_cube_unlike_the_others_is_named_with_how_well_the_rest_agree(self) -> None:
        result = self._result([(0, 1, 1.2), (0, 2, 1.5), (0, 3, 1.1), (1, 2, 0.2), (1, 3, 0.15), (2, 3, 0.25)])
        odd = result.odd_one_out()
        self.assertEqual(odd.cube_index, 0)
        self.assertAlmostEqual(odd.median_px, 1.2)
        self.assertAlmostEqual(odd.rest_max_px, 0.25)
        self.assertAlmostEqual(result.peer_median_px(1), 0.2)

    def test_below_three_cubes_there_is_no_odd_one(self) -> None:
        self.assertIsNone(self._result([(0, 1, 2.0)]).odd_one_out())
        self.assertIsNone(self._result([]).odd_one_out())
        self.assertIsNone(self._result([]).peer_median_px(0))


def _check(cubes, load, *, spectral=None, baseline_cube: int = 0, **extra) -> st.StabilityResult:
    """What Run does: the landmark fit of the reference cube first, then the check on `cubes` with that fit as the baseline."""
    params = _params()
    baseline = al.detect_and_track(params, lambda wavelength: load(baseline_cube, wavelength))
    return st.run_stability_check(
        params, baseline_cube, baseline, cubes, load, spectral_cubes=spectral if spectral is not None else (baseline_cube, *cubes), **extra
    )


class StabilityCheckTest(unittest.TestCase):
    def test_cubes_with_the_same_optics_agree_within_the_noise(self) -> None:
        result = _check((1, 2), _loader(), spectral=(0, 1, 2))
        self.assertEqual([row.cube_index for row in result.rows], [0, 1, 2])
        self.assertTrue(result.rows[0].is_reference)
        self.assertEqual(result.rows[0].max_px, 0.0)
        self.assertTrue(result.stable, [(r.cube_index, r.max_px) for r in result.rows])
        self.assertLess(result.worst.max_px, st.STABLE_MAX_PX)
        self.assertGreater(result.correction_px, 0.5)  # the correction itself is a few px: the differences are small against it
        self.assertEqual(result.image_shape, synth.SHAPE)

    def test_a_cube_with_different_optics_is_found_and_measured_in_px(self) -> None:
        drift_scale = 2 * synth.SCALE_PER_NM
        result = _check((1, 2), _loader({2: drift_scale}), spectral=(0, 1, 2))
        worst = result.worst
        self.assertEqual(worst.cube_index, 2)
        self.assertFalse(result.stable)
        # Truth: the scale per nm differs by `synth.SCALE_PER_NM`; at the far wavelength (60 nm from the reference) a corner point of the grid
        # (distance from the image centre = half the diagonal, 270 px) is displaced by that much.
        expected = synth.SCALE_PER_NM * 60.0 * float(np.hypot(synth.SHAPE[1] - 1, synth.SHAPE[0] - 1) / 2.0)
        self.assertAlmostEqual(worst.max_px, expected, delta=0.4)
        self.assertIn(worst.worst_wavelength_nm, (490.0, 610.0))
        self.assertLess(result.rows[1].max_px, st.STABLE_MAX_PX)  # the cube that did not change is not blamed
        # Inside the landmarks the scale difference is smaller than at the image corners, and the area is a real part of the image.
        self.assertLess(worst.inside_max_px, worst.max_px)
        self.assertGreater(worst.inside_max_px, 0.0)
        self.assertGreater(worst.area_fraction, 0.05)
        self.assertLessEqual(worst.area_fraction, 1.0)
        self.assertTrue(np.isnan(result.rows[0].inside_max_px))
        # Cube against cube: the changed cube is the odd one; the other two agree with each other within the noise.
        odd = result.odd_one_out()
        self.assertEqual(odd.cube_index, 2)
        self.assertLess(odd.rest_max_px, st.STABLE_MAX_PX)
        self.assertEqual([(a, b) for a, b, _ in result.pairs], [(0, 1), (0, 2), (1, 2)])

    def test_when_the_reference_cube_is_the_changed_one_the_others_agree_among_themselves(self) -> None:
        result = _check((1, 2), _loader({0: 2 * synth.SCALE_PER_NM}), spectral=(0, 1, 2))
        self.assertFalse(result.stable)  # every row differs from the reference ...
        odd = result.odd_one_out()
        self.assertEqual(odd.cube_index, 0)  # ... and the comparison among the cubes says why
        self.assertLess(odd.rest_max_px, st.STABLE_MAX_PX)

    def test_the_reference_cube_is_the_baseline_and_is_not_measured_again(self) -> None:
        plain = _loader()
        asked: list[int] = []

        def load(cube: int, wavelength_nm: float) -> np.ndarray:
            asked.append(cube)
            return plain(cube, wavelength_nm)

        params = _params()
        baseline = al.detect_and_track(params, lambda wavelength: plain(0, wavelength))
        result = st.run_stability_check(params, 0, baseline, (0, 1, 2), load, spectral_cubes=(0, 1, 2))
        self.assertEqual(sorted(set(asked)), [1, 2])  # cube 0 was in the list but its images were never read again
        self.assertEqual([row.cube_index for row in result.rows], [0, 1, 2])
        self.assertEqual([row.is_reference for row in result.rows], [True, False, False])

    def test_a_cube_without_features_is_reported_not_hidden(self) -> None:
        plain = _loader()

        def load(cube: int, wavelength_nm: float) -> np.ndarray:
            if cube == 1:
                return np.full(synth.SHAPE, 40000.0, dtype=np.float32)
            return plain(cube, wavelength_nm)

        result = _check((1,), load, spectral=(0, 1))
        self.assertEqual([row.cube_index for row in result.failed], [1])
        self.assertTrue(result.failed[0].error)
        self.assertFalse(result.stable)
        self.assertIsNone(result.worst)  # nothing was measured against the reference

    def test_the_place_in_the_run_comes_from_the_spectral_cubes(self) -> None:
        result = _check((3,), _loader(), spectral=(0, 1, 2, 3, 4), baseline_cube=1)
        self.assertEqual([(row.cube_index, row.run_fraction) for row in result.rows], [(1, 0.25), (3, 0.75)])

    def test_progress_runs_from_zero_to_one_over_the_checked_cubes(self) -> None:
        seen: list[tuple[float, str]] = []
        _check((1, 2), _loader(), spectral=(0, 1, 2), progress=lambda f, m: seen.append((f, m)))
        fractions = [f for f, _ in seen]
        self.assertEqual(fractions, sorted(fractions))
        self.assertGreaterEqual(min(fractions), 0.0)
        self.assertAlmostEqual(max(fractions), 1.0, places=6)
        self.assertTrue(any(m.startswith("Stability, cube 2 (2/2)") for _, m in seen))

    def test_cancel_raises(self) -> None:
        calls = {"n": 0}

        def cancelled() -> bool:
            calls["n"] += 1
            return calls["n"] > 3

        with self.assertRaises(Cancelled):
            _check((1, 2), _loader(), spectral=(0, 1, 2), cancelled=cancelled)


if __name__ == "__main__":
    unittest.main()

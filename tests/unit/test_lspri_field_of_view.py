"""The working field: what every wavelength of a cube sees (`image_tools/corrections/field_of_view.py`), and how the background estimate uses it.

Pinned: the row-by-row solution equals mapping every pixel centre through every other frame's transform (brute force); a hand-worked shift; the
margin; frames with one matrix (no correction) trim nothing; the area agrees with how an all-set mask of each other frame lands on this frame
(`warp_boolean_mask_affine`); the key identifies the result and ignores the order of the frames. `WorkingField`: None without a correction,
None-or-mask from `outside`, shared read-only arrays. Preprocessing: with "Exclude mask" on, leaving the working field out is the same as
excluding those pixels by hand (not grown by the dilatation), in all three preprocessing functions; with "Exclude mask" off nothing changes. The
recipe records the working field only with removal and "Exclude mask" both on. No Qt."""

from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.image_tools.chromatic.affine import (
        apply_affine_to_points, compose_affine_matrices, compose_similarity_matrix, identity_affine_matrix, invert_affine_matrix,
    )
    from lspr_imaging_app.image_tools.chromatic.warp import warp_boolean_mask_affine
    from lspr_imaging_app.analysis.scan_fingerprint import background_recipe
    from lspr_imaging_app.image_tools.background.estimate import flatten_background
    from lspr_imaging_app.image_tools.background.model import BackgroundSettings
    from lspr_imaging_app.image_tools.corrections.field_of_view import (
        FIELD_OF_VIEW_VERSION, WorkingField, common_view_key, data_box_of, outside_common_view,
    )
    from lspr_imaging_app.image_tools.geometry.model import GeometrySettings
    from lspr_imaging_app.image_tools.preprocess import apply_preprocessing, apply_preprocessing_at, estimate_background_image
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

H, W = 61, 83


def _shift(dx: float, dy: float = 0.0) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])


def _cube(seed: int, n: int = 6) -> list[np.ndarray]:
    """Similarity matrices like a real chromatic fit: scale within 1 %, a few pixels of shift, a small rotation; the first is the reference."""
    rng = np.random.default_rng(seed)
    out = [identity_affine_matrix()]
    for _ in range(n - 1):
        out.append(compose_similarity_matrix(1.0 + rng.uniform(-0.01, 0.01), rng.uniform(-0.003, 0.003), rng.uniform(-5, 5), rng.uniform(-5, 5)))
    return out


def _brute_force(shape, frame, cube, margin, box=None) -> np.ndarray:
    height, width = shape
    x0, y0, x1, y1 = box if box is not None else (0, 0, width - 1, height - 1)
    lows, highs = (x0, y0), (x1, y1)
    ys, xs = np.mgrid[0:height, 0:width]
    points = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    inside = np.ones(len(points), dtype=bool)
    f_inverse = invert_affine_matrix(frame)
    for g in cube:
        if np.allclose(g, frame, rtol=0.0, atol=1e-9):
            continue
        q = apply_affine_to_points(points, compose_affine_matrices(g, f_inverse))
        in_box = (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)  # f's measured pixels
        for axis in (0, 1):
            if (q[in_box, axis] < lows[axis] - 0.5).any():  # g's low edge cuts into f's data: kept away from by the margin
                inside &= q[:, axis] >= lows[axis] - 0.5 + margin
            if (q[in_box, axis] > highs[axis] + 0.5).any():
                inside &= q[:, axis] <= highs[axis] + 0.5 - margin
    return ~inside.reshape(height, width)


class OutsideCommonViewTests(unittest.TestCase):
    def test_equals_mapping_every_pixel(self) -> None:
        for seed in range(5):
            cube = _cube(seed)
            for frame in cube:
                for margin in (0.0, 2.0, 3.7):
                    got = outside_common_view((H, W), frame, cube, margin)
                    np.testing.assert_array_equal(got, _brute_force((H, W), frame, cube, margin), err_msg=f"seed {seed} margin {margin}")

    def test_a_hand_worked_shift(self) -> None:
        reference, shifted = identity_affine_matrix(), _shift(5.0)  # the second frame sees the sample 5 px further left
        at_reference = outside_common_view((H, W), reference, [reference, shifted], 0.0)
        self.assertEqual(np.flatnonzero(at_reference.any(axis=0)).tolist(), list(range(W - 5, W)))  # x + 5 > W - 0.5
        at_shifted = outside_common_view((H, W), shifted, [reference, shifted], 0.0)
        self.assertEqual(np.flatnonzero(at_shifted.any(axis=0)).tolist(), list(range(0, 5)))  # x - 5 < -0.5
        self.assertTrue(at_shifted.any(axis=1).all())  # every row loses those columns
        with_margin = outside_common_view((H, W), reference, [reference, shifted], 2.0)
        self.assertEqual(np.flatnonzero(with_margin.any(axis=0)).tolist(), list(range(W - 7, W)))
        self.assertFalse(with_margin[:, : W - 7].any())  # the shared top and bottom edges cut nothing: no margin there

    def test_a_wider_field_trims_nothing_from_the_narrower_frame(self) -> None:
        """The other frame sees more of the sample all round (its edges lie beyond this frame's): nothing is trimmed, margin or not."""
        narrow = identity_affine_matrix()
        wide = compose_similarity_matrix(0.98, 0.0, 0.5 * W * 0.02, 0.5 * H * 0.02)  # 2 % smaller image of the same scene, centred
        self.assertFalse(outside_common_view((H, W), narrow, [narrow, wide], 2.0).any())
        self.assertTrue(outside_common_view((H, W), wide, [narrow, wide], 2.0).any())  # the wide frame's border is what the narrow one never saw

    def test_frames_with_one_matrix_trim_nothing(self) -> None:
        same = [identity_affine_matrix()] * 4
        self.assertFalse(outside_common_view((H, W), same[0], same, 2.0).any())
        self.assertFalse(outside_common_view((H, W), _shift(3.0), [_shift(3.0)], 2.0).any())

    def test_agrees_with_how_a_mask_of_each_other_frame_lands_here(self) -> None:
        """An all-set mask drawn on frame g, warped onto f as the ignore mask is (no edge copy), covers what g sees of f's pixels; the intersection
        over g is the common view. Nearest-neighbour rounding may decide a pixel centre exactly on an edge the other way: at most a pixel line."""
        cube = _cube(3)
        for frame in cube:
            seen = np.ones((H, W), dtype=bool)
            for g in cube:
                seen &= warp_boolean_mask_affine(np.ones((H, W), dtype=bool), compose_affine_matrices(frame, invert_affine_matrix(g)))
            differ = int(((~seen) != outside_common_view((H, W), frame, cube, 0.0)).sum())
            self.assertLessEqual(differ, H + W)

    def test_a_negative_margin_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            outside_common_view((H, W), identity_affine_matrix(), _cube(1), -1.0)


class KeyTests(unittest.TestCase):
    def test_the_key_follows_the_inputs_not_the_order(self) -> None:
        cube = _cube(2)
        key = common_view_key((H, W), cube[1], cube, 2.0)
        self.assertEqual(key, common_view_key((H, W), cube[1], list(reversed(cube)), 2.0))
        self.assertNotEqual(key, common_view_key((H, W), cube[1], cube, 3.0))
        self.assertNotEqual(key, common_view_key((H, W + 1), cube[1], cube, 2.0))
        self.assertNotEqual(key, common_view_key((H, W), cube[2], cube, 2.0))
        self.assertNotEqual(key, common_view_key((H, W), cube[1], cube[:-1], 2.0))


class WorkingFieldTests(unittest.TestCase):
    def test_none_without_a_correction(self) -> None:
        same = [identity_affine_matrix()] * 4
        self.assertIsNone(WorkingField.of(identity_affine_matrix(), same))

    def test_outside_is_the_calculation_shared_and_read_only(self) -> None:
        cube = _cube(5)
        field = WorkingField.of(cube[2], cube)
        self.assertIsNotNone(field)
        outside = field.outside((H, W))
        np.testing.assert_array_equal(outside, outside_common_view((H, W), cube[2], cube, 2.0))
        self.assertFalse(outside.flags.writeable)
        self.assertIs(WorkingField.of(cube[2], list(reversed(cube))).outside((H, W)), outside)  # one array per field, frame order aside

    def test_outside_is_none_when_nothing_is_outside(self) -> None:
        # The narrower frame of two: the wider field trims nothing from it.
        narrow = compose_similarity_matrix(1.01, 0.0, 0.0, 0.0)
        self.assertIsNone(WorkingField.of(narrow, [narrow, identity_affine_matrix()]).outside((H, W)))


def _settings(**changes) -> BackgroundSettings:
    base = dict(
        flatten_background_enabled=True, flatten_background_sigma_px=12.0, flatten_background_binning=2,
        flatten_background_exclude_area_rois=False, flatten_background_exclude_mask=True, flatten_background_exclusion_dilation_px=3,
    )
    base.update(changes)
    return BackgroundSettings(**base)


class PreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(11)
        yy, xx = np.mgrid[0:H, 0:W]
        self.raw = (1000.0 + 3.0 * xx + 2.0 * yy + rng.normal(0, 5, (H, W))).astype(np.float32)
        self.raw[:, -4:] += 800.0  # a bright feature in the border only the wide frames see
        self.geometry = GeometrySettings()
        cube = [identity_affine_matrix(), _shift(-5.0), _shift(3.0, 2.0)]
        self.field = WorkingField.of(cube[0], cube)
        self.outside = self.field.outside((H, W))
        self.ignore = np.zeros((H, W), dtype=bool)
        self.ignore[20:25, 30:36] = True

    def test_same_as_excluding_the_border_by_hand_and_not_grown(self) -> None:
        settings = _settings()
        with_field = apply_preprocessing(self.raw, self.geometry, settings, external_mask=self.ignore, working_field=self.field)
        # By hand: the ignore mask grown by the dilatation, then the border added as it is.
        by_hand = flatten_background(
            self.raw, sigma_px=12.0, binning=2, external_mask=self.ignore, exclusion_dilation_px=3, outside_field=self.outside,
        )
        np.testing.assert_array_equal(with_field, by_hand)
        grown = flatten_background(self.raw, sigma_px=12.0, binning=2, external_mask=self.ignore | self.outside, exclusion_dilation_px=3)
        self.assertFalse(np.array_equal(with_field, grown))  # the border is not grown by the dilatation
        without = apply_preprocessing(self.raw, self.geometry, settings, external_mask=self.ignore)
        self.assertFalse(np.array_equal(with_field, without))

    def test_at_and_the_estimate_view_take_it_too(self) -> None:
        settings = _settings()
        flat = np.arange(0, H * W, 7)
        whole = apply_preprocessing(self.raw, self.geometry, settings, external_mask=self.ignore, working_field=self.field)
        at = apply_preprocessing_at(self.raw, flat, self.geometry, settings, external_mask=self.ignore, working_field=self.field)
        np.testing.assert_array_equal(at, whole.reshape(-1)[flat])
        estimate = estimate_background_image(self.raw, self.geometry, settings, external_mask=self.ignore, working_field=self.field)
        self.assertFalse(np.array_equal(estimate, estimate_background_image(self.raw, self.geometry, settings, external_mask=self.ignore)))

    def test_nothing_changes_with_exclude_mask_off(self) -> None:
        settings = _settings(flatten_background_exclude_mask=False)
        np.testing.assert_array_equal(
            apply_preprocessing(self.raw, self.geometry, settings, working_field=self.field),
            apply_preprocessing(self.raw, self.geometry, settings),
        )
        np.testing.assert_array_equal(
            estimate_background_image(self.raw, self.geometry, settings, working_field=self.field),
            estimate_background_image(self.raw, self.geometry, settings),
        )

    def test_a_border_of_another_shape_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            flatten_background(self.raw, sigma_px=12.0, outside_field=np.zeros((H, W + 1), dtype=bool))


class RecipeTests(unittest.TestCase):
    def test_recorded_only_with_removal_and_exclude_mask_on(self) -> None:
        self.assertEqual(background_recipe(_settings())["working_field_version"], FIELD_OF_VIEW_VERSION)
        self.assertNotIn("working_field_version", background_recipe(_settings(flatten_background_exclude_mask=False)))
        self.assertNotIn("working_field_version", background_recipe(_settings(flatten_background_enabled=False)))


class DataRegionTests(unittest.TestCase):
    """An export padded to the ROI grid has a no-data border: the frame's edges are those of its measured pixels."""

    BOX = (9, 6, W - 1, H - 1)  # 9 columns left and 6 rows on top without data, as a left / top padding

    def test_equals_mapping_every_pixel_with_a_data_box(self) -> None:
        for seed in range(4):
            cube = _cube(seed + 20)
            for frame in cube:
                np.testing.assert_array_equal(outside_common_view((H, W), frame, cube, 2.0, self.BOX), _brute_force((H, W), frame, cube, 2.0, self.BOX))

    def test_a_shift_trims_from_the_data_edge_not_the_array_edge(self) -> None:
        # Frame g sees f's point x at x - 5: f's leftmost 5 data columns + 2 margin are outside, counted from column 9 (not 0).
        outside = outside_common_view((H, W), _shift(0.0), [_shift(0.0), _shift(-5.0)], 2.0, self.BOX)
        data = outside[self.BOX[1]:, self.BOX[0]:]
        self.assertTrue(data[:, :7].all())
        self.assertFalse(data[:, 7:].any())

    def test_data_box_of(self) -> None:
        image = np.ones((H, W), dtype=np.float32)
        self.assertIsNone(data_box_of(image))
        image[:6, :] = np.nan
        image[:, :9] = np.nan
        self.assertEqual(data_box_of(image), self.BOX)
        self.assertIsNone(data_box_of(np.ones((H, W), dtype=np.uint16)))
        self.assertIsNone(data_box_of(np.full((H, W), np.nan, dtype=np.float32)))

    def test_preprocessing_takes_the_data_box_from_the_frame(self) -> None:
        rng = np.random.default_rng(3)
        raw = (1000.0 + rng.normal(0, 5, (H, W))).astype(np.float32)
        raw[:6, :] = np.nan
        raw[:, :9] = np.nan
        raw[:, 9:14] += 600.0  # a feature at the data's left edge
        cube = [identity_affine_matrix(), _shift(5.0)]
        field = WorkingField.of(cube[0], cube)
        settings = _settings(flatten_background_exclusion_dilation_px=0)
        got = apply_preprocessing(raw, GeometrySettings(), settings, working_field=field)
        by_hand = flatten_background(raw, sigma_px=12.0, binning=2, outside_field=field.outside((H, W), self.BOX))
        np.testing.assert_array_equal(got, by_hand, strict=False)

    def test_the_estimate_view_has_no_value_where_the_frame_has_none(self) -> None:
        raw = np.full((H, W), 1000.0, dtype=np.float32)
        raw[:6, :] = np.nan
        estimate = estimate_background_image(raw, GeometrySettings(), _settings())
        self.assertTrue(np.isnan(estimate[:6]).all())
        self.assertTrue(np.isfinite(estimate[6:]).all())

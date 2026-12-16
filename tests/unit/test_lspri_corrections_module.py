"""The applied position correction (`image_tools/corrections/`): the per-cube table made from a check, and `CorrectionsModule`, which composes it
with the chromatic correction (plan: `docs/corrections_unification_plan_2026-12-06.md` sections 11-13).

Pinned here: composition order and direction (a ROI lands on the moved feature), snapping bounds, interpolation of unmeasured cubes in time,
re-basing on the chromatic correction's cube, masks moving by whole pixels only, the switch, undo, the session round trip.
"""

from __future__ import annotations

import math
import sys
import unittest
from dataclasses import replace

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.image_tools.chromatic import ChromaticModule
    from lspr_imaging_app.image_tools.chromatic.affine import apply_affine_to_points
    from lspr_imaging_app.image_tools.chromatic.model import ChromaticSettings, ChromaticTransformModel
    from lspr_imaging_app.image_tools.chromatic.model_table import ModelTable
    from lspr_imaging_app.image_tools.corrections.module import CorrectionsModule
    from lspr_imaging_app.image_tools.corrections.position_table import PositionTable, build_table, snap
    from lspr_imaging_app.image_tools.position.rigid import rigid_matrix
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

SHAPE = (101, 201)  # (height, width): centre (100, 50)
CENTRE = (100.0, 50.0)


def _table(**kw) -> PositionTable:
    args = dict(
        measured_cubes=[0, 1, 2], shift_px=np.array([[0.0, 0.0], [0.30, -0.12], [1.04, 0.5]]), angle_rad=np.array([0.0, 0.0, 0.0]),
        dataset_cubes=[0, 1, 2, 3], shape=SHAPE, reference_cube=0, q_px=0.05,
    )
    args.update(kw)
    return build_table(**args)


def _chromatic() -> ChromaticModule:
    module = ChromaticModule()
    module._settings = replace(ChromaticSettings(), chromatic_correction_enabled=True)
    m = np.array([[1.001, 0.0, 2.5], [0.0, 0.999, -1.25]])
    module._fits = ModelTable.from_records([
        ChromaticTransformModel(spectral_cube_index=c, wavelength_nm=500.0, affine_matrix=m.tolist()) for c in range(4)
    ])
    return module


class PositionTableTests(unittest.TestCase):
    def test_snapped_to_grid_and_reference_cube_not_moved(self) -> None:
        t = _table()
        self.assertTrue(np.array_equal(t.cubes, [0, 1, 2, 3]))
        np.testing.assert_allclose(t.shift_px[1], [0.30, -0.10])
        np.testing.assert_allclose(t.shift_px[2], [1.05, 0.50])
        np.testing.assert_array_equal(t.shift_px[0], [0.0, 0.0])
        np.testing.assert_allclose(t.shift_px[3], t.shift_px[2])  # beyond the last measured cube: held

    def test_snapping_error_bounded_by_half_grid_at_the_corner(self) -> None:
        rng = np.random.default_rng(3)
        shifts, angles = rng.normal(scale=0.3, size=(40, 2)), rng.normal(scale=2e-4, size=40)
        t = build_table(range(1, 41), shifts, angles, dataset_cubes=range(41), shape=SHAPE, reference_cube=0, q_px=0.05)
        corners = np.array([[0.0, 0.0], [200.0, 0.0], [0.0, 100.0], [200.0, 100.0]])
        for i in range(40):
            exact = apply_affine_to_points(corners, rigid_matrix(tuple(shifts[i]), float(angles[i]), CENTRE))
            got = apply_affine_to_points(corners, t.matrix(i + 1))
            # x and y each within q/2, rotation within q/2 at the corner
            self.assertLessEqual(float(np.max(np.abs(exact - got))), 0.05 + 1e-9)

    def test_negative_zero_snaps_to_zero(self) -> None:
        self.assertEqual(snap(np.array([-0.001]), 0.05).tobytes(), np.array([0.0]).tobytes())

    def test_unmeasured_cubes_interpolated_in_time_not_in_cube_order(self) -> None:
        # cube 2 sits at 90 % of the time between cubes 1 and 3 (a pause before it): its value is 90 % of the way
        t = build_table([0, 1, 3], np.array([[0, 0], [0.0, 0.0], [1.0, 0.0]]), np.zeros(3), dataset_cubes=[0, 1, 2, 3], shape=SHAPE,
                        reference_cube=0, q_px=0.0, cube_times_s={0: 0.0, 1: 10.0, 2: 19.0, 3: 20.0})
        self.assertAlmostEqual(float(t.shift_px[2, 0]), 0.9)
        u = build_table([0, 1, 3], np.array([[0, 0], [0.0, 0.0], [1.0, 0.0]]), np.zeros(3), dataset_cubes=[0, 1, 2, 3], shape=SHAPE,
                        reference_cube=0, q_px=0.0)
        self.assertAlmostEqual(float(u.shift_px[2, 0]), 0.5)  # no times: cube order

    def test_not_measured_rows_are_ignored_and_no_measurement_raises(self) -> None:
        t = _table(shift_px=np.array([[0.0, 0.0], [np.nan, np.nan], [1.0, 0.0]]))
        self.assertAlmostEqual(float(t.shift_px[1, 0]), 0.5)
        with self.assertRaises(ValueError):
            build_table([1], np.array([[np.nan, np.nan]]), np.array([np.nan]), dataset_cubes=[0, 1], shape=SHAPE, reference_cube=0)

    def test_rebased_on_the_chromatic_cube(self) -> None:
        shifts, angles = np.array([[0.0, 0.0], [0.4, -0.2], [0.7, 0.1]]), np.array([0.0, 1e-3, -5e-4])
        t = build_table([0, 1, 2], shifts, angles, dataset_cubes=[0, 1, 2], shape=SHAPE, reference_cube=0, base_cube=1, q_px=0.0)
        np.testing.assert_allclose(t.matrix(1), np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), atol=1e-12)
        # P'(2) = P(2) o P(1)^-1 exactly
        from lspr_imaging_app.image_tools.chromatic.affine import compose_affine_matrices, invert_affine_matrix
        expected = compose_affine_matrices(rigid_matrix(tuple(shifts[2]), float(angles[2]), CENTRE),
                                           invert_affine_matrix(rigid_matrix(tuple(shifts[1]), float(angles[1]), CENTRE)))
        np.testing.assert_allclose(t.matrix(2), expected, atol=1e-12)

    def test_mask_offset_is_whole_pixels(self) -> None:
        t = _table()
        self.assertEqual(t.mask_offset(1), (0, 0))
        self.assertEqual(t.mask_offset(2), (1, 0))
        self.assertEqual(t.mask_offset(99), (0, 0))
        self.assertIsNone(t.matrix(99))

    def test_session_round_trip_and_bad_block(self) -> None:
        t = _table(engine_version=1, measured_at_utc="2026-12-06T12:00:00Z")
        back = PositionTable.from_json(t.to_json())
        self.assertEqual(back, t)
        self.assertEqual(back.matrix(2).tobytes(), t.matrix(2).tobytes())
        bad = t.to_json()
        bad["angle_rad"] = bad["angle_rad"][:-1]
        with self.assertRaises(ValueError):
            PositionTable.from_json(bad)


class CorrectionsModuleTests(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.chromatic = _chromatic()
        self.module = CorrectionsModule(self.chromatic)
        self.reasons: list[str] = []
        self.module.transform_changed.connect(self.reasons.append)

    def test_off_by_default_equals_chromatic(self) -> None:
        self.module.restore_state(_table(), enabled=False)
        for frame in ((0, 500.0), (2, 500.0)):
            self.assertEqual(self.module.affine_for(frame).tobytes(), self.chromatic.affine_for(frame).tobytes())
            self.assertEqual(self.module.affine_between((0, 500.0), frame).tobytes(), self.chromatic.affine_between((0, 500.0), frame).tobytes())

    def test_roi_lands_on_the_moved_feature(self) -> None:
        # a feature at p in the reference (cube 0, reference wavelength) is at C(p) at 500 nm in cube 0, and P(2)(C(p)) in cube 2
        self.module.restore_state(_table(), enabled=True)
        p = np.array([[30.0, 70.0]])
        in_cube0 = apply_affine_to_points(p, self.chromatic.affine_for((0, 500.0)))
        moved = in_cube0 + np.array([1.05, 0.50])  # cube 2's snapped shift, no rotation
        np.testing.assert_allclose(apply_affine_to_points(p, self.module.affine_for((2, 500.0))), moved, atol=1e-9)

    def test_masks_follow_whole_pixels_only(self) -> None:
        self.module.restore_state(_table(), enabled=True)
        p = np.array([[30.0, 70.0]])
        in_cube0 = apply_affine_to_points(p, self.chromatic.affine_for((0, 500.0)))
        np.testing.assert_allclose(apply_affine_to_points(p, self.module.mask_affine_for((2, 500.0))), in_cube0 + [1.0, 0.0], atol=1e-9)
        self.assertEqual(self.module.mask_affine_for((1, 500.0)).tobytes(), self.chromatic.affine_for((1, 500.0)).tobytes())  # rounds to 0

    def test_memo_bit_identical_to_affine_between(self) -> None:
        self.module.restore_state(_table(), enabled=True)
        between = self.module.affine_between_memo()
        frames = [(c, w) for c in range(4) for w in (500.0, 600.0)]
        for a in frames:
            for b in frames + frames:
                self.assertEqual(between(a, b).tobytes(), self.module.affine_between(a, b).tobytes())

    def test_switch_and_table_are_undoable_and_signal(self) -> None:
        self.module.restore_state(_table(), enabled=False)
        before = self.module.affine_for((2, 500.0)).tobytes()
        self.module.set_position_enabled(True)
        self.assertNotEqual(self.module.affine_for((2, 500.0)).tobytes(), before)
        undo_manager.undo()
        self.assertFalse(self.module.position_enabled())
        self.assertEqual(self.module.affine_for((2, 500.0)).tobytes(), before)
        undo_manager.redo()
        self.assertTrue(self.module.position_active())
        self.module.set_position_table(_table(q_px=0.1))
        self.assertAlmostEqual(float(self.module.position_table().q_px), 0.1)
        undo_manager.undo()
        self.assertAlmostEqual(float(self.module.position_table().q_px), 0.05)
        self.assertIn("position_toggled", self.reasons)
        self.assertIn("position", self.reasons)

    def test_chromatic_change_is_re_emitted(self) -> None:
        self.chromatic.set_correction_enabled(False)
        self.assertEqual(self.reasons[-1], "chromatic")
        undo_manager.undo()

    def test_largest_shift_and_distinct_matrices(self) -> None:
        t = _table()
        self.assertAlmostEqual(t.largest_shift_px(), math.hypot(1.05, 0.5))
        self.assertEqual(t.distinct_matrices(), 3)  # cubes 2 and 3 share one



class RebaseOnChromaticRunTests(unittest.TestCase):
    """D1(a) of `docs/corrections_tab_audit_2026-12-16.md`: a chromatic Run on another cube re-bases the applied position table on it."""

    def setUp(self) -> None:
        undo_manager.clear()

    def test_rebased_table_holds_the_new_cube_still_and_equals_the_exact_composition(self) -> None:
        from lspr_imaging_app.image_tools.chromatic.affine import compose_affine_matrices, invert_affine_matrix

        t = build_table([0, 1, 2, 3], np.array([[0.0, 0.0], [0.4, -0.2], [0.7, 0.1], [1.1, 0.3]]), np.array([0.0, 1e-3, -5e-4, 2e-4]),
                        dataset_cubes=[0, 1, 2, 3], shape=SHAPE, reference_cube=0, q_px=0.05)
        r = t.rebased(2)
        self.assertEqual((r.base_cube, r.reference_cube), (2, 0))
        np.testing.assert_array_equal(r.matrix(2), np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        for cube in (0, 1, 3):
            expected = compose_affine_matrices(t.matrix(cube), invert_affine_matrix(t.matrix(2)))
            np.testing.assert_allclose(r.matrix(cube), expected, atol=1e-12)
        self.assertIs(t.rebased(0), t)  # already the base
        self.assertIs(t.rebased(9), t)  # not a cube of the table: nothing can be held still

    def _fit_on(self, chromatic: ChromaticModule, cube: int) -> None:
        from lspr_imaging_app.image_tools.chromatic.model import ChromaticLandmarkObservation

        points = ((20.0, 15.0), (180.0, 20.0), (100.0, 90.0))
        marks = [ChromaticLandmarkObservation(i, cube, w, x + 0.01 * (w - 500.0), y) for w in (500.0, 550.0, 600.0)
                 for i, (x, y) in enumerate(points, 1)]
        keys = [(c, w) for c in range(4) for w in (500.0, 550.0, 600.0)]
        chromatic.apply_automatic_result(sample_image_count=3, reference_key=(cube, 550.0), observations=marks, image_keys=keys)

    def test_a_run_on_another_cube_rebases_in_the_same_undo_step(self) -> None:
        chromatic = ChromaticModule()
        module = CorrectionsModule(chromatic)
        self._fit_on(chromatic, 0)
        module.restore_state(_table(), enabled=True)
        undo_manager.clear()
        self._fit_on(chromatic, 2)
        self.assertEqual(module.position_table().base_cube, 2)
        np.testing.assert_array_equal(module.position_table().matrix(2), np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        self.assertEqual(undo_manager.undo_label, "Automatic chromatic correction")
        undo_manager.undo()  # the Run and the re-base go back together
        self.assertEqual(module.position_table().base_cube, 0)
        self.assertEqual(chromatic.settings().reference_spectral_cube_index, 0)
        self.assertFalse(undo_manager.can_undo)
        undo_manager.redo()
        self.assertEqual(module.position_table().base_cube, 2)

    def test_a_run_on_the_same_cube_or_a_session_load_leaves_the_table(self) -> None:
        chromatic = ChromaticModule()
        module = CorrectionsModule(chromatic)
        module.restore_state(_table(), enabled=True)
        table = module.position_table()
        self._fit_on(chromatic, 0)
        self.assertIs(module.position_table(), table)
        chromatic.restore_state(replace(chromatic.settings(), reference_spectral_cube_index=2), chromatic.model_table(), ())
        self.assertIs(module.position_table(), table)  # a session's own table is restored with it, not re-based

if __name__ == "__main__":
    unittest.main()

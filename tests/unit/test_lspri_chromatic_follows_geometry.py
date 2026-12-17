"""The chromatic correction follows a rotation, flip or crop (`ChromaticModule.follow_geometry`, called by `RoiGeometrySync`; 2026-12-16,
`apps/LSPRi/eva/docs/image_tools_tab_audit_2026-12-16.md`, "Chromatic fit after a geometry edit").

What matters: after the edit a ROI is drawn and read at the **same physical spot** at every wavelength as before it (the fit kept as it was
put the ROIs up to 1.9 px off after a flip); the fits are not refitted (only re-expressed: ``G A G^-1``); landmarks and the search area move
with the image; everything is one undo step with the geometry edit and the ROI move, and undo / redo do not apply it twice."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.image_tools.chromatic.model import ChromaticLandmarkObservation, ChromaticTransformModel, GridBoundsDefinition
    from lspr_imaging_app.image_tools.chromatic.module import ChromaticModule
    from lspr_imaging_app.image_tools.corrections.module import CorrectionsModule
    from lspr_imaging_app.image_tools.corrections.position_table import PositionTable
    from lspr_imaging_app.image_tools.geometry.module import GeometryModule
    from lspr_imaging_app.image_tools.geometry.transform import combined_geometry_affine_xy
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.roi_geometry_sync import RoiGeometrySync
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

RAW = (879, 1279)  # the LbL recording's plane
# The LbL session's 470 nm fit (scale 1.0081): the one that moved most after a flip.
FIT_470 = [[1.00809, 1.1e-4, -5.37], [-1.1e-4, 1.00809, -3.61]]
FIT_720 = [[0.99511, -4.0e-5, 3.12], [4.0e-5, 0.99511, 2.20]]


class _Dataset(QObject):
    dataset_loaded = pyqtSignal(object)
    metadata_changed = pyqtSignal(object)
    dataset_cleared = pyqtSignal()

    def raw_plane_shape(self) -> tuple[int, int]:
        return RAW


def _fitted_chromatic() -> ChromaticModule:
    chromatic = ChromaticModule()
    models = tuple(
        ChromaticTransformModel(spectral_cube_index=cube, wavelength_nm=wavelength, affine_matrix=[list(row) for row in fit],
                                global_shift_x_px=fit[0][2], global_shift_y_px=fit[1][2], rmse_px=0.1)
        for cube in range(3) for wavelength, fit in ((470.0, FIT_470), (720.0, FIT_720))
    )
    landmarks = (ChromaticLandmarkObservation(1, 0, 470.0, 100.0, 200.0), ChromaticLandmarkObservation(2, 0, 720.0, 900.0, 700.0))
    settings = replace(chromatic.settings(), chromatic_correction_enabled=True)
    chromatic.restore_state(settings, models, landmarks)
    return chromatic


def _apply(matrix: np.ndarray, x: float, y: float) -> np.ndarray:
    return np.asarray(matrix)[:2, :2] @ (x, y) + np.asarray(matrix)[:2, 2]


class ChromaticFollowsGeometryTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.geometry = GeometryModule()
        self.geometry.set_raw_shape_source(lambda: RAW)
        self.chromatic = _fitted_chromatic()
        self.toolbox = RoiToolbox()
        self.sync = RoiGeometrySync(self.geometry, self.toolbox, _Dataset(), chromatic=self.chromatic)
        self.roi = self.toolbox.add_roi(300.0, 250.0, sample_diameter_px=36.0)
        undo_manager.clear()

    def tearDown(self) -> None:
        undo_manager.clear()

    def _physical_spots(self) -> dict[float, np.ndarray]:
        """Where the ROI is read at each wavelength, carried back to the raw frame (so spots from different geometries compare)."""
        settings = self.geometry.settings()
        raw = replace(settings, rotation_angle_deg=0.0, flip_horizontal=False, flip_vertical=False, crop=replace(settings.crop, enabled=False))
        to_raw = combined_geometry_affine_xy(RAW, settings, raw)
        roi = self.toolbox.roi_by_id(self.roi)
        return {
            wavelength: _apply(to_raw, *_apply(self.chromatic.affine_for((1, wavelength)), roi.center_x, roi.center_y))
            for wavelength in (470.0, 720.0)
        }

    def test_the_roi_is_read_at_the_same_physical_spot_after_each_edit(self) -> None:
        before = self._physical_spots()
        for name, edit in (
            ("flip V", lambda: self.geometry.set_flip(False, True)),
            ("flip H", lambda: self.geometry.set_flip(True, True)),
            ("rotate", lambda: self.geometry.set_rotation(1.7)),
            ("crop", lambda: self.geometry.set_crop(150, 120, 700, 500)),
            ("rotate cropped", lambda: self.geometry.set_rotation(-0.6)),
        ):
            with self.subTest(name):
                edit()
                after = self._physical_spots()
                for wavelength in before:
                    self.assertLess(np.abs(after[wavelength] - before[wavelength]).max(), 1e-9, wavelength)

    def test_the_fit_is_re_expressed_not_refitted(self) -> None:
        self.geometry.set_flip(True, False)
        settings = self.chromatic.settings()
        self.assertTrue(settings.chromatic_correction_enabled)
        model = self.chromatic.model_table().model_at(2, 470.0)
        matrix = np.asarray(model.affine_matrix)
        self.assertAlmostEqual(abs(np.linalg.det(matrix[:2, :2])), abs(np.linalg.det(np.asarray(FIT_470)[:2, :2])), places=12)  # same scale
        self.assertAlmostEqual(matrix[0, 1], -FIT_470[0][1], places=12)  # a flip turns the tiny rotation the other way
        self.assertEqual((model.global_shift_x_px, model.global_shift_y_px), (matrix[0, 2], matrix[1, 2]))
        self.assertEqual(model.rmse_px, 0.1)
        self.assertEqual(len(self.chromatic.model_table().runs), 2)  # still one run per wavelength

    def test_landmarks_move_with_the_image(self) -> None:
        self.geometry.set_flip(True, False)
        moved = {mark.landmark_id: (mark.x_px, mark.y_px) for mark in self.chromatic.landmarks()}
        self.assertEqual(moved[1], (RAW[1] - 1 - 100.0, 200.0))
        self.assertEqual(moved[2], (RAW[1] - 1 - 900.0, 700.0))

    def test_the_search_area_follows_a_flip(self) -> None:
        # a session's stored search area (the command that set it was removed 2026-12-16; the field is still in session files)
        settings = self.chromatic.settings()
        settings = replace(settings, chromatic_grid_bounds=GridBoundsDefinition(x=10, y=20, width=300, height=200, enabled=True))
        self.chromatic.restore_state(settings, self.chromatic.model_table(), self.chromatic.landmarks())
        self.geometry.set_flip(True, False)
        grid = self.chromatic.settings().chromatic_grid_bounds
        self.assertEqual((grid.x, grid.y, grid.width, grid.height), (RAW[1] - 10 - 300, 20, 300, 200))

    def test_one_undo_step_restores_everything_exactly_once(self) -> None:
        roi = self.toolbox.roi_by_id(self.roi)
        start_roi = (roi.center_x, roi.center_y)
        start_fits = self.chromatic.model_table()
        start_marks = self.chromatic.landmarks()
        self.geometry.set_flip(False, True)
        flipped_fits = self.chromatic.model_table()
        self.assertEqual(len(undo_manager._undo_stack), 1)
        undo_manager.undo()
        self.assertEqual(self.chromatic.model_table(), start_fits)
        self.assertEqual(self.chromatic.landmarks(), start_marks)
        roi = self.toolbox.roi_by_id(self.roi)
        self.assertEqual((roi.center_x, roi.center_y), start_roi)
        self.assertEqual(undo_manager._undo_stack, [])
        undo_manager.redo()
        self.assertEqual(self.chromatic.model_table(), flipped_fits)  # applied once, not twice

    def test_nothing_fitted_is_no_undo_entry_of_its_own(self) -> None:
        empty = ChromaticModule()
        self.assertFalse(empty.follow_geometry(np.array([[1.0, 0.0, -5.0], [0.0, 1.0, 0.0]]), RAW))
        self.assertEqual(undo_manager._undo_stack, [])


def _table() -> PositionTable:
    """Three cubes of drift on the LbL plane: whole and part pixels, and the small turns a position check measures."""
    return PositionTable(
        cubes=np.array([0, 5, 9]), shift_px=np.array([[0.0, 0.0], [0.35, -1.20], [2.40, 0.85]]), angle_rad=np.array([0.0, 1.5e-4, -2.5e-4]),
        shape=RAW, reference_cube=0, base_cube=0, q_px=0.05, engine_version=1, measured_at_utc="2026-12-16T00:00:00Z",
    )


class PositionCorrectionFollowsGeometryTest(unittest.TestCase):
    """The position table the same way (`PositionTable.following_geometry`, `CorrectionsModule.follow_geometry`)."""

    def setUp(self) -> None:
        undo_manager.clear()
        self.geometry = GeometryModule()
        self.geometry.set_raw_shape_source(lambda: RAW)
        self.chromatic = _fitted_chromatic()
        self.corrections = CorrectionsModule(self.chromatic)
        self.corrections.restore_state(_table(), True)
        self.toolbox = RoiToolbox()
        self.sync = RoiGeometrySync(self.geometry, self.toolbox, _Dataset(), chromatic=self.chromatic, corrections=self.corrections)
        self.roi = self.toolbox.add_roi(300.0, 250.0, sample_diameter_px=36.0)
        undo_manager.clear()

    def tearDown(self) -> None:
        undo_manager.clear()

    def _physical_spots(self) -> dict[tuple[int, float], np.ndarray]:
        """Where the ROI is read in each frame through the full transform (chromatic, then position), carried back to the raw frame."""
        settings = self.geometry.settings()
        raw = replace(settings, rotation_angle_deg=0.0, flip_horizontal=False, flip_vertical=False, crop=replace(settings.crop, enabled=False))
        to_raw = combined_geometry_affine_xy(RAW, settings, raw)
        roi = self.toolbox.roi_by_id(self.roi)
        return {
            frame: _apply(to_raw, *_apply(self.corrections.affine_for(frame), roi.center_x, roi.center_y))
            for frame in ((5, 470.0), (9, 720.0), (9, 470.0), (0, 720.0))
        }

    def test_each_frame_is_read_at_the_same_physical_spot_after_each_edit(self) -> None:
        before = self._physical_spots()
        for name, edit in (
            ("flip H", lambda: self.geometry.set_flip(True, False)),
            ("rotate", lambda: self.geometry.set_rotation(2.3)),
            ("crop", lambda: self.geometry.set_crop(100, 80, 800, 600)),
            ("flip V cropped", lambda: self.geometry.set_flip(True, True)),
            ("rotate cropped", lambda: self.geometry.set_rotation(-1.1)),
        ):
            with self.subTest(name):
                edit()
                after = self._physical_spots()
                for frame in before:
                    self.assertLess(np.abs(after[frame] - before[frame]).max(), 1e-9, frame)

    def test_matches_g_p_g_inverse(self) -> None:
        table = _table()
        for settings in (_rotated(1.7), _flipped()):
            g = combined_geometry_affine_xy(RAW, _plain(), settings)
            new_shape = (RAW[0] + 40, RAW[1] + 30)
            moved = table.following_geometry(g, new_shape)
            g3 = np.vstack([g, [0.0, 0.0, 1.0]])
            for cube in table.cubes:
                expected = (g3 @ np.vstack([table.matrix(int(cube)), [0.0, 0.0, 1.0]]) @ np.linalg.inv(g3))[:2]
                np.testing.assert_allclose(moved.matrix(int(cube)), expected, atol=1e-12)
            self.assertEqual(moved.shape, new_shape)
            self.assertEqual(moved.distinct_matrices(), table.distinct_matrices())

    def test_a_flip_turns_the_shift_and_the_angle(self) -> None:
        self.geometry.set_flip(True, False)
        table = self.corrections.position_table()
        np.testing.assert_allclose(table.shift_px[2], [-2.40, 0.85], atol=1e-9)
        np.testing.assert_allclose(table.angle_rad, [0.0, -1.5e-4, 2.5e-4])
        self.assertEqual(table.mask_offset(9), (-2, 1))
        self.assertTrue(self.corrections.position_enabled())

    def test_one_undo_step_with_everything_else(self) -> None:
        start = self.corrections.position_table()
        self.geometry.set_rotation(1.0)
        self.assertEqual(len(undo_manager._undo_stack), 1)
        undo_manager.undo()
        self.assertEqual(self.corrections.position_table(), start)
        self.assertEqual(undo_manager._undo_stack, [])
        undo_manager.redo()
        self.assertNotEqual(self.corrections.position_table(), start)

    def test_no_table_is_no_undo_entry(self) -> None:
        corrections = CorrectionsModule(ChromaticModule())
        self.assertFalse(corrections.follow_geometry(np.array([[1.0, 0.0, -5.0], [0.0, 1.0, 0.0]]), RAW))
        self.assertEqual(undo_manager._undo_stack, [])


def _plain():
    return GeometryModule().settings()


def _rotated(degrees: float):
    return replace(_plain(), rotation_angle_deg=degrees)


def _flipped():
    return replace(_plain(), flip_vertical=True)


if __name__ == "__main__":
    unittest.main()

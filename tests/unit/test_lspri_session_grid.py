"""`storage/session_grid.move_session`: a session moved to another window of the dataset's stored planes keeps every position on the same
sample pixels (`apps/LSPRi/eva/docs/measured_area_reader_crop_2026-12-25.md`). Pure, no Qt.

What is pinned: with the image tools off everything moves by the whole-pixel shift exactly; with a rotation and a crop a ROI placed on a
feature is still on it (checked against the image path, not only the algebra); masks and mask pointers are cut exactly; a session of
another plane size is refused; the session file keeps the grid (schema 1.26) and refuses a damaged one; and every `SessionState` field is
declared as moved or as holding no position."""

from __future__ import annotations

import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.domain.roi_model import AreaRoi, RoiArrayGroup, RoiMask
    from lspr_imaging_app.domain.roi_shapes import Circle, MaskShape
    from lspr_imaging_app.frame_naming import FrameNamingScheme
    from lspr_imaging_app.image_tools.chromatic.model import (
        ChromaticLandmarkObservation, ChromaticSettings, ChromaticTransformModel, GridBoundsDefinition,
    )
    from lspr_imaging_app.image_tools.geometry.model import CropDefinition, GeometrySettings
    from lspr_imaging_app.image_tools.geometry.transform import apply_spatial_preprocessing, raw_to_processed_affine_xy
    from lspr_imaging_app.image_tools.mask.mask_pointers_state import MaskPointer, MaskPointersState
    from lspr_imaging_app.image_tools.mask.model import MaskChange
    from lspr_imaging_app.image_tools.mask.transient_detection import KIND_GLOBAL, KIND_PARTICLE, ContourMask, TransientEvent
    from lspr_imaging_app.pixel_grid import PixelGrid
    from lspr_imaging_app.storage import session_grid
    from lspr_imaging_app.storage.session import SESSION_SCHEMA_VERSION, SessionState, load_session, save_session, session_path
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

PLANE = (220, 300)  # (height, width) of the stored planes
WINDOW = PixelGrid(12, 9, 270, 200, 300, 220)  # padding of 12 / 9 px before the image, 18 / 11 px after it
NAMING = FrameNamingScheme(cube_digits=3, wavelength_decimals=0)


def _spot(shape, x, y) -> np.ndarray:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.0**2)).astype(np.float32)


def _peak(image: np.ndarray) -> tuple[float, float]:
    y, x = np.unravel_index(np.argmax(np.nan_to_num(image, nan=-1.0)), image.shape)
    return float(x), float(y)


class ShiftTests(unittest.TestCase):
    """Image tools off: processed = raw, so every processed position moves by exactly the whole-pixel shift."""

    def test_rois_arrays_landmarks_fits_and_anchors_move_by_the_shift(self) -> None:
        model = ChromaticTransformModel(spectral_cube_index=2, wavelength_nm=620.0, affine_matrix=[[1.0, 0.0, 0.5], [0.0, 1.0, -0.25]],
                                        global_shift_x_px=0.5, global_shift_y_px=-0.25, rmse_px=0.04)
        state = SessionState(
            geometry=GeometrySettings(image_tools_enabled=False, measurement_anchor1_x_px=50.0, measurement_anchor1_y_px=40.0),
            rois=(AreaRoi(1, 100.0, 70.0, MaskShape(RoiMask(x0=90, y0=60, mask=np.ones((4, 4), dtype=bool))),
                          per_wavelength={(0, 620.0): (101.0, 71.5)}),),
            arrays=(RoiArrayGroup("a", "grid", 2, 2, 40.0, 40.0, 100.0, 70.0, member_area_roi_ids=[1]),),
            chromatic_settings=ChromaticSettings(chromatic_grid_bounds=GridBoundsDefinition(x=20, y=30, width=100, height=80, enabled=True)),
            chromatic_models=(model,),
            chromatic_landmarks=(ChromaticLandmarkObservation(1, 2, 620.0, 40.0, 50.0),),
        )
        move = session_grid.move_session(state, WINDOW)
        moved = move.state
        self.assertTrue(move.moved)
        self.assertEqual(move.shift, (-12, -9))
        self.assertEqual(moved.pixel_grid, WINDOW)
        roi = moved.rois[0]
        self.assertEqual((roi.center_x, roi.center_y), (88.0, 61.0))
        self.assertEqual(roi.per_wavelength, {(0, 620.0): (89.0, 62.5)})
        self.assertEqual((roi.shape.mask.x0, roi.shape.mask.y0), (78, 51))
        self.assertEqual((moved.arrays[0].anchor_x_px, moved.arrays[0].anchor_y_px), (88.0, 61.0))
        self.assertEqual((moved.geometry.measurement_anchor1_x_px, moved.geometry.measurement_anchor1_y_px), (38.0, 31.0))
        self.assertEqual((moved.chromatic_landmarks[0].x_px, moved.chromatic_landmarks[0].y_px), (28.0, 41.0))
        self.assertEqual(moved.chromatic_models[0].affine_matrix, [[1.0, 0.0, 0.5], [0.0, 1.0, -0.25]])  # a translation: unchanged
        bounds = moved.chromatic_settings.chromatic_grid_bounds
        self.assertEqual((bounds.x, bounds.y, bounds.width, bounds.height), (8, 21, 100, 80))
        self.assertEqual((state.rois[0].center_x, state.rois[0].center_y), (100.0, 70.0))  # the input is not changed

    def test_masks_are_cut_to_the_window_exactly(self) -> None:
        rng = np.random.default_rng(3)
        plane = rng.random(PLANE) > 0.8
        changes = (MaskChange((1, 600.0), "individual", plane), MaskChange((0, 500.0), "persistent", plane, whole_cube=True))
        moved = session_grid.move_session(SessionState(mask_changes=changes, mask_versions={changes[0]: 3}), WINDOW).state
        self.assertEqual([(c.frame, c.scope, c.whole_cube) for c in moved.mask_changes],
                         [((1, 600.0), "individual", False), ((0, 500.0), "persistent", True)])
        for change in moved.mask_changes:
            np.testing.assert_array_equal(change.mask, plane[9:209, 12:282])
        self.assertEqual(moved.mask_versions, {})  # every moved mask is a new file version: the old PNGs are never written over

    def test_a_mask_of_another_size_is_left_out_and_said(self) -> None:
        move = session_grid.move_session(SessionState(mask_changes=(MaskChange((0, 500.0), "persistent", np.ones((5, 5), dtype=bool)),)), WINDOW)
        self.assertEqual(move.state.mask_changes, ())
        self.assertEqual(len(move.notes), 1)

    def test_pointers_move_and_one_in_the_padding_is_dropped(self) -> None:
        contour_mask = np.zeros((6, 8), dtype=bool)
        contour_mask[1:5, 2:7] = True

        def pointer(ident, x, y, kind=KIND_PARTICLE, contour=True):
            event = TransientEvent(frame=(ident, 620.0), kind=kind, area_px=int(contour_mask.sum()), centroid_xy=(x, y),
                                   bbox_xyxy=(int(x) - 4, int(y) - 3, int(x) + 4, int(y) + 3), depth=0.5, z=10.0,
                                   contour=ContourMask(int(x) - 4, int(y) - 3, contour_mask) if contour else None)
            return MaskPointer(ident, event)

        records = (pointer(1, 100.0, 80.0), pointer(2, 4.0, 4.0), pointer(3, 60.0, 50.0, KIND_GLOBAL, contour=False))
        moved = session_grid.move_session(SessionState(mask_pointers=MaskPointersState(records=records)), WINDOW)
        kept = {p.id: p.event for p in moved.state.mask_pointers.records}
        self.assertEqual(sorted(kept), [1, 3])
        self.assertEqual(kept[1].centroid_xy, (88.0, 71.0))

        def absolute(contour):
            ys, xs = np.nonzero(contour.mask)
            return {(int(x) + contour.x0, int(y) + contour.y0) for x, y in zip(xs, ys)}

        self.assertEqual(absolute(kept[1].contour), {(x - 12, y - 9) for x, y in absolute(records[0].event.contour)})
        self.assertEqual(kept[3].bbox_xyxy, (56 - 12, 47 - 9, 64 - 12, 53 - 9))
        self.assertTrue(any("mask pointer" in note for note in moved.notes))

    def test_a_session_already_on_the_grid_is_only_stamped(self) -> None:
        roi = AreaRoi(1, 10.0, 20.0, Circle(5.0))
        move = session_grid.move_session(SessionState(rois=(roi,), pixel_grid=WINDOW), WINDOW)
        self.assertFalse(move.moved)
        self.assertEqual(move.state.rois[0].center_x, 10.0)
        whole = PixelGrid.whole(PLANE)
        stamped = session_grid.move_session(SessionState(rois=(roi,)), whole)  # a file without a grid on a TIFF stack: nothing moves
        self.assertFalse(stamped.moved)
        self.assertEqual(stamped.state.pixel_grid, whole)

    def test_a_session_of_another_plane_size_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            session_grid.move_session(SessionState(pixel_grid=PixelGrid.whole((100, 100))), WINDOW)

    def test_moving_back_returns_every_position(self) -> None:
        state = SessionState(rois=(AreaRoi(1, 100.25, 70.5, Circle(9.0)),), geometry=GeometrySettings(image_tools_enabled=False))
        there = session_grid.move_session(state, WINDOW).state
        back = session_grid.move_session(there, PixelGrid.whole(PLANE)).state
        self.assertEqual((back.rois[0].center_x, back.rois[0].center_y), (100.25, 70.5))


class RotationTests(unittest.TestCase):
    """With a rotation the rotated canvas changes size with the raw image, so the processed positions move by a fraction of a pixel too.
    A ROI on a feature must still be on it: checked against the image path itself."""

    def _geometry(self, crop: bool) -> GeometrySettings:
        return GeometrySettings(rotation_angle_deg=1.4, flip_horizontal=True,
                                crop=CropDefinition(x=25, y=15, width=230, height=170, enabled=crop))

    def _check(self, crop: bool) -> None:
        geometry = self._geometry(crop)
        raw_spots = ((120.0, 90.0), (200.0, 140.0), (60.0, 160.0))
        old_rois = []
        for index, (x, y) in enumerate(raw_spots):
            px, py = raw_to_processed_affine_xy(PLANE, geometry) @ np.array([x, y, 1.0])
            old_rois.append(AreaRoi(index + 1, float(px), float(py), Circle(9.0)))
        moved = session_grid.move_session(SessionState(geometry=geometry, rois=tuple(old_rois)), WINDOW).state
        self.assertEqual(moved.geometry.rotation_angle_deg, 1.4)
        for roi, (x, y) in zip(moved.rois, raw_spots):
            window_x, window_y = x - WINDOW.x, y - WINDOW.y
            exact = raw_to_processed_affine_xy(WINDOW.shape, moved.geometry) @ np.array([window_x, window_y, 1.0])
            self.assertAlmostEqual(roi.center_x, float(exact[0]), places=9)
            self.assertAlmostEqual(roi.center_y, float(exact[1]), places=9)
            image = apply_spatial_preprocessing(_spot(WINDOW.shape, window_x, window_y), moved.geometry)
            peak = _peak(image)
            self.assertAlmostEqual(roi.center_x, peak[0], delta=1.0)
            self.assertAlmostEqual(roi.center_y, peak[1], delta=1.0)

    def test_a_rotated_flipped_session_stays_on_its_features(self) -> None:
        self._check(crop=False)

    def test_the_crop_keeps_framing_the_same_sample(self) -> None:
        self._check(crop=True)
        moved = session_grid.move_session(SessionState(geometry=self._geometry(True)), WINDOW).state
        crop = moved.geometry.crop
        self.assertEqual((crop.width, crop.height, crop.enabled), (230, 170, True))
        self.assertNotEqual((crop.x, crop.y), (25, 15))  # the canvas got smaller around the same sample
        self.assertEqual(session_grid.move_session(SessionState(geometry=self._geometry(True)), WINDOW).notes, ())

    def test_a_crop_reaching_into_the_padding_is_cut_and_said(self) -> None:
        # flipped, the 18 px of padding after the image come first on the canvas: a crop starting 3 px from the edge reached into them
        geometry = GeometrySettings(rotation_angle_deg=1.4, flip_horizontal=True, crop=CropDefinition(x=3, y=15, width=230, height=170, enabled=True))
        move = session_grid.move_session(SessionState(geometry=geometry), WINDOW)
        crop = move.state.geometry.crop
        self.assertEqual(crop.x, 0)
        self.assertLess(crop.width, 230)
        self.assertTrue(any("crop" in note for note in move.notes))


class SessionFileTests(unittest.TestCase):
    def test_the_grid_round_trips_through_the_session_file(self) -> None:
        self.assertEqual(SESSION_SCHEMA_VERSION, "1.26")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_session(root, SessionState(pixel_grid=WINDOW), NAMING)
            self.assertEqual(load_session(root).pixel_grid, WINDOW)
            save_session(root, SessionState(), NAMING)
            self.assertIsNone(load_session(root).pixel_grid)
            self.assertNotIn("pixel_grid", session_path(root).read_text(encoding="utf-8"))

    def test_a_damaged_grid_fails_the_load(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_session(root, SessionState(pixel_grid=WINDOW), NAMING)
            path = session_path(root)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["pixel_grid"]["width"] = 9999  # outside its plane
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_session(root)


class FieldGuardTests(unittest.TestCase):
    def test_every_session_field_is_declared_moved_or_without_position(self) -> None:
        # A new SessionState field that holds a position must be moved by `move_session`: declare it in MOVED_FIELDS (and move it), or in
        # UNMOVED_FIELDS when it holds none.
        fields = {f.name for f in dataclasses.fields(SessionState)}
        declared = set(session_grid.MOVED_FIELDS) | set(session_grid.UNMOVED_FIELDS)
        self.assertEqual(set(session_grid.MOVED_FIELDS) & set(session_grid.UNMOVED_FIELDS), set())
        self.assertEqual(fields - declared, set(), "fields not declared in session_grid")
        self.assertEqual(declared - fields, set(), "declared fields that SessionState does not have")


if __name__ == "__main__":
    unittest.main()

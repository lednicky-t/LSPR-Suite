"""Fixes from the Image tools tab audit (`apps/LSPRi/eva/docs/image_tools_tab_audit_2026-12-16.md`), the parts without widgets:

- B1: undo / redo of a rotation, flip or crop must not remap the ROIs a second time (`UndoManager.replaying`).
- B2: every `GeometryModule` command is one undo step together with the ROI move it causes, from any caller.
- B4: a rotation or flip moves the crop with the sample (`transform.crop_following_content`).
- P1: `geometry_change_remapper` gives the same numbers as `remap_point_for_geometry_change`, bit for bit.
- P2: moving the ruler's anchors is not a `display_changed`.
- P3: the outside-source mask cache gives the same image as building it each time.
- P5: batches with a `merge_key` merge into one step within their time window.
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.image_tools.geometry import transform as T
    from lspr_imaging_app.image_tools.geometry.model import CropDefinition, GeometrySettings
    from lspr_imaging_app.image_tools.geometry.module import GeometryModule
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.roi_geometry_sync import RoiGeometrySync
    from lspr_imaging_app.undo import FunctionCommand, undo_manager
    from lspr_imaging_app.undo import manager as undo_module
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

RAW = (900, 1300)


class _Dataset(QObject):
    """Only what `RoiGeometrySync` reads of `DatasetModule`."""

    dataset_loaded = pyqtSignal(object)
    metadata_changed = pyqtSignal(object)
    dataset_cleared = pyqtSignal()

    def raw_plane_shape(self) -> tuple[int, int]:
        return RAW


def _centre(toolbox: RoiToolbox, roi_id: int) -> tuple[float, float]:
    roi = toolbox.roi_by_id(roi_id)
    return (float(roi.center_x), float(roi.center_y))  # copied: `roi_by_id` is the live object


class GeometryUndoTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.geometry = GeometryModule()
        self.geometry.set_raw_shape_source(lambda: RAW)
        self.toolbox = RoiToolbox()
        self.dataset = _Dataset()
        self.sync = RoiGeometrySync(self.geometry, self.toolbox, self.dataset)
        self.roi = self.toolbox.add_roi(200.0, 300.0, sample_diameter_px=10.0)
        undo_manager.clear()

    def tearDown(self) -> None:
        undo_manager.clear()

    def _labels(self) -> list[str]:
        return [command.label for command in undo_manager._undo_stack]

    def test_undo_and_redo_move_the_rois_exactly_once(self) -> None:
        start = _centre(self.toolbox, self.roi)
        self.geometry.set_rotation(5.0)
        rotated = _centre(self.toolbox, self.roi)
        self.assertNotEqual(rotated, start)
        self.assertEqual(len(self._labels()), 1)

        undo_manager.undo()
        self.assertEqual(_centre(self.toolbox, self.roi), start)
        self.assertEqual(self._labels(), [])  # no stray "Reposition ROI" step
        undo_manager.redo()
        self.assertEqual(_centre(self.toolbox, self.roi), rotated)  # once, not twice
        self.assertEqual(len(self._labels()), 1)
        undo_manager.undo()
        undo_manager.undo()  # nothing left: the ROI must stay with the image
        self.assertEqual(_centre(self.toolbox, self.roi), start)
        self.assertEqual(self.geometry.settings().rotation_angle_deg, 0.0)

    def test_every_geometry_command_is_one_undo_step(self) -> None:
        commands = (
            ("rotation", lambda: self.geometry.set_rotation(3.0)),
            ("reset rotation", lambda: self.geometry.set_rotation(0.0)),
            ("flip", lambda: self.geometry.set_flip(True, False)),
            ("crop", lambda: self.geometry.set_crop(50, 60, 400, 300)),
            ("reset crop", self.geometry.clear_crop),
        )
        for name, command in commands:
            with self.subTest(name):
                depth = len(undo_manager._undo_stack)
                before = _centre(self.toolbox, self.roi)
                command()
                self.assertEqual(len(undo_manager._undo_stack), depth + 1)
                self.assertNotEqual(_centre(self.toolbox, self.roi), before)  # the ROI moved, in that same step
                undo_manager.undo()
                self.assertEqual(_centre(self.toolbox, self.roi), before)
                undo_manager.redo()

    def test_a_command_inside_an_open_gesture_batch_joins_it(self) -> None:
        undo_manager.begin_batch("Gesture")
        self.geometry.set_rotation(1.0)
        self.geometry.set_flip(False, True)
        undo_manager.end_batch()
        self.assertEqual(self._labels(), ["Gesture"])

    def test_flip_keeps_the_crop_over_the_same_part_of_the_sample(self) -> None:
        self.geometry.set_crop(100, 100, 300, 200)
        inside = self.toolbox.add_roi(250.0, 150.0, sample_diameter_px=10.0)  # processed space = relative to the crop
        self.geometry.set_flip(True, False)
        crop = self.geometry.settings().crop
        self.assertEqual((crop.x, crop.y, crop.width, crop.height), (RAW[1] - 100 - 300, 100, 300, 200))
        x, y = _centre(self.toolbox, inside)
        self.assertTrue(0 <= x < 300 and 0 <= y < 200, (x, y))  # still inside the crop, mirrored within it
        self.assertAlmostEqual(x, 299.0 - 250.0)
        undo_manager.undo()
        self.assertEqual(self.geometry.settings().crop, CropDefinition(100, 100, 300, 200, True))

    def test_rotation_keeps_the_crop_centre_on_the_sample(self) -> None:
        self.geometry.set_crop(400, 300, 200, 100)
        centre = self.toolbox.add_roi(99.5, 49.5, sample_diameter_px=4.0)  # the crop's centre pixel
        self.geometry.set_rotation(2.0)
        x, y = _centre(self.toolbox, centre)
        self.assertLess(abs(x - 99.5), 0.51)  # half a pixel of rounding at most (it moved ~37 px before)
        self.assertLess(abs(y - 49.5), 0.51)

    def test_without_a_raw_shape_the_crop_stays(self) -> None:
        self.geometry.set_raw_shape_source(None)
        self.geometry.set_crop(100, 100, 300, 200)
        self.geometry.set_flip(True, False)
        self.assertEqual(self.geometry.settings().crop, CropDefinition(100, 100, 300, 200, True))

    def test_ruler_anchors_are_not_a_display_change(self) -> None:
        cosmetic, display = [], []
        self.geometry.cosmetic_changed.connect(lambda change: cosmetic.append(change.reason))
        self.geometry.display_changed.connect(lambda change: display.append(change.reason))
        self.geometry.set_measurement_anchors(1.0, 2.0, 30.0, 40.0)
        self.geometry.set_scale_bar_visible(True)
        self.assertEqual(cosmetic, ["measurement_anchors", "scale_bar_visible"])  # the autosave still hears both
        self.assertEqual(display, ["scale_bar_visible"])


class CropFollowingContentTest(unittest.TestCase):
    def test_flip_is_exact_and_twice_is_the_identity(self) -> None:
        base = GeometrySettings(crop=CropDefinition(17, 33, 301, 199, True))
        for flip_h, flip_v in ((True, False), (False, True), (True, True)):
            flipped = replace(base, flip_horizontal=flip_h, flip_vertical=flip_v)
            crop = T.crop_following_content(RAW, base, flipped)
            expected_x = RAW[1] - 17 - 301 if flip_h else 17
            expected_y = RAW[0] - 33 - 199 if flip_v else 33
            self.assertEqual((crop.x, crop.y, crop.width, crop.height), (expected_x, expected_y, 301, 199))
            back = T.crop_following_content(RAW, replace(flipped, crop=crop), base)
            self.assertEqual(back, base.crop)

    def test_stays_inside_a_canvas_that_shrinks(self) -> None:
        tilted = GeometrySettings(rotation_angle_deg=20.0)
        canvas_h, canvas_w = T.spatial_output_shape(RAW, tilted)
        tilted = replace(tilted, crop=CropDefinition(0, 0, canvas_w, canvas_h, True))  # the whole tilted canvas
        crop = T.crop_following_content(RAW, tilted, replace(tilted, rotation_angle_deg=0.0))
        self.assertEqual((crop.x, crop.y, crop.width, crop.height), (0, 0, RAW[1], RAW[0]))

    def test_no_crop_is_left_alone(self) -> None:
        base = GeometrySettings()
        self.assertEqual(T.crop_following_content(RAW, base, replace(base, flip_horizontal=True)), CropDefinition())


class TransformSpeedupsTest(unittest.TestCase):
    def test_remapper_is_bit_identical(self) -> None:
        old = GeometrySettings(rotation_angle_deg=1.3, crop=CropDefinition(20, 30, 500, 400, True))
        new = replace(old, rotation_angle_deg=1.4, flip_vertical=True)
        remap = T.geometry_change_remapper(RAW, old, new)
        for point in ((0.0, 0.0), (123.25, 77.5), (499.0, 399.0)):
            self.assertEqual(remap(*point), T.remap_point_for_geometry_change(point, RAW, old, new))

    def test_outside_mask_cache_gives_the_same_image(self) -> None:
        image = np.random.default_rng(1).uniform(0, 4000, size=(120, 160)).astype(np.float32)
        settings = GeometrySettings(rotation_angle_deg=7.3)
        with mock.patch.object(T, "_cached_outside_source_mask", T._outside_source_mask):
            uncached = T.apply_spatial_preprocessing(image, settings)
        T._OUTSIDE_MASK_CACHE.clear()
        first = T.apply_spatial_preprocessing(image, settings)
        second = T.apply_spatial_preprocessing(image, settings)  # from the cache
        self.assertTrue(np.array_equal(uncached, first, equal_nan=True))
        self.assertTrue(np.array_equal(first, second, equal_nan=True))
        self.assertEqual(len(T._OUTSIDE_MASK_CACHE), 1)
        self.assertFalse(next(iter(T._OUTSIDE_MASK_CACHE.values())).flags.writeable)


class UndoMergeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = undo_module.UndoManager()
        self.value = 0
        self.key = object()

    def _nudge(self, to: int) -> None:
        old = self.value

        def apply() -> None:
            self.value = to

        def revert() -> None:
            self.value = old

        self.manager.begin_batch("Rotated", merge_key=self.key, merge_window_s=1.5)
        apply()
        self.manager.push(FunctionCommand("Adjust rotation", undo_fn=revert, redo_fn=apply))
        self.manager.end_batch()

    def test_a_quick_run_is_one_step(self) -> None:
        for value in (1, 2, 3):
            self._nudge(value)
        self.assertEqual(len(self.manager._undo_stack), 1)
        self.manager.undo()
        self.assertEqual(self.value, 0)
        self.manager.redo()
        self.assertEqual(self.value, 3)

    def test_a_pause_starts_a_new_step(self) -> None:
        clock = [100.0]
        with mock.patch.object(undo_module.time, "monotonic", lambda: clock[0]):
            self._nudge(1)
            clock[0] += 2.0
            self._nudge(2)
        self.assertEqual(len(self.manager._undo_stack), 2)

    def test_no_merge_after_an_undo(self) -> None:
        self._nudge(1)
        self._nudge(2)
        self.manager.undo()
        self._nudge(5)
        self.assertEqual(len(self.manager._undo_stack), 1)  # the undone run is gone; the new nudge is its own step
        self.manager.undo()
        self.assertEqual(self.value, 0)

    def test_replaying_is_true_only_inside_undo_and_redo(self) -> None:
        seen = []
        self.manager.push(FunctionCommand("x", undo_fn=lambda: seen.append(self.manager.replaying), redo_fn=lambda: seen.append(self.manager.replaying)))
        self.manager.undo()
        self.manager.redo()
        self.assertEqual(seen, [True, True])
        self.assertFalse(self.manager.replaying)

    def test_step_joins_an_open_batch(self) -> None:
        self.manager.begin_batch("outer")
        with self.manager.step("inner"):
            self.manager.push(FunctionCommand("a", undo_fn=lambda: None, redo_fn=lambda: None))
        self.assertTrue(self.manager.batch_open)
        self.manager.end_batch()
        self.assertEqual([c.label for c in self.manager._undo_stack], ["outer"])


if __name__ == "__main__":
    unittest.main()

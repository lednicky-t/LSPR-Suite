"""Widget fixes from the Image tools tab audit (`apps/LSPRi/eva/docs/image_tools_tab_audit_2026-12-16.md`):

- B3: the Measure calibration fields keep decimals, and Apply sends the exact values, so a distance typed on a slanted ruler
  calibrates x and y equally.
- B5: a calibration of exactly 1 µm/px is still shown as micrometers.
- P5: a quick run of Rotate's arrow-key nudges is one undo step.
- P4: the tab's icons come from a cache.
"""

from __future__ import annotations

import sys
import unittest
from unittest import mock

from PyQt6 import QtWidgets
from PyQt6.QtCore import Qt

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    import pyqtgraph as pg

    from lspr_ui import get_active_theme
    from lspr_imaging_app.image_tools import ActiveToolModule, GeometryModule
    from lspr_imaging_app.panels.image import transforms_settings
    from lspr_imaging_app.panels.image.length_field import LengthField
    from lspr_imaging_app.panels.image.measure_controls import MeasureCalibrationControls
    from lspr_imaging_app.panels.image.rotate_line_tool import RotateLineTool
    from lspr_imaging_app.undo import manager as undo_module
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class MeasureControlsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.host = QtWidgets.QWidget()
        self.controls = MeasureCalibrationControls(self.host, get_active_theme())
        self.sent: list[tuple[float, float]] = []
        self.controls.apply_requested.connect(lambda dx, dy: self.sent.append((dx, dy)))

    def tearDown(self) -> None:
        self.host.deleteLater()

    def test_d_on_a_slanted_ruler_calibrates_both_axes_equally(self) -> None:
        self.controls.set_deltas(30.0, 400.0)  # the audit's example: dx 30 px, dy 400 px
        self.controls._d_um_spin.setValue(100.0)
        self.controls._d_um_spin.editingFinished.emit()
        self.controls._apply_button.click()
        (dx_um, dy_um), = self.sent
        self.assertAlmostEqual(dx_um / 30.0, dy_um / 400.0, places=12)  # was 0.233 vs 0.250 µm/px with whole micrometers
        self.assertAlmostEqual(dx_um / 30.0, 100.0 / (30.0**2 + 400.0**2) ** 0.5, places=12)

    def test_fields_show_decimals(self) -> None:
        self.controls.set_deltas(3.0, 4.0)
        self.controls._d_um_spin.setValue(2.5)
        self.controls._d_um_spin.editingFinished.emit()
        self.assertAlmostEqual(self.controls._dx_um_spin.value(), 1.5)
        self.assertAlmostEqual(self.controls._dy_um_spin.value(), 2.0)

    def test_a_value_typed_without_confirming_is_used_by_apply(self) -> None:
        self.controls.set_deltas(60.0, 0.0)
        self.controls._dx_um_spin.setValue(50.0)  # no editingFinished: the Apply button takes no focus
        self.controls._apply_button.click()
        self.assertEqual(self.sent, [(50.0, 0.0)])

    def test_a_typed_value_with_no_pixel_span_still_reaches_apply(self) -> None:
        self.controls.set_deltas(0.0, 40.0)
        self.controls._dx_um_spin.setValue(10.0)
        self.controls._dx_um_spin.editingFinished.emit()
        self.controls._apply_button.click()
        self.assertEqual(self.sent[0][0], 10.0)  # GeometryModule then says "dx between the ruler guides is zero"


class LengthFieldTest(unittest.TestCase):
    def test_one_micrometer_per_pixel_is_still_micrometers(self) -> None:
        geometry = GeometryModule()
        geometry.set_measurement_anchors(0.0, 0.0, 10.0, 0.0)
        geometry.apply_measurement_calibration(10.0, 0.0)  # exactly 1.000 µm/px; switches the units to µm
        field = LengthField(geometry)
        try:
            self.assertEqual(field._unit.text(), "µm")
            self.assertTrue(field._unit.isChecked())
        finally:
            field.deleteLater()
            undo_manager.clear()


class RotateNudgeUndoTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.plot = pg.PlotItem()
        self.geometry = GeometryModule()
        self.tool = RotateLineTool(self.plot, self.geometry)
        self.tool.set_active(True)

    def tearDown(self) -> None:
        undo_manager.clear()

    def _press(self, key: Qt.Key = Qt.Key.Key_Right) -> None:
        self.assertTrue(self.tool.handle_key(key, Qt.KeyboardModifier.NoModifier))

    def test_a_quick_run_of_nudges_is_one_undo_step(self) -> None:
        for _ in range(5):
            self._press()
        self.assertAlmostEqual(self.geometry.settings().rotation_angle_deg, 0.5)
        self.assertEqual(len(undo_manager._undo_stack), 1)
        undo_manager.undo()
        self.assertEqual(self.geometry.settings().rotation_angle_deg, 0.0)
        undo_manager.redo()
        self.assertAlmostEqual(self.geometry.settings().rotation_angle_deg, 0.5)

    def test_nudges_after_a_pause_are_a_new_step(self) -> None:
        clock = [50.0]
        with mock.patch.object(undo_module.time, "monotonic", lambda: clock[0]):
            self._press()
            clock[0] += 5.0
            self._press()
        self.assertEqual(len(undo_manager._undo_stack), 2)
        undo_manager.undo()
        self.assertAlmostEqual(self.geometry.settings().rotation_angle_deg, 0.1)

    def test_a_two_click_rotation_never_merges_with_nudges(self) -> None:
        self._press()
        self.tool.on_left_click(0.0, 0.0)
        self.tool.on_left_click(100.0, 10.0)
        self.assertEqual(len(undo_manager._undo_stack), 2)


class TransformsSectionIconsTest(unittest.TestCase):
    def test_a_geometry_change_reuses_the_icons(self) -> None:
        geometry = GeometryModule()
        section = transforms_settings.TransformsSection(geometry, ActiveToolModule())
        try:
            geometry.set_rotation(0.1)  # draws the enabled Reset icon once
            geometry.set_rotation(0.0)
            redrawn = AssertionError("icon drawn again")
            with mock.patch.object(transforms_settings, "load_tabler_icon", side_effect=redrawn), mock.patch.object(
                transforms_settings, "_render_glyph_with_paths", side_effect=redrawn
            ):
                geometry.set_rotation(0.1)
                geometry.set_rotation(0.0)
        finally:
            section.deleteLater()
            undo_manager.clear()


if __name__ == "__main__":
    unittest.main()

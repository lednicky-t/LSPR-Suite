"""The scale bar and the signal map's legend can be dragged on the image (2026-12-21, `panels/image/movable_decoration.py`, `scale_bar_actions.py`).

Pinned: which corner an object is tied to and how it follows the image; a real mouse drag moves it without touching the ROIs; double-click switches the units;
the menus offer what can be done; place and length are remembered and survive a zoom; a hand-edited settings file is not trusted. Offscreen, numbers only.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QApplication, QToolButton, QWidget

    from lspr_imaging_app.analysis.signal_map import SignalMapView
    from lspr_imaging_app.dataset import DatasetModule
    from lspr_imaging_app.image_tools import (
        ActiveToolModule, BackgroundModule, ChromaticModule, GeometryModule, MaskModule, MaskScopeModule,
    )
    from lspr_imaging_app.panels.image import ImagePanel
    from lspr_imaging_app.panels.image.movable_decoration import Anchor, anchor_for, place
    from lspr_imaging_app.panels.image.scale_bar_overlay import length_label, step_length
    from lspr_imaging_app.panels.image.signal_map_group import SignalMapGroup
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.selection import HighlightRangeModule, ReferenceFrameModule, SelectionModule
    from lspr_imaging_app.storage.ui_state_keys import IMAGE_SCALE_BAR_LENGTH, IMAGE_SCALE_BAR_PLACE
    from lspr_imaging_app.undo import undo_manager
    from tests.integration.test_lspri_rewrite_image_panel import _pump, _write_dataset
except ImportError as error:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(error)
    raise

_APP = QApplication.instance() or QApplication([])
_LEFT, _RIGHT, _NONE = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton
IMAGE, PLOT = QRectF(100, 50, 400, 300), QRectF(0, 0, 600, 400)


class AnchorGeometryTest(unittest.TestCase):
    def test_the_nearest_corner_is_the_one_kept(self) -> None:
        for box, corner in (
            (QRectF(110, 60, 80, 20), (False, False)), (QRectF(400, 60, 80, 20), (True, False)),
            (QRectF(110, 320, 80, 20), (False, True)), (QRectF(400, 320, 80, 20), (True, True)),
        ):
            anchor = anchor_for(box, IMAGE)
            self.assertEqual((anchor.right, anchor.bottom), corner)
            self.assertEqual(place(anchor, box.width(), box.height(), IMAGE, PLOT), box, "dropped there, drawn there")

    def test_it_grows_away_from_its_corner_and_follows_the_image(self) -> None:
        anchor = anchor_for(QRectF(400, 320, 80, 20), IMAGE)  # bottom right, 20 and 10 px in
        self.assertEqual(place(anchor, 120, 20, IMAGE, PLOT).bottomRight(), QPointF(480, 340))
        self.assertEqual(place(anchor, 80, 20, QRectF(0, 0, 300, 200), PLOT).bottomRight(), QPointF(280, 190))

    def test_it_never_leaves_the_plot(self) -> None:
        self.assertEqual(place(Anchor(False, False, -500.0, 5000.0), 80, 20, IMAGE, PLOT), QRectF(0, 380, 80, 20))

    def test_a_saved_place_is_read_back_and_junk_is_not(self) -> None:
        anchor = Anchor(True, False, 3.5, -2.0)
        self.assertEqual(Anchor.from_payload(anchor.to_payload()), anchor)
        for junk in (None, [], "x", [1, 0, 2.0, 2.0], [True, False, "a", 1.0], [True, False, float("nan"), 1.0], [True, False, True, 1.0]):
            self.assertIsNone(Anchor.from_payload(junk), junk)


class ScaleBarLengthTest(unittest.TestCase):
    def test_the_steps_are_the_round_lengths(self) -> None:
        up, value = [], 0.001
        for _ in range(12):
            value = step_length(value, +1)
            up.append(value)
        self.assertEqual(up, [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
        down = [value := step_length(value, -1) for _ in range(11)]
        self.assertEqual(down, up[-2::-1])

    def test_the_label_uses_the_unit_that_keeps_the_number_small(self) -> None:
        self.assertEqual([length_label(v, "um") for v in (0.5, 1.0, 200.0, 1000.0)], ["500 nm", "1 µm", "200 µm", "1 mm"])
        self.assertEqual(length_label(1000.0, "px"), "1000 px")


class _Store(dict):
    def set(self, key: str, value: object) -> None:
        self[key] = value


class OnTheImageTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dataset, self.geometry = DatasetModule(), GeometryModule()
        self.rois, self.selection = RoiToolbox(), SelectionModule()
        self.panel = ImagePanel(
            self.dataset, self.geometry, MaskModule(), ChromaticModule(), BackgroundModule(), self.rois,
            self.selection, ActiveToolModule(), ReferenceFrameModule(), HighlightRangeModule(), mask_scope=MaskScopeModule(),
        )
        self.panel.resize(900, 700)
        self.panel.show()
        self.dataset.load_dataset(_write_dataset(Path(self._tmp.name)))
        _pump()
        self.vb = self.panel.canvas.plot.vb
        self.vb.setRange(xRange=(0.0, 80.0), yRange=(0.0, 64.0), padding=0.0)
        self.geometry.set_scale_bar_visible(True)
        _pump(0.2)
        self.bar = self.panel.canvas.scale_bar_item
        self.actions = self.panel.tab_tools.scale_bar_actions
        self.store = _Store()
        self.actions.restore(self.store)
        self.assertTrue(self.bar.isVisible())

    def tearDown(self) -> None:
        self.panel._renderer.stop()
        self.panel.close()
        self._tmp.cleanup()
        undo_manager.clear()

    # -- a real mouse, through the view and pyqtgraph's scene ----------------------------------------------------------------------

    def _send(self, kind: QEvent.Type, at: QPointF, button: Qt.MouseButton, buttons: Qt.MouseButton) -> None:
        viewport = self.panel.canvas.view.viewport()
        spot = QPointF(self.panel.canvas.view.mapFromScene(self.vb.mapToScene(at)))
        time.sleep(0.02)  # pyqtgraph drops moves that come faster than its rate limit
        QApplication.sendEvent(viewport, QMouseEvent(kind, spot, QPointF(viewport.mapToGlobal(spot.toPoint())), button, buttons, Qt.KeyboardModifier.NoModifier))

    def drag(self, start: QPointF, by: QPointF) -> None:
        self._send(QEvent.Type.MouseMove, start, _NONE, _NONE)
        self._send(QEvent.Type.MouseButtonPress, start, _LEFT, _LEFT)
        for part in (0.3, 0.7, 1.0):
            self._send(QEvent.Type.MouseMove, start + by * part, _NONE, _LEFT)
        self._send(QEvent.Type.MouseButtonRelease, start + by, _LEFT, _NONE)

    def test_a_drag_moves_the_scale_bar_and_nothing_else(self) -> None:
        self.panel.ribbon.tool_ribbon.set_category("ROIs")  # where a left drag on the image selects ROIs
        self.rois.add_roi(40.0, 30.0, sample_diameter_px=60.0)
        self.selection.set_roi_selection(set(self.rois.sample_ids(r.area_roi_id for r in self.rois.rois())))
        _pump(0.2)
        positions = [repr(roi) for roi in self.rois.rois()]
        before, selected = QRectF(self.bar.boundingRect()), set(self.selection.selected_roi_ids())
        self.drag(before.center(), QPointF(-200.0, -150.0))
        after = self.bar.boundingRect()
        self.assertAlmostEqual(after.left() - before.left(), -200.0, delta=1.5)
        self.assertAlmostEqual(after.top() - before.top(), -150.0, delta=1.5)
        self.assertEqual(set(self.selection.selected_roi_ids()), selected)
        self.assertEqual([repr(roi) for roi in self.rois.rois()], positions)
        self.assertEqual(Anchor.from_payload(self.store[IMAGE_SCALE_BAR_PLACE.key]), self.bar.anchor(), "remembered")

    def test_a_drag_moves_the_legend_and_does_not_open_its_menu(self) -> None:
        self.panel.canvas.signal_map.set_view(SignalMapView(3, {1: "#123456"}, {1: 0.5}, {1: 0.1}, {1: "ROI 1"}, "Shift", "nm", "viridis", 0.0, 1.0))
        legend, clicks = self.panel.canvas.signal_map.legend, []
        legend.scheme_clicked.connect(clicks.append)
        before = QRectF(legend.boundingRect())
        self.drag(before.center(), QPointF(-300.0, 100.0))
        self.assertAlmostEqual(legend.boundingRect().left() - before.left(), -300.0, delta=1.5)
        self.assertEqual(legend._layout()["chip"], legend.boundingRect(), "drawn and clicked where it was dropped")
        self.assertEqual(clicks, [])
        legend.reset_place()
        self.assertEqual(legend.boundingRect(), before)

    def test_a_zoom_keeps_it_at_its_distance_from_the_visible_image(self) -> None:
        self.bar.set_anchor(Anchor(False, False, 30.0, 40.0))
        for x, y in (((0.0, 80.0), (0.0, 64.0)), ((30.0, 40.0), (20.0, 28.0)), ((-40.0, 160.0), (-60.0, 124.0))):
            self.vb.setRange(xRange=x, yRange=y, padding=0.0)
            _pump(0.05)
            corner = self.vb.mapFromScene(self.vb.mapViewToScene(QPointF(0.0, 0.0)))
            self.assertAlmostEqual(self.bar.boundingRect().left(), max(corner.x(), 0.0) + 30.0, delta=0.5)
            self.assertAlmostEqual(self.bar.boundingRect().top(), max(corner.y(), 0.0) + 40.0, delta=0.5)

    def test_a_double_click_on_the_scale_bar_switches_the_units_or_says_why_not(self) -> None:
        said: list[str] = []
        self.actions._notify = said.append
        at = self.bar.boundingRect().center()

        def double_click() -> None:
            self._send(QEvent.Type.MouseMove, at, _NONE, _NONE)
            for kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseButtonRelease):
                self._send(kind, at, _LEFT, _NONE if kind is QEvent.Type.MouseButtonRelease else _LEFT)

        double_click()
        self.assertEqual(self.bar.unit(), "px")
        self.assertEqual(len(said), 1)
        self.assertIn("calibration", said[0])
        with mock.patch.object(self.geometry, "can_display_micrometers", return_value=True), \
                mock.patch.object(self.geometry, "set_display_units") as units:
            double_click()
        units.assert_called_once()

    def test_a_fixed_length_keeps_its_label_while_zooming_and_can_be_reset(self) -> None:
        automatic = self.bar.label()
        self.actions.step_length(+1)
        fixed, length = self.bar.label(), self.bar.boundingRect().width()
        self.assertNotEqual(fixed, automatic)
        self.assertEqual(self.store[IMAGE_SCALE_BAR_LENGTH["px"].key], self.bar.fixed_length("px"))
        self.vb.setRange(xRange=(0.0, 40.0), yRange=(0.0, 32.0), padding=0.0)
        _pump(0.05)
        self.assertEqual(self.bar.label(), fixed)
        self.assertGreater(self.bar.boundingRect().width(), 1.5 * length, "the bar grew with the image")
        self.vb.setRange(xRange=(0.0, 80.0), yRange=(0.0, 64.0), padding=0.0)
        self.actions.automatic_length()
        self.assertEqual(self.bar.label(), automatic)
        self.assertIsNone(self.store[IMAGE_SCALE_BAR_LENGTH["px"].key])

    def test_the_steps_stop_at_the_plot_and_at_one_pixel(self) -> None:
        for by in (+1, -1):
            for _ in range(20):
                self.actions.step_length(by)
            self.assertFalse(self.bar.can_step(by))
            self.assertLessEqual(self.bar.boundingRect().width(), self.vb.width())
        self.assertGreaterEqual(self.bar.fixed_length("px"), 1.0)

    def test_the_menu_offers_what_can_be_done(self) -> None:
        def texts(menu) -> list[str]:
            return [a.text() for a in menu.actions() if a.text() and a.isVisible()]

        self.assertEqual(texts(self.actions.menu()), ["Colour...", "Hide scale bar"])  # not calibrated, not moved, automatic length
        self.bar.set_anchor(Anchor(False, False, 30.0, 40.0))
        menu = self.actions.menu()
        menu.findChild(QToolButton, "longer").click()
        self.assertEqual(texts(menu), ["Automatic length", "Colour...", "Reset position", "Hide scale bar"])
        next(a for a in menu.actions() if a.text() == "Reset position").trigger()
        self.assertIsNone(self.bar.anchor())
        self.assertIsNone(self.store[IMAGE_SCALE_BAR_PLACE.key])
        with mock.patch.object(self.geometry, "can_display_micrometers", return_value=True):
            self.assertTrue(any(text.startswith("Show in ") for text in texts(self.actions.menu())))
        next(a for a in self.actions.menu().actions() if a.text() == "Hide scale bar").trigger()
        self.assertFalse(self.geometry.settings().scale_bar_visible)

    def test_what_was_saved_comes_back_and_junk_does_not(self) -> None:
        self.actions.restore(_Store({IMAGE_SCALE_BAR_PLACE.key: [False, True, 12.0, 8.0], IMAGE_SCALE_BAR_LENGTH["px"].key: 5}))
        self.assertEqual((self.bar.anchor(), self.bar.label()), (Anchor(False, True, 12.0, 8.0), "5 px"))
        self.actions.restore(_Store({IMAGE_SCALE_BAR_PLACE.key: [1, 2], IMAGE_SCALE_BAR_LENGTH["px"].key: -5.0}))
        self.assertEqual((self.bar.anchor(), self.bar.fixed_length("px")), (None, None))


class LegendMenuTest(unittest.TestCase):
    def test_reset_position_is_offered_once_the_legend_was_moved(self) -> None:
        parent = QWidget()
        group, asked = SignalMapGroup(parent), []
        group.legend_reset_requested.connect(lambda: asked.append(1))
        self.assertNotIn("Reset position", [a.text() for a in group.context_menu().actions()])
        next(a for a in group.context_menu(legend_moved=True).actions() if a.text() == "Reset position").trigger()
        self.assertEqual(asked, [1])


if __name__ == "__main__":
    unittest.main()

"""Integration tests for the LSPRi rewrite's area selection: the General
picker, the drag gesture + marching ants, and every tool it restricts.

Only runs on the `apps/LSPRi/eva` `rewrite` branch. Real `QApplication` and
widgets, driven by direct method/signal calls (no screen coordinates), same
pattern as `test_lspri_rewrite_histogram_panel.py`.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

from PyQt6 import QtWidgets

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402
from tests._qt_cleanup import destroy_panel  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.dataset import DatasetModule
    from lspr_imaging_app.dataset.model import ImageDataset, ImageKey, ImageRecord
    from lspr_imaging_app.image_tools import (
        ActiveToolModule,
        BackgroundModule,
        ChromaticModule,
        GeometryModule,
        ImageTool,
        MaskModule,
        MaskScopeModule,
    )
    from lspr_imaging_app.panels.histogram import HistogramPanel
    from lspr_imaging_app.panels.image import ImagePanel
    from lspr_imaging_app.panels.image.selection_toolbar import SelectionToolbar
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.selection import (
        AreaSelectionMode,
        AreaSelectionModule,
        HighlightRangeModule,
        ReferenceFrameModule,
        SelectionModule,
    )
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

from unittest.mock import patch  # noqa: E402

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

_SHAPE = (64, 80)
_FRAME = (0, 500.0)


def _pump(seconds: float = 0.5) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _APP.processEvents()
        time.sleep(0.01)


def _pump_until(condition, timeout: float = 15.0) -> None:
    """Pump events until `condition()` holds. A fixed pause is not enough on a slow CI runner."""
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        _APP.processEvents()
        time.sleep(0.01)


def _write_dataset(root: Path) -> ImageDataset:
    frame = np.full(_SHAPE, 150.0, dtype=np.float32)
    frame[10:20, 10:20] = 3000.0  # bright block, left half
    frame[40:50, 50:60] = 3000.0  # bright block, right half
    path = root / "c0_w500.tif"
    tifffile.imwrite(str(path), frame)
    record = ImageRecord(key=ImageKey(wavelength_nm=500.0, spectral_cube_index=0), path=path)
    return ImageDataset(folder=root, records=[record], source_format="image_stack")


class AreaSelectionIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dataset_model = _write_dataset(Path(self._tmp.name))
        self.dataset = DatasetModule()
        self.geometry = GeometryModule()
        self.mask = MaskModule()
        self.chromatic = ChromaticModule()
        self.roi_toolbox = RoiToolbox()
        self.highlight_range = HighlightRangeModule()
        self.active_tool = ActiveToolModule()
        self.area = AreaSelectionModule()
        self.image_panel = ImagePanel(
            self.dataset, self.geometry, self.mask, self.chromatic, BackgroundModule(), self.roi_toolbox,
            SelectionModule(), self.active_tool, ReferenceFrameModule(), self.highlight_range,
            mask_scope=MaskScopeModule(), area_selection=self.area,
        )
        self.histogram = HistogramPanel(
            self.image_panel, self.geometry, self.mask, self.chromatic, self.roi_toolbox, self.highlight_range,
        )
        self.image_panel.resize(900, 600)
        self.image_panel.show()
        self.dataset.load_dataset(self.dataset_model)
        _pump_until(lambda: self.image_panel.canvas.area_tool._image_shape is not None)  # first picture drawn
        _pump()

    def tearDown(self) -> None:
        self.image_panel._renderer.stop()
        destroy_panel(_APP, self.image_panel)
        self._tmp.cleanup()

    # -- picker / gesture / ants -------------------------------------------

    def _toolbar(self) -> SelectionToolbar:
        return self.image_panel._selection_tools.toolbar

    def _pick(self, mode: AreaSelectionMode) -> None:
        self._toolbar().tool_button(mode).click()

    def test_picking_rectangle_arms_the_draw_tool_and_picking_it_again_leaves_it_keeping_the_selection(self) -> None:
        self._pick(AreaSelectionMode.RECTANGLE)
        self.assertIs(self.active_tool.active(), ImageTool.SELECT_AREA)
        self.assertTrue(self._toolbar().tool_button(AreaSelectionMode.RECTANGLE).isChecked())
        self.area.set_rectangle(5, 5, 20, 20)
        self._pick(AreaSelectionMode.RECTANGLE)
        self.assertIsNone(self.active_tool.active())
        self.assertFalse(self._toolbar().tool_button(AreaSelectionMode.RECTANGLE).isChecked())
        self.assertTrue(self.area.has_selection())

    def test_deselect_is_in_the_right_click_menu_and_has_no_button(self) -> None:
        """2026-11-15 (maintainer: the Deselect icon "can be removed, it is in the context menu")."""
        from unittest.mock import patch

        from PyQt6.QtCore import QPointF

        self.assertFalse(hasattr(self._toolbar(), "deselect_button"))
        self.area.set_rectangle(5, 5, 20, 20)
        scene = self.image_panel.canvas.plot.vb.mapViewToScene(QPointF(10.5, 10.5))
        with patch("lspr_imaging_app.panels.image.interaction.show_tool_context_menu", return_value="Deselect") as menu:
            self.image_panel._interaction._context_menu([], scene)
        entries = [label for label, _enabled in menu.call_args.args[1]]
        self.assertIn("Deselect", entries)
        self.assertIn("Invert selection", entries)
        self.assertFalse(self.area.has_selection())

    def test_deselect_is_offered_outside_the_selection_too_without_invert(self) -> None:
        """2026-12-21 (maintainer): a right-click outside the selection still offers Deselect (as Photoshop); Invert stays inside-only."""
        from unittest.mock import patch

        from PyQt6.QtCore import QPointF

        self.area.set_rectangle(5, 5, 20, 20)
        scene = self.image_panel.canvas.plot.vb.mapViewToScene(QPointF(40.5, 40.5))
        self.assertFalse(self.image_panel._interaction._point_in_selection(scene))
        with patch("lspr_imaging_app.panels.image.interaction.show_tool_context_menu", return_value="Deselect") as menu:
            self.image_panel._interaction._context_menu([], scene)
        entries = [label for label, _enabled in menu.call_args.args[1]]
        self.assertIn("Deselect", entries)
        self.assertNotIn("Invert selection", entries)
        self.assertIn("Deselect", menu.call_args.kwargs["separate_before"])
        self.assertFalse(self.area.has_selection())

    def test_the_right_click_menu_keeps_invert_and_deselect_together_and_exit_tool_last(self) -> None:
        """2026-11-16 (maintainer): Exit tool is always the last entry, Invert and Deselect sit side by side and wear icons."""
        from unittest.mock import patch

        from PyQt6.QtCore import QPointF

        self.area.set_rectangle(5, 5, 20, 20)
        scene = self.image_panel.canvas.plot.vb.mapViewToScene(QPointF(10.5, 10.5))
        tool_entries = [("Select ROIs in selection", True), ("Lock", True), ("Unlock", False), ("Exit tool", True)]
        with patch("lspr_imaging_app.panels.image.interaction.show_tool_context_menu", return_value=None) as menu:
            self.image_panel._interaction._context_menu(tool_entries, scene)
        labels = [label for label, _enabled in menu.call_args.args[1]]
        self.assertEqual(labels[-1], "Exit tool")
        self.assertEqual(labels.count("Exit tool"), 1)
        self.assertEqual(labels.index("Deselect"), labels.index("Invert selection") + 1, "together")
        self.assertLess(labels.index("Lock"), labels.index("Invert selection"))
        self.assertNotIn("Lock to selection", labels, "the entry reads just Lock (2026-11-16)")
        icons = menu.call_args.kwargs["icons"]
        for label in ("Lock", "Unlock", "Invert selection", "Deselect"):
            self.assertFalse(icons[label].isNull(), label)
        self.assertIn("Invert selection", menu.call_args.kwargs["separate_before"])
        self.assertIn("Exit tool", menu.call_args.kwargs["separate_before"])

        # With no tool entry at all (a plain right-click) the order is the same, Lock before the pair. Since 2026-11-23 the Mask submenu follows the pair.
        with patch("lspr_imaging_app.panels.image.interaction.show_tool_context_menu", return_value=None) as plain:
            self.image_panel._interaction._context_menu([], scene)
        plain_labels = [label for label, _enabled in plain.call_args.args[1]]
        # the export follows the Mask entries (2026-12-19), with its "Image frame only" switch under it (2026-12-22)
        self.assertEqual(plain_labels[-5:], ["Invert selection", "Deselect", "Mask", "Export image with overlays...", "Image frame only"])

    def test_the_armed_tools_right_click_menu_offers_add_roi_from_the_selection_only_with_a_selection(self) -> None:
        """2026-11-19 (maintainer): an armed selection tool's menu offers Add ROI > Current selection, as the ROIs tab's menu does."""
        from unittest.mock import patch

        from PyQt6.QtCore import QPointF

        from lspr_imaging_app.panels.image.roi_context_menu import ADD_ROI_SUBMENU, ADD_SELECTION_BLOBS, ADD_SELECTION_ONE

        interaction = self.image_panel._interaction
        scene = self.image_panel.canvas.plot.vb.mapViewToScene(QPointF(10.5, 10.5))
        target = "lspr_imaging_app.panels.image.interaction.show_tool_context_menu"

        with patch(target, return_value=None) as menu:  # nothing selected: still there, for Circle / Rectangle (2026-11-23), without Current selection
            interaction._show_select_area_context_menu(scene)
        self.assertIn((ADD_ROI_SUBMENU, True), menu.call_args.args[1])
        from PyQt6.QtWidgets import QMenu

        from lspr_imaging_app.panels.image.roi_context_menu import ADD_RECTANGLE, ADD_ROI

        probe = QMenu()
        picked = menu.call_args.kwargs["submenus"][ADD_ROI_SUBMENU](probe)
        self.assertEqual(sorted(picked.values()), sorted([ADD_ROI, ADD_RECTANGLE]))
        self.assertEqual([a.text() for a in probe.actions()], ["Circle", "Rectangle"])

        before_shapes = len(self.roi_toolbox.rois())
        with patch(target, return_value=ADD_ROI):
            interaction._show_select_area_context_menu(scene)
        with patch(target, return_value=ADD_RECTANGLE):
            interaction._show_select_area_context_menu(scene)
        self.assertEqual(len(self.roi_toolbox.rois()), before_shapes + 2)

        self.area.set_rectangle(5, 5, 20, 20)
        with patch(target, return_value=None) as menu:
            interaction._show_select_area_context_menu(scene)
        entries = menu.call_args.args[1]
        self.assertIn((ADD_ROI_SUBMENU, True), entries)
        labels = [label for label, _available in entries]
        self.assertGreater(labels.index(ADD_ROI_SUBMENU), labels.index("Select ROIs in selection"), "ROI entries together, ahead of Lock")
        self.assertLess(labels.index(ADD_ROI_SUBMENU), labels.index("Lock"))
        self.assertIn(ADD_ROI_SUBMENU, menu.call_args.kwargs["submenus"])
        self.assertFalse(menu.call_args.kwargs["icons"][ADD_ROI_SUBMENU].isNull())

        before = len(self.roi_toolbox.rois())
        with patch(target, return_value=ADD_SELECTION_ONE):
            interaction._show_select_area_context_menu(scene)
        self.assertEqual(len(self.roi_toolbox.rois()), before + 1)
        self.assertTrue(self.area.has_selection(), "the selection stays")
        with patch(target, return_value=ADD_SELECTION_BLOBS):
            interaction._show_select_area_context_menu(scene)
        self.assertGreater(len(self.roi_toolbox.rois()), before + 1)

    def test_the_armed_tools_add_roi_submenu_holds_current_selection_with_its_two_choices(self) -> None:
        """The real submenu (no pop-up): Add ROI > Current selection > All together / Separate blobs, and a picked entry answers with its choice."""
        from unittest import mock

        from PyQt6.QtWidgets import QMenu, QWidget

        from lspr_imaging_app.panels.image import context_menu
        from lspr_imaging_app.panels.image.roi_context_menu import (
            ADD_ROI_SUBMENU,
            ADD_SELECTION_BLOBS,
            ADD_SELECTION_ONE,
            fill_add_roi_from_selection,
        )

        shown: list = []
        pick = {"text": "Separate blobs"}

        class Spy(QMenu):
            def exec(self, *_args):  # noqa: A003 - Qt's name
                add_roi = next(a for a in self.actions() if a.text() == ADD_ROI_SUBMENU)
                current = next(a for a in add_roi.menu().actions() if a.text() == "Current selection")
                shown.append([a.text() for a in current.menu().actions()])  # (with the keys: `shortcuts.show_key`)
                return next(a for a in current.menu().actions() if a.text().split("\t")[0] == pick["text"])

        with mock.patch.object(context_menu, "QMenu", Spy):
            chosen = context_menu.show_tool_context_menu(
                QWidget(), [(ADD_ROI_SUBMENU, True), ("Exit tool", True)], submenus={ADD_ROI_SUBMENU: fill_add_roi_from_selection}
            )
            pick["text"] = "All together as one ROI"
            chosen_one = context_menu.show_tool_context_menu(
                QWidget(), [(ADD_ROI_SUBMENU, True), ("Exit tool", True)], submenus={ADD_ROI_SUBMENU: fill_add_roi_from_selection}
            )
        self.assertEqual(shown[0], ["All together as one ROI\tCtrl+R", "Separate blobs\tCtrl+Shift+R"])
        self.assertEqual(chosen, ADD_SELECTION_BLOBS)
        self.assertEqual(chosen_one, ADD_SELECTION_ONE)

    def test_only_the_picked_tool_is_checked(self) -> None:
        self._pick(AreaSelectionMode.LASSO)
        self._pick(AreaSelectionMode.WAND)
        checked = [mode for mode in (AreaSelectionMode.RECTANGLE, AreaSelectionMode.LASSO, AreaSelectionMode.WAND)
                   if self._toolbar().tool_button(mode).isChecked()]
        self.assertEqual(checked, [AreaSelectionMode.WAND])
        self.assertIs(self.area.mode(), AreaSelectionMode.WAND)

    def test_the_wand_does_not_drag(self) -> None:
        self._pick(AreaSelectionMode.WAND)
        self.assertFalse(self.image_panel.canvas.area_tool.begin_gesture(10.0, 10.0))

    def test_repicking_the_same_mode_rearms_after_another_tool(self) -> None:
        self._pick(AreaSelectionMode.LASSO)
        self.active_tool.set_active(ImageTool.MEASURE, True)
        self._pick(AreaSelectionMode.LASSO)
        self.assertIs(self.active_tool.active(), ImageTool.SELECT_AREA)

    def test_rectangle_drag_commits_on_finish_and_clamps_to_the_image(self) -> None:
        self._pick(AreaSelectionMode.RECTANGLE)
        tool = self.image_panel.canvas.area_tool
        self.assertTrue(tool.begin_gesture(10.0, 10.0))
        tool.update_gesture(500.0, 30.0)  # far past the right edge
        self.assertFalse(self.area.has_selection())  # nothing committed mid-drag
        tool.end_gesture()
        mask = self.area.mask(_SHAPE)
        self.assertTrue(mask[15, 79])
        self.assertFalse(mask[15, 5])
        self.assertEqual(int(mask.sum()), 20 * 70)  # rows 10..29, cols 10..79

    def test_lasso_drag_commits_a_polygon(self) -> None:
        self._pick(AreaSelectionMode.LASSO)
        tool = self.image_panel.canvas.area_tool
        tool.begin_gesture(10.0, 10.0)
        for point in [(30.0, 10.0), (30.0, 30.0), (10.0, 30.0)]:
            tool.update_gesture(*point)
        tool.end_gesture()
        self.assertTrue(self.area.mask(_SHAPE)[20, 20])
        self.assertFalse(self.area.mask(_SHAPE)[40, 40])

    def test_a_drag_may_start_outside_the_image_and_selects_only_the_inside(self) -> None:
        self._pick(AreaSelectionMode.RECTANGLE)
        tool = self.image_panel.canvas.area_tool
        self.assertTrue(tool.begin_gesture(-10.0, -10.0))
        tool.update_gesture(20.0, 30.0)
        tool.end_gesture()
        mask = self.area.mask(_SHAPE)
        self.assertEqual(int(mask.sum()), 30 * 20)  # rows 0..29, cols 0..19
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[0, 25])

    def test_lasso_excursion_outside_adds_no_outline_along_the_edge(self) -> None:
        """The true shape crosses the left edge only between y~8.6 and y~51.4;
        points dragged far outside must not make the border look selected
        beyond that span (clamping them onto the edge used to)."""
        self._pick(AreaSelectionMode.LASSO)
        tool = self.image_panel.canvas.area_tool
        tool.begin_gesture(5.0, 10.0)
        for point in [(40.0, 10.0), (40.0, 50.0), (5.0, 50.0), (-30.0, 60.0), (-30.0, 0.0)]:
            tool.update_gesture(*point)
        tool.end_gesture()
        path = tool._ants_item.path()
        spans = []
        for i in range(1, path.elementCount()):
            a, b = path.elementAt(i - 1), path.elementAt(i)
            if abs(a.x) < 1e-6 and abs(b.x) < 1e-6 and abs(a.y - b.y) > 1.0:
                spans.append((min(a.y, b.y), max(a.y, b.y)))
        self.assertTrue(spans)
        for low, high in spans:
            self.assertGreaterEqual(low, 8.0)
            self.assertLessEqual(high, 52.0)

    def test_a_drag_wholly_outside_the_image_selects_nothing(self) -> None:
        self._pick(AreaSelectionMode.RECTANGLE)
        tool = self.image_panel.canvas.area_tool
        tool.begin_gesture(-20.0, 10.0)
        tool.update_gesture(-5.0, 30.0)
        tool.end_gesture()
        self.assertFalse(self.area.has_selection())

    def test_ants_animate_only_while_an_outline_exists(self) -> None:
        tool = self.image_panel.canvas.area_tool
        self.assertFalse(tool.is_animating())
        self.area.set_rectangle(5, 5, 20, 20)
        self.assertTrue(tool.is_animating())
        self.area.clear()
        self.assertFalse(tool.is_animating())

    def _border_points(self, path) -> list[tuple[float, float]]:
        """Outline segments running along the image's left border (x == 0)
        inside the selection's own rows (10..30), as (y_start, y_end) pairs."""
        found = []
        for i in range(1, path.elementCount()):
            a, b = path.elementAt(i - 1), path.elementAt(i)
            if abs(a.x) < 1e-6 and abs(b.x) < 1e-6 and abs(a.y - b.y) > 5.0 and min(a.y, b.y) >= 10.0 - 1e-6 and max(a.y, b.y) <= 30.0 + 1e-6:
                found.append((a.y, b.y))
        return found

    def test_outline_is_the_editable_regions_boundary_in_every_invert_state(self) -> None:
        """Selection dragged out past the left edge. The editable region
        touches the left border there in the plain state (so the outline
        includes it) and does NOT when inverted (so the outline must not run
        along it). Checked over repeated inverts - an earlier version only got
        the first one right."""
        tool = self.image_panel.canvas.area_tool
        self.area.set_rectangle(-5, 10, 20, 30)  # covers cols 0..19, rows 10..29
        for _ in range(5):
            border = self._border_points(tool._ants_item.path())
            if self.area.is_inverted():
                self.assertEqual(border, [])
            else:
                self.assertNotEqual(border, [])
            self.assertGreater(tool._ants_item.path().elementCount(), 0)
            self.area.invert()

    def test_inverted_outline_still_encloses_the_far_image_border(self) -> None:
        self.area.set_rectangle(-5, 10, 20, 30)
        self.area.invert()
        rect = self.image_panel.canvas.area_tool._ants_item.path().boundingRect()
        self.assertAlmostEqual(rect.width(), float(_SHAPE[1]))
        self.assertAlmostEqual(rect.height(), float(_SHAPE[0]))

    def test_whole_image_selection_outlines_the_image_border(self) -> None:
        self.area.set_rectangle(-5, -5, 500, 500)
        rect = self.image_panel.canvas.area_tool._ants_item.path().boundingRect()
        self.assertAlmostEqual(rect.width(), float(_SHAPE[1]))

    # -- ribbon / general group -------------------------------------------------

    def test_the_selection_tools_sit_beside_the_image_not_in_the_ribbon_tabs(self) -> None:
        panel = self.image_panel
        toolbar = panel._selection_tools.toolbar
        self.assertFalse(hasattr(panel, "_area_pickers"), "the per-tab pickers are gone (2026-11-14)")
        self.assertTrue(toolbar.isVisible())
        # Since 2026-11-22 the toolbar is the content of a side rail (a grip over it), and the rail sits beside the canvas.
        rail = panel.side_rails.rail("selection")
        self.assertIs(toolbar.parentWidget(), rail)
        self.assertIs(rail.parentWidget(), panel.canvas.view.parentWidget(), "beside the image canvas")
        self.assertLess(
            toolbar.mapTo(panel, toolbar.rect().topRight()).x(), panel.canvas.view.mapTo(panel, panel.canvas.view.rect().topLeft()).x() + 1, "left of the image"
        )
        for tab in (panel.ribbon.mask_tab, panel.ribbon.roi_tab, panel.ribbon.view_tab):
            self.assertFalse(tab.isAncestorOf(toolbar))
        self.assertIs(panel.tab_tools.cursor_overlay.icon_label.parent(), panel.ribbon.view_tab._display_range_controls)

    def test_cursor_readout_text_goes_to_the_canvas_not_the_button(self) -> None:
        overlay = self.image_panel.tab_tools.cursor_overlay
        overlay.toggle()
        self.image_panel.canvas.cursor_readout.set_text("(3, 4) = 150")
        self.assertEqual(self.image_panel.canvas.cursor_readout.label.text(), "(3, 4) = 150")
        self.assertFalse(self.image_panel.canvas.cursor_readout.label.isHidden())
        self.assertEqual(overlay.icon_label.text(), "")
        overlay.toggle()
        self.assertTrue(self.image_panel.canvas.cursor_readout.label.isHidden())

    def _open_tab(self, name: str) -> None:
        """Click the ribbon tab by its name: the tab order has changed before and will again."""
        ribbon = self.image_panel.ribbon.tool_ribbon
        ribbon._tab_buttons[ribbon._category_names.index(name)].click()

    def test_ribbon_announces_category_changes(self) -> None:
        seen: list[str] = []
        self.image_panel.ribbon_category_changed.connect(seen.append)
        self._open_tab("Mask")
        self.assertEqual(seen, ["Mask"])
        self.assertEqual(self.image_panel.ribbon.current_category(), "Mask")

    # -- histogram -----------------------------------------------------------------

    def _counts_mode(self) -> None:
        self.histogram._show_settings_dialog()
        self.histogram._settings_dialog.axis_mode_combo.setCurrentIndex(1)

    def _all_total(self) -> float:
        _, y = self.histogram._plot._all_pixels_curve.getData()
        return float(np.sum(y))

    def test_histogram_ignores_the_selection_while_the_view_ribbon_is_rolled_up(self) -> None:
        """2026-11-22: the View controls are the View ribbon beside the image (the top ribbon's View tab is gone); "in front of the person" =
        the ribbon is rolled down, whichever tab of the top ribbon is open."""
        self._counts_mode()
        self._open_tab("Mask")
        self.image_panel.side_rails.rail("view").set_expanded(False)
        self.area.set_rectangle(0, 0, 40, 64)
        _pump()
        self.assertEqual(self.image_panel.ribbon.current_category(), "Mask")
        self.assertAlmostEqual(self._all_total(), float(_SHAPE[0] * _SHAPE[1]))
        self.image_panel.side_rails.rail("view").set_expanded(True)  # rolled down again: the Histogram catches up
        _pump()
        self.assertAlmostEqual(self._all_total(), 40.0 * 64.0)

    def test_histogram_narrows_to_the_selection_while_the_view_ribbon_is_rolled_down(self) -> None:
        self._counts_mode()
        self._open_tab("Mask")  # any tab: the View controls are not a tab any more
        self.assertTrue(self.image_panel.view_controls_open())
        self.area.set_rectangle(0, 0, 40, 64)
        _pump()
        self.assertAlmostEqual(self._all_total(), 40.0 * 64.0)
        self.area.invert()
        _pump()
        self.assertAlmostEqual(self._all_total(), 40.0 * 64.0)  # the other half, same size
        self.area.clear()
        _pump()
        self.assertAlmostEqual(self._all_total(), float(_SHAPE[0] * _SHAPE[1]))

    def _region_total(self, curve) -> float:
        _, y = curve.getData()
        return 0.0 if y is None else float(np.sum(y))

    def test_show_everything_keeps_the_whole_frame_and_adds_the_selection_as_a_curve(self) -> None:
        """Icon-row toggle (2026-11-23): not narrowed, the selection is a curve of its own in the selection's colour; no selection, no curve."""
        self._counts_mode()
        plot = self.histogram._plot
        plot._scope_button.click()  # Everything
        self.assertTrue(self.histogram._show_everything)
        self.area.set_rectangle(0, 0, 40, 64)
        _pump()
        self.assertAlmostEqual(self._all_total(), float(_SHAPE[0] * _SHAPE[1]))
        self.assertAlmostEqual(self._region_total(plot._selection_curve), 40.0 * 64.0)
        self.assertEqual(self._region_total(plot._lock_curve), 0.0)
        self.assertTrue(plot._listed["selection"])
        self.assertFalse(plot._listed["lock"])
        self.assertEqual(plot._default_colors["selection"], self.image_panel.selection_style().color("past"))
        self.area.clear()
        _pump()
        self.assertEqual(self._region_total(plot._selection_curve), 0.0)
        self.assertFalse(plot._listed["selection"])
        plot._scope_button.click()  # back to the selection only
        self.area.set_rectangle(0, 0, 40, 64)
        _pump()
        self.assertAlmostEqual(self._all_total(), 40.0 * 64.0)
        self.assertFalse(plot._listed["selection"])

    def test_show_everything_draws_the_lock_and_the_selection_inside_it(self) -> None:
        self._counts_mode()
        plot = self.histogram._plot
        plot._scope_button.click()
        self.area.set_rectangle(0, 0, 60, 64)
        self.area.lock_selection((_SHAPE[0], _SHAPE[1]))
        self.area.set_rectangle(0, 0, 20, 64)
        _pump()
        self.assertAlmostEqual(self._all_total(), float(_SHAPE[0] * _SHAPE[1]))
        self.assertAlmostEqual(self._region_total(plot._lock_curve), 60.0 * 64.0)
        self.assertAlmostEqual(self._region_total(plot._selection_curve), 20.0 * 64.0)
        self.assertTrue(plot._listed["lock"] and plot._listed["selection"])

    def test_selection_does_not_move_the_highlight_range(self) -> None:
        before = self.highlight_range.current_range()
        self.area.set_rectangle(0, 0, 8, 8)  # only flat 150 px inside
        _pump()
        self.assertEqual(self.highlight_range.current_range(), before)

    # -- mask editing -----------------------------------------------------------------

    # (2026-11-15: the Mask tab's Histogram selection and Morphology tools moved into the selection toolbar; the same three rules, through
    # "Select by value", "Selection from mask" + "Modify selection" + "Replace", and the lock.)

    def test_select_by_value_reaches_the_whole_image_without_a_selection_or_lock(self) -> None:
        self.highlight_range.set_range(2000.0, 4000.0)  # both bright blocks
        self.image_panel._selection_tools.value_selector.run_for_mode(AreaSelectionMode.HISTOGRAM, "replace")
        selected = self.area.selected_mask(_SHAPE)
        self.assertTrue(selected[15, 15])
        self.assertTrue(selected[45, 55])

    def test_select_by_value_in_intersect_mode_only_reaches_inside_the_selection(self) -> None:
        self.highlight_range.set_range(2000.0, 4000.0)  # both bright blocks
        self.area.set_rectangle(0, 0, 40, 64)  # left block only
        self.image_panel._selection_tools.value_selector.run_for_mode(AreaSelectionMode.HISTOGRAM, "intersect")
        selected = self.area.selected_mask(_SHAPE)
        self.assertTrue(selected[15, 15])
        self.assertFalse(selected[45, 55])

    def test_growing_a_mask_through_the_selection_tools_leaves_the_mask_outside_the_lock_alone(self) -> None:
        base = np.zeros(_SHAPE, dtype=bool)
        base[10:20, 10:20] = True
        base[40:50, 50:60] = True
        self.mask.set_mask_change(_FRAME, "persistent", base)
        self.area.set_rectangle(0, 0, 40, 64)  # left block only (x0, y0, x1, y1)
        self.image_panel.selection_regions.lock_to_selection()
        editor = self.image_panel.ribbon.mask_tab._selection_editor
        self.assertGreater(editor.from_mask("replace"), 0)
        self.image_panel._selection_tools.modify_menu.radius_spin.setValue(3)
        self.image_panel._selection_tools.modify_menu.apply("dilate")
        self.assertGreater(editor.replace(), 0)
        _, mask, _scope = self.mask.resolve_mask_source(_FRAME)
        self.assertGreater(int(mask[5:25, 5:25].sum()), 100)  # left block grew
        np.testing.assert_array_equal(mask[35:55, 45:65], base[35:55, 45:65])  # right block untouched

    def test_ctrl_m_keys_add_and_subtract_the_selection_and_convert_the_mask(self) -> None:
        """2026-12-21 (maintainer): Ctrl+M adds the selection to the mask, Ctrl+Shift+M takes it out (the selection stays), Ctrl+Alt+M makes the
        mask the selection by the mode button alone: the key's own Alt must not read as "subtract"."""
        from unittest.mock import patch

        from PyQt6.QtCore import Qt as QtCore_Qt

        menu = self.image_panel._interaction._mask_menu
        self.assertEqual(menu.add_action.shortcut().toString(), "Ctrl+M")
        self.assertEqual(menu.subtract_action.shortcut().toString(), "Ctrl+Shift+M")
        self.assertEqual(menu.to_selection_action.shortcut().toString(), "Ctrl+Alt+M")
        self.assertIn(menu.add_action, self.image_panel.actions())

        base = np.zeros(_SHAPE, dtype=bool)
        base[40:50, 50:60] = True
        self.mask.set_mask_change(_FRAME, "persistent", base)
        self.area.set_rectangle(0, 0, 20, 20)  # (x0, y0, x1, y1)
        menu.add_action.trigger()
        _, mask, _scope = self.mask.resolve_mask_source(_FRAME)
        self.assertTrue(mask[5, 5] and mask[45, 55], "added; the old blob stays")
        self.assertTrue(self.area.has_selection(), "the selection stays")
        menu.subtract_action.trigger()
        _, mask, _scope = self.mask.resolve_mask_source(_FRAME)
        self.assertFalse(mask[5, 5])
        self.assertTrue(mask[45, 55])

        self.area.clear()
        with patch(
            "lspr_imaging_app.panels.mask_selection_editor.QGuiApplication.keyboardModifiers",
            return_value=QtCore_Qt.KeyboardModifier.ControlModifier | QtCore_Qt.KeyboardModifier.AltModifier,
        ):
            menu.to_selection_action.trigger()
        self.assertTrue(self.area.has_selection(), "Ctrl+Alt+M selected the mask instead of subtracting it from nothing")

    def test_the_menu_keys_d_ctrl_shift_d_invert_and_lock_do_what_their_entries_do(self) -> None:
        """2026-12-21 (maintainer): D deselects the area only, Ctrl+Shift+D the ROIs only (Ctrl+D both, as before); Ctrl+Shift+I inverts;
        Ctrl+Alt+L locks to the selection, and again unlocks. A key that cannot act says why."""
        keys = self.image_panel._interaction.menu_keys
        self.assertEqual(keys.actions["selection.deselect_area"].shortcut().toString(), "D")
        roi_id = self.roi_toolbox.add_roi(20.0, 20.0)
        selection = self.image_panel._selection
        selection.set_roi_selection({roi_id})
        self.area.set_rectangle(5, 5, 20, 20)

        keys.actions["selection.deselect_area"].trigger()
        self.assertFalse(self.area.has_selection())
        self.assertEqual(set(selection.selected_roi_ids()), {roi_id}, "D leaves the ROIs selected")
        self.area.set_rectangle(5, 5, 20, 20)
        keys.actions["selection.deselect_rois"].trigger()
        self.assertEqual(set(selection.selected_roi_ids()), set())
        self.assertTrue(self.area.has_selection(), "Ctrl+Shift+D leaves the area selection")

        keys.actions["selection.lock_toggle"].trigger()
        self.assertTrue(self.area.has_lock())
        keys.actions["selection.lock_toggle"].trigger()
        self.assertFalse(self.area.has_lock())

        self.area.set_rectangle(5, 5, 20, 20)
        keys.actions["selection.invert"].trigger()
        self.assertTrue(self.area.is_inverted())

        self.area.clear()
        with patch.object(keys, "_notify") as notify:
            keys.actions["selection.deselect_area"].trigger()
        notify.assert_called_once()
        self.assertIn("no area selection", notify.call_args.args[0])

    def test_the_selection_menu_shows_each_entrys_key(self) -> None:
        """2026-12-21: the selection's right-click menu shows the key beside Invert, Deselect, Select ROIs in selection, Lock and Exit tool;
        Lock and Unlock share one key, shown on the one it does now."""
        from PyQt6.QtCore import QPointF

        self.area.set_rectangle(5, 5, 20, 20)
        scene = self.image_panel.canvas.plot.vb.mapViewToScene(QPointF(10.5, 10.5))
        entries = [("Select ROIs in selection", True), ("Lock", True), ("Unlock", False), ("Exit tool", True)]
        with patch("lspr_imaging_app.panels.image.interaction.show_tool_context_menu", return_value=None) as menu:
            self.image_panel._interaction._context_menu(entries, scene)
        keys = menu.call_args.kwargs["keys"]
        for label, binding_id in (
            ("Invert selection", "selection.invert"), ("Deselect", "selection.deselect_area"), ("Select ROIs in selection", "selection.select_rois_inside"),
            ("Lock", "selection.lock_toggle"), ("Exit tool", "tools.cancel"),
        ):
            self.assertEqual(keys.get(label), binding_id, label)
        self.assertNotIn("Unlock", keys, "no lock yet: the key locks")

    # -- ROI --------------------------------------------------------------------------

    def test_roi_cannot_be_dragged_outside_the_selection(self) -> None:
        roi_id = self.roi_toolbox.add_roi(20.0, 20.0)
        self.area.set_rectangle(0, 0, 40, 64)
        self.image_panel._on_drag(roi_id, 60.0, 20.0)  # outside
        self.assertAlmostEqual(self.roi_toolbox.roi_by_id(roi_id).center_x, 20.0)
        self.image_panel._on_drag(roi_id, 30.0, 25.0)  # inside
        self.assertAlmostEqual(self.roi_toolbox.roi_by_id(roi_id).center_x, 30.0)

    def test_select_rois_in_selection_takes_the_ones_inside_or_partly_inside(self) -> None:
        """Maintainer (2026-11-15): the selection tools' right-click "Select ROIs in selection" - ROIs inside or partly
        inside. Selection = cols 0..39; ROIs of diameter 20 at x 20 (inside), 45 (reaches x 35: partly), 70 (outside)."""
        inside = self.roi_toolbox.add_roi(20.0, 20.0)
        partly = self.roi_toolbox.add_roi(45.0, 20.0)
        outside = self.roi_toolbox.add_roi(70.0, 50.0)
        self.area.set_rectangle(0, 0, 40, 64)
        selection = self.image_panel._selection
        selection.set_roi_selection({outside})
        self.image_panel._interaction.select_rois_in_selection()
        self.assertEqual(set(selection.selected_roi_ids()), {inside, partly}, "replaces the ROI selection")
        self.area.invert()  # an inverted selection: the ROIs touching the outside
        self.image_panel._interaction.select_rois_in_selection()
        self.assertEqual(set(selection.selected_roi_ids()), {partly, outside})

    def test_rois_touching_is_an_exact_disc_square_overlap(self) -> None:
        # stored in pixel-index coordinates: (30, 30) is drawn on the canvas at (30.5, 30.5), the middle of cell (30, 30) (`overlay_geometry.CELL_OFFSET`)
        roi_id = self.roi_toolbox.add_roi(30.0, 30.0)  # radius 10, centred on the canvas at (30.5, 30.5)
        queries = self.image_panel._roi_queries
        mask = np.zeros(_SHAPE, dtype=bool)
        mask[30, 41] = True  # square x 41..42: nearest point 10.5 px away - outside the disc
        self.assertEqual(queries.rois_touching(mask), set())
        mask[30, 40] = True  # square x 40..41: nearest point 9.5 px away - overlaps
        self.assertEqual(queries.rois_touching(mask), {roi_id})
        self.assertEqual(queries.rois_touching(np.zeros(_SHAPE, dtype=bool)), set())

    def test_the_selection_toolbar_is_as_narrow_as_its_icons(self) -> None:
        """Maintainer (2026-11-15): "as narrow as possible" - the icons had ~5 px to the left edge."""
        toolbar = self._toolbar()
        button = toolbar.tool_button(AreaSelectionMode.RECTANGLE)
        self.assertEqual(toolbar.width(), button.width())
        self.assertEqual(button.width(), button.iconSize().width() + 4, "2 px each side of the icon")
        self.assertEqual(button.x(), 0)
        # "not symmetric": pyqtgraph's 9 px layout margin no longer sits between the icons and the image.
        self.assertLessEqual(self.image_panel.canvas.plot.vb.sceneBoundingRect().left(), 2.0)

    def test_in_selection_gate_used_by_add_roi(self) -> None:
        self.area.set_rectangle(0, 0, 40, 64)
        self.assertFalse(self.image_panel._in_selection(60.0, 20.0))
        self.assertTrue(self.image_panel._in_selection(20.0, 20.0))
        self.area.clear()
        self.assertTrue(self.image_panel._in_selection(60.0, 20.0))


if __name__ == "__main__":
    unittest.main()

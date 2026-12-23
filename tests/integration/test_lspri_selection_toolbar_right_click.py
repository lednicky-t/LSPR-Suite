"""Every menu of the selection toolbar opens on a right-click of its button (2026-12-20, maintainer: the tools' numbers already did, View / Layers /
the mode picker / Modify selection opened only on a left click, so the toolbar had two gestures for the same thing).

Pins: a right-click on View, Layers, the mode button and Modify selection opens that button's menu (a left click still does, the older tests
`.click()` them); Modify with no selection stays shut, as its left click does; a right-click never arms a tool, changes the active layer or the
selection (it opens a menu and does nothing else); the buttons without a menu (Rectangle, Lasso, Lock) open nothing; the tools' numbers
(wand, Draw, the select-by-value tools) still open on a right-click.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

from PyQt6 import QtWidgets
from PyQt6.QtCore import QPoint
from PyQt6.QtGui import QContextMenuEvent

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.dataset import DatasetModule
    from lspr_imaging_app.dataset.model import ImageDataset, ImageKey, ImageRecord
    from lspr_imaging_app.image_tools import ActiveToolModule, BackgroundModule, ChromaticModule, GeometryModule, MaskModule, MaskScopeModule
    from lspr_imaging_app.panels.image import ImagePanel
    from lspr_imaging_app.panels.image.layers import IMAGE, ROI
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.selection import AreaSelectionMode, AreaSelectionModule, HighlightRangeModule, ReferenceFrameModule, SelectionModule
    from lspr_imaging_app.selection.area_selection_module import REPLACE
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

_SHAPE = (64, 80)


def _pump(seconds: float = 0.1) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _APP.processEvents()
        time.sleep(0.01)


def _pump_until(condition, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        _APP.processEvents()
        time.sleep(0.01)


def _right_click(button: QtWidgets.QWidget) -> None:
    """What the window system sends for a right-click on `button`: a context-menu event from the mouse."""
    here = QPoint(button.width() // 2, button.height() // 2)
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, here, button.mapToGlobal(here))
    QtWidgets.QApplication.sendEvent(button, event)


class SelectionToolbarRightClickTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(self._tmp.name)
        path = root / "c0_w500.tif"
        tifffile.imwrite(str(path), np.full(_SHAPE, 150.0, dtype=np.float32))
        dataset = ImageDataset(folder=root, records=[ImageRecord(key=ImageKey(wavelength_nm=500.0, spectral_cube_index=0), path=path)], source_format="image_stack")
        self.dataset = DatasetModule()
        self.area = AreaSelectionModule()
        self.active_tool = ActiveToolModule()
        self.panel = ImagePanel(
            self.dataset, GeometryModule(), MaskModule(), ChromaticModule(), BackgroundModule(), RoiToolbox(),
            SelectionModule(), self.active_tool, ReferenceFrameModule(), HighlightRangeModule(),
            mask_scope=MaskScopeModule(), area_selection=self.area,
        )
        self.panel.resize(900, 600)
        self.panel.show()
        self.dataset.load_dataset(dataset)
        _pump_until(lambda: self.panel.canvas.area_tool._image_shape is not None)
        _pump()
        self.toolbar = self.panel._selection_tools.toolbar
        self.layers_button = self.panel._selection_tools.layers_button
        self.layers = self.panel.layers

    def tearDown(self) -> None:
        self.panel._renderer.stop()
        self.panel.close()
        self._tmp.cleanup()

    def _select_something(self) -> None:
        region = np.zeros(_SHAPE, dtype=bool)
        region[20:40, 30:50] = True
        self.area.combine_region(region, REPLACE)

    def _menus(self) -> list[QtWidgets.QMenu]:
        """Every pop-up the toolbar owns, to ask that none is open."""
        return [menu for menu in self.toolbar.findChildren(QtWidgets.QMenu)] + [self.layers_button.menu]

    def _close_all(self) -> None:
        for menu in self._menus():
            menu.close()

    # -- the four menus that opened only on a left click --------------------------------------------------------

    def test_a_right_click_on_the_view_eye_opens_its_pop_up(self) -> None:
        self.assertFalse(self.toolbar.view_menu.isVisible())
        _right_click(self.toolbar.view_button)
        self.assertTrue(self.toolbar.view_menu.isVisible())
        self.toolbar.view_menu.close()

    def test_a_right_click_on_the_layers_button_opens_its_pop_up(self) -> None:
        self.assertFalse(self.layers_button.menu.isVisible())
        _right_click(self.layers_button)
        self.assertTrue(self.layers_button.menu.isVisible())
        self.layers_button.menu.close()

    def test_a_right_click_on_the_mode_button_opens_the_four_modes(self) -> None:
        self.assertFalse(self.toolbar.mode_menu.isVisible())
        _right_click(self.toolbar.mode_button)
        self.assertTrue(self.toolbar.mode_menu.isVisible())
        self.toolbar.mode_menu.close()

    def test_a_right_click_on_modify_selection_opens_its_menu_when_there_is_a_selection(self) -> None:
        self._select_something()
        self.assertTrue(self.toolbar.modify_button.isEnabled())
        _right_click(self.toolbar.modify_button)
        self.assertTrue(self.toolbar._modify_menu.isVisible())
        self.toolbar._modify_menu.close()

    def test_modify_selection_stays_shut_without_a_selection_as_it_does_for_a_left_click(self) -> None:
        self.assertFalse(self.toolbar.modify_button.isEnabled())
        _right_click(self.toolbar.modify_button)
        self.assertFalse(self.toolbar._modify_menu.isVisible())

    def test_the_left_click_still_opens_the_four_menus(self) -> None:
        self._select_something()
        for button, menu in (
            (self.toolbar.view_button, self.toolbar.view_menu),
            (self.layers_button, self.layers_button.menu),
            (self.toolbar.mode_button, self.toolbar.mode_menu),
            (self.toolbar.modify_button, self.toolbar._modify_menu),
        ):
            button.click()
            self.assertTrue(menu.isVisible(), button.toolTip()[:30])
            menu.close()

    # -- a right-click opens a menu and does nothing else --------------------------------------------------------

    def test_a_right_click_arms_no_tool_and_changes_no_layer_mode_or_selection(self) -> None:
        self._select_something()
        before_tool = self.active_tool.active()
        before_layer = self.layers.active()
        before_mode = self.area.combine_mode()
        before_selection = self.area.selected_mask(_SHAPE).copy()
        for button in (self.toolbar.view_button, self.layers_button, self.toolbar.mode_button, self.toolbar.modify_button):
            _right_click(button)
            self._close_all()
        self.assertEqual(self.active_tool.active(), before_tool)
        self.assertEqual(self.layers.active(), before_layer)
        self.assertEqual(self.area.combine_mode(), before_mode)
        np.testing.assert_array_equal(self.area.selected_mask(_SHAPE), before_selection)
        self.assertEqual(self.layers.active(), IMAGE)
        self.assertTrue(self.layers.is_visible(IMAGE) and self.layers.is_visible(ROI))

    def test_a_right_click_on_a_tool_button_opens_no_menu_and_arms_nothing_when_the_tool_has_no_numbers(self) -> None:
        before = self.active_tool.active()
        for button in (self.toolbar.tool_button(AreaSelectionMode.RECTANGLE), self.toolbar.tool_button(AreaSelectionMode.LASSO), self.toolbar.lock_button):
            _right_click(button)
            self.assertFalse(any(menu.isVisible() for menu in self._menus()), button.toolTip()[:30])
        self.assertEqual(self.active_tool.active(), before)
        self.assertFalse(self.toolbar.tool_button(AreaSelectionMode.RECTANGLE).isChecked())

    # -- the tools' numbers, as before -----------------------------------------------------------------------------

    def test_the_numbers_of_the_wand_and_the_select_by_value_tools_still_open_on_a_right_click(self) -> None:
        _right_click(self.toolbar.tool_button(AreaSelectionMode.WAND))
        self.assertTrue(self.toolbar.wand_menu.isVisible())
        self.toolbar.wand_menu.close()
        value_menu = self.toolbar.value_menu
        if value_menu is not None:
            for mode in (AreaSelectionMode.THRESHOLD, AreaSelectionMode.CONTRAST):
                _right_click(self.toolbar.tool_button(mode))
                self.assertTrue(value_menu.isVisible(), mode)
                value_menu.close()


if __name__ == "__main__":
    unittest.main()

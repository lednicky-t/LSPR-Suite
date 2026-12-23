"""Export image with overlays (2026-12-19, `panels/image/image_figure_export.py`): the Image canvas's right-click menus offer it, and the figure is the
overlay as drawn, never a kept picture of it.

Real classes on the offscreen platform. These are assertions on numbers (menu entries, pixel differences, file contents), not a look at a picture.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QImage
    from PyQt6.QtWidgets import QApplication, QMenu, QWidget

    from lspr_imaging_app.dataset import DatasetModule
    from lspr_imaging_app.image_tools import (
        ActiveToolModule, BackgroundModule, ChromaticModule, GeometryModule, MaskModule, MaskScopeModule,
    )
    from lspr_imaging_app.panels.image import ImagePanel
    from lspr_imaging_app.panels.image import roi_context_menu as menu_module
    from lspr_imaging_app.panels.image.roi_context_menu import EXPORT_IMAGE, EXPORT_IMAGE_TEXT, RoiMenuChoice
    from lspr_imaging_app.panels.plot_export_button import PlotExportButton
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.roi.overlay_geometry import CELL_OFFSET
    from lspr_imaging_app.selection import HighlightRangeModule, ReferenceFrameModule, SelectionModule
    from lspr_imaging_app.undo import undo_manager
    from tests.integration.test_lspri_rewrite_image_panel import _pump, _write_dataset
    from tests.integration.test_lspri_rewrite_overlay_layer_cache import _Case as _OverlayCase
except ImportError as error:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(error)
    raise

_APP = QApplication.instance() or QApplication([])
_TOOL_MENU = "lspr_imaging_app.panels.image.interaction.show_tool_context_menu"
_ROI_MENU = "lspr_imaging_app.panels.image.interaction.show_roi_context_menu"


class _Click:
    def __init__(self, scene_pos: QPointF, button: Qt.MouseButton) -> None:
        self._pos, self._button = scene_pos, button

    def scenePos(self) -> QPointF:  # noqa: N802
        return self._pos

    def button(self) -> Qt.MouseButton:
        return self._button

    def modifiers(self) -> Qt.KeyboardModifier:
        return Qt.KeyboardModifier.NoModifier


def _pixels(path: Path) -> np.ndarray:
    image = QImage(str(path)).convertToFormat(QImage.Format.Format_RGBA8888)
    pointer = image.constBits()
    pointer.setsize(image.sizeInBytes())
    return np.frombuffer(pointer, dtype=np.uint8).reshape(image.height(), image.width(), 4).copy()


class RoiMenuEntryTest(unittest.TestCase):
    """The ROIs tab's menu, built for real and inspected without being shown."""

    def _build(self, **kwargs):
        built: list = []

        class Recording(QMenu):
            def exec(self, *_args):  # noqa: A003 - Qt's name
                built.append(self)
                return None

        parent = QWidget()
        with mock.patch.object(menu_module, "QMenu", Recording):
            menu_module.show_roi_context_menu(parent, selected_count=1, groups=[], any_selected_grouped=False, can_add=True, **kwargs)
        return built[0], parent

    def test_the_export_is_the_last_entry_and_wears_the_export_icon(self) -> None:
        menu, _parent = self._build(can_export_image=True, can_remove_cube_edit=True)
        entries = [a for a in menu.actions() if not a.isSeparator()]
        self.assertEqual(entries[-1].text(), f"{EXPORT_IMAGE_TEXT}\tCtrl+E", "with its key (2026-12-21)")
        self.assertFalse(entries[-1].icon().isNull())
        self.assertFalse(menu.actions()[-2].isSeparator() and menu.actions()[-3].isSeparator(), "no double separator above it")
        self.assertTrue(menu.actions()[-2].isSeparator() or entries[-2] is menu.actions()[-2])

    def test_without_an_image_the_entry_is_left_out(self) -> None:
        menu, _parent = self._build(can_export_image=False)
        self.assertNotIn(EXPORT_IMAGE_TEXT, [a.text().split("\t")[0] for a in menu.actions()])
        menu, _parent = self._build()  # (the parent is kept: it owns the menu)
        self.assertNotIn(EXPORT_IMAGE_TEXT, [a.text().split("\t")[0] for a in menu.actions()], "the default is left out too")

    def test_picking_it_returns_its_own_choice(self) -> None:
        class Picking(QMenu):
            def exec(self, *_args):  # noqa: A003 - Qt's name
                return next(a for a in self.actions() if a.text().split("\t")[0] == EXPORT_IMAGE_TEXT)

        with mock.patch.object(menu_module, "QMenu", Picking):
            choice = menu_module.show_roi_context_menu(
                QWidget(), selected_count=0, groups=[], any_selected_grouped=False, can_add=True, can_export_image=True
            )
        self.assertEqual(choice, RoiMenuChoice(EXPORT_IMAGE))


class PlainOverlayExportTest(_OverlayCase):
    """A figure is made from the overlay's items, not from the picture the layer cache keeps for the screen."""

    def _export(self, scoped: bool, path: Path) -> np.ndarray:
        layers = self.overlay.layers
        button = PlotExportButton(
            "image", lambda: self.plot.getPlotItem(), None, self.plot, figure_scope=layers.drawn_plainly if scoped else None
        )
        button.hide()
        button.save_figure(path)
        return _pixels(path)

    def _warm_and_hit(self, state: int) -> None:
        """Keep the pictures of five states, then show ``state`` from its picture, so the items still hold the last state drawn (not ``state``)."""
        for _round in range(2):
            for s in range(5):
                self.show_state(s)
                self.paint()
        self.assertTrue(self.show_state(state), "a cache hit: the items are not redrawn")
        self.assertNotEqual(self.overlay.layers.items_state, ("state", state), "the items hold an earlier state")

    def test_the_figure_shows_the_state_on_screen_and_is_the_same_as_painting_without_the_cache(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            self.overlay.layers.enabled = False
            self.overlay.layers.invalidate()
            self.draw(2)
            direct = self._export(False, Path(folder) / "direct.png")
            self.overlay.layers.enabled = True
            self._warm_and_hit(2)
            scoped = self._export(True, Path(folder) / "scoped.png")
            self.assertEqual(direct.shape, scoped.shape)
            self.assertEqual(int(np.abs(direct.astype(np.int16) - scoped.astype(np.int16)).max()), 0)
            self.assertEqual(self.overlay.layers.items_state, ("state", 2), "the items were brought up to the state on screen")

    def test_without_the_scope_the_kept_picture_would_be_wrong(self) -> None:
        """What the scope is for: the same export with no scope differs from the plain one (a picture in screen pixels, placed in a 2x figure)."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            self.overlay.layers.enabled = False
            self.overlay.layers.invalidate()
            self.draw(2)
            direct = self._export(False, Path(folder) / "direct.png")
            self.overlay.layers.enabled = True
            self._warm_and_hit(2)
            self.draw(2)  # (the items right, so the only difference is the kept picture)
            self.overlay.layers.mark_drawn(("state", 2))
            unscoped = self._export(False, Path(folder) / "unscoped.png")
            self.assertGreater(int(np.abs(direct.astype(np.int16) - unscoped.astype(np.int16)).max()), 0)

    def test_the_cache_is_switched_back_on_and_keeps_its_pictures(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            self._warm_and_hit(3)
            kept = self.overlay.layers.cached_states
            self._export(True, Path(folder) / "figure.png")
            self.assertEqual(self.overlay.layers.cached_states, kept)
            self.assertTrue(all(effect.isEnabled() for effect in self.overlay.layers._effects))


class _PanelCase(unittest.TestCase):
    """An Image panel with a small dataset and two ROIs, shown offscreen."""

    def setUp(self) -> None:
        undo_manager.clear()
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dataset = DatasetModule()
        self.roi_toolbox = RoiToolbox()
        self.selection = SelectionModule()
        self.panel = ImagePanel(
            self.dataset, GeometryModule(), MaskModule(), ChromaticModule(), BackgroundModule(), self.roi_toolbox,
            self.selection, ActiveToolModule(), ReferenceFrameModule(), HighlightRangeModule(), mask_scope=MaskScopeModule(),
        )
        self.panel.resize(900, 700)
        self.panel.show()
        self.dataset.load_dataset(_write_dataset(Path(self._tmp.name)))
        _pump()
        self.panel.canvas.plot.vb.setRange(xRange=(0.0, 80.0), yRange=(0.0, 64.0), padding=0.0)
        for x, y in ((20.0, 20.0), (40.0, 30.0)):
            self.roi_toolbox.add_roi(x, y, sample_diameter_px=10.0)
        _pump(0.2)

    def tearDown(self) -> None:
        self.panel._renderer.stop()
        self.panel.close()
        self._tmp.cleanup()
        undo_manager.clear()

    def scene(self, x: float, y: float) -> QPointF:
        return self.panel.canvas.plot.vb.mapViewToScene(QPointF(x + CELL_OFFSET, y + CELL_OFFSET))

    def right_click(self, x: float = 30.0, y: float = 30.0) -> None:
        self.panel._on_scene_clicked(_Click(self.scene(x, y), Qt.MouseButton.RightButton))



class ImagePanelExportTest(_PanelCase):
    def test_a_right_click_on_another_tab_opens_a_menu_with_the_export_that_runs_the_dialog(self) -> None:
        self.panel.ribbon.tool_ribbon.set_category("Background")
        with mock.patch(_TOOL_MENU, return_value=EXPORT_IMAGE_TEXT) as menu, mock.patch.object(PlotExportButton, "_ask_save_figure") as ask:
            self.right_click()
        menu.assert_called_once()
        self.assertIn(EXPORT_IMAGE_TEXT, [label for label, _on in menu.call_args.args[1]])
        ask.assert_called_once()

    def test_the_rois_tab_menu_offers_it_and_runs_it(self) -> None:
        self.panel.ribbon.tool_ribbon.set_category("ROIs")
        with mock.patch(_ROI_MENU, return_value=RoiMenuChoice(EXPORT_IMAGE)) as menu, mock.patch.object(PlotExportButton, "_ask_save_figure") as ask:
            self.right_click()
        self.assertTrue(menu.call_args.kwargs["can_export_image"])
        ask.assert_called_once()

    def test_a_click_off_the_image_offers_nothing(self) -> None:
        self.panel.ribbon.tool_ribbon.set_category("Background")
        with mock.patch(_TOOL_MENU) as menu:
            self.right_click(500.0, 500.0)
        menu.assert_not_called()

    def test_the_figure_is_written_as_png_and_as_a_layered_svg(self) -> None:
        folder = Path(self._tmp.name)
        png = self.panel.image_export.save_figure(folder / "image.png")
        self.assertTrue(png.is_file() and png.stat().st_size > 0)
        svg = self.panel.image_export.save_figure(folder / "image.svg")
        root = ET.parse(svg).getroot()
        labels = {el.get("{http://www.inkscape.org/namespaces/inkscape}label") for el in root.iter() if el.tag.endswith("}g")}
        self.assertIn("Image", labels)
        self.assertIn("ROIs", labels)
        self.assertIn("Sample ROIs", labels)

    def test_every_export_of_the_image_plot_is_the_picture_painted_without_the_cache(self) -> None:
        """2026-12-21: the signal map's Export pasted the overlay's kept screen picture into the 2x figure (ROIs shifted, at the wrong scale)."""
        folder = Path(self._tmp.name)
        layers = self.panel.canvas.roi_overlay.layers
        other = self.panel.image_figure.export_button("signal_map", self.panel, lambda: None)
        other.hide()
        for _ in range(20):  # until the overlay at rest is shown from a kept picture (the state in which the bug shows)
            _pump(0.1)
            self.panel.grab()
            if layers.cached_states:
                break
        self.assertGreater(layers.cached_states, 0, "the overlay is cached, or this test proves nothing")
        exported = [_pixels(button.save_figure(folder / f"{i}.png")) for i, button in enumerate((self.panel.image_export, other))]
        bare = PlotExportButton("bare", lambda: self.panel.canvas.plot, None, self.panel)
        bare.hide()
        wrong = _pixels(bare.save_figure(folder / "bare.png"))
        for effect in layers._effects:
            effect.setEnabled(False)
        plain = _pixels(bare.save_figure(folder / "plain.png"))
        for pixels in exported:
            np.testing.assert_array_equal(pixels, plain)
        self.assertGreater(int(np.abs(wrong.astype(np.int16) - plain.astype(np.int16)).max()), 0, "the bug this guards against")


class FrameOnlyExportTest(_PanelCase):
    """Image frame only (2026-12-22): the whole image at every zoom, no axes, no empty space; one remembered setting for every Image export."""

    def zoom_in(self) -> tuple[list[float], list[float]]:
        self.panel.canvas.plot.vb.setRange(xRange=(10.0, 30.0), yRange=(10.0, 26.0), padding=0.0)
        _pump(0.1)
        return [list(r) for r in self.panel.canvas.plot.vb.viewRange()]

    def test_the_png_is_the_whole_image_and_the_view_is_put_back(self) -> None:
        folder = Path(self._tmp.name)
        before = self.zoom_in()
        whole_plot = _pixels(self.panel.image_export.save_figure(folder / "plot.png"))
        self.panel.image_figure.set_frame_only(True)
        frame = _pixels(self.panel.image_export.save_figure(folder / "frame.png"))
        height, width = frame.shape[:2]
        self.assertAlmostEqual(width / height, 80 / 64, delta=0.03, msg="the image's own shape (80 x 64 px), not the plot's")
        self.assertNotEqual(frame.shape, whole_plot.shape)
        np.testing.assert_allclose(self.panel.canvas.plot.vb.viewRange(), before, atol=1e-9, err_msg="the zoom is put back")
        self.assertGreater(len(np.unique(frame[:, :, 0])), 20, "the noisy image fills the picture")

    def test_the_svg_has_the_frames_size(self) -> None:
        self.zoom_in()
        self.panel.image_figure.set_frame_only(True)
        svg = self.panel.image_export.save_figure(Path(self._tmp.name) / "frame.svg")
        root = ET.parse(svg).getroot()
        self.assertAlmostEqual(float(root.get("width")) / float(root.get("height")), 80 / 64, delta=0.05)
        labels = {el.get("{http://www.inkscape.org/namespaces/inkscape}label") for el in root.iter() if el.tag.endswith("}g")}
        self.assertNotIn("Left axis", labels)

    def test_the_scale_bar_is_placed_inside_the_image_for_the_export_only(self) -> None:
        self.zoom_in()
        bar = self.panel.canvas.scale_bar_item
        with self.panel.image_figure.frame_area() as area:
            if bar.isVisible():
                self.assertTrue(area.adjusted(-1, -1, 1, 1).contains(bar.sceneBoundingRect()))
        self.assertFalse(bar._frame_only)

    def test_one_setting_for_every_button_and_it_is_remembered(self) -> None:
        from lspr_imaging_app.panels.ui_state import UiStateStore

        other = self.panel.image_figure.export_button("signal_map", self.panel, lambda: None)
        other.hide()
        saved: list[dict] = []
        store = UiStateStore({"image/export_frame_only": True}, on_changed=saved.append)
        self.panel.image_figure.bind_ui_state(store)
        self.assertTrue(self.panel.image_export.frame_only() and other.frame_only())
        other.frame_only_action.trigger()  # the user switches it off in one menu
        self.assertFalse(self.panel.image_figure.frame_only())
        self.assertFalse(self.panel.image_export.frame_only_action.isChecked())
        store.flush()
        self.assertIs(saved[-1]["image/export_frame_only"], False)

    def test_the_right_click_menus_show_the_switch_and_flip_it(self) -> None:
        from lspr_imaging_app.panels.image.roi_context_menu import FRAME_ONLY, FRAME_ONLY_TEXT

        self.panel.ribbon.tool_ribbon.set_category("Background")
        with mock.patch(_TOOL_MENU, return_value=FRAME_ONLY_TEXT) as menu, mock.patch.object(PlotExportButton, "_ask_save_figure") as ask:
            self.right_click()
        self.assertIn(FRAME_ONLY_TEXT, [label for label, _on in menu.call_args.args[1]])
        self.assertEqual(menu.call_args.kwargs["checked"], {FRAME_ONLY_TEXT: False})
        ask.assert_not_called()
        self.assertTrue(self.panel.image_figure.frame_only())
        self.panel.ribbon.tool_ribbon.set_category("ROIs")
        with mock.patch(_ROI_MENU, return_value=RoiMenuChoice(FRAME_ONLY)) as menu:
            self.right_click()
        self.assertTrue(menu.call_args.kwargs["frame_only"])
        self.assertFalse(self.panel.image_figure.frame_only())


class OneFigureDefinitionTest(unittest.TestCase):
    def test_no_export_button_of_the_image_plot_is_made_by_hand(self) -> None:
        package = APP_SRC / "lspr_imaging_app"
        files = [package / "app_rewrite.py", *(p for p in (package / "panels" / "image").rglob("*.py") if p.name != "image_figure_export.py")]
        made_by_hand = [p.name for p in files if "PlotExportButton(" in p.read_text(encoding="utf-8")]
        self.assertEqual(made_by_hand, [], "use ImagePanel.image_figure.export_button(...)")


if __name__ == "__main__":
    unittest.main()

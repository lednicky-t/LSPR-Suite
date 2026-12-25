"""Tests for the LSPRimaging Evaluation rewrite's Image panel.

**Only runs on the `apps/LSPRi/eva` submodule's `rewrite` branch** - see
`tests/unit/test_lspri_rewrite_analysis_core.py`'s docstring for why.

A real `QApplication` built in-process, never `.exec()`; real widgets; real
TIFF files; driven entirely by direct method and signal calls rather than
screen coordinates - the same pattern
`tests/integration/test_lspri_preferences_dialog.py` established and that
AGENTS.md's "prefer widgets that are directly callable" rule exists to make
possible.

The property most worth pinning here is the one-way flow: a gesture becomes
a *command* on a module, the module emits, and the panel redraws because of
that. It is what makes undo work with no undo code in the panel, and it is
easy to break by "just" mutating state directly in a handler.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PyQt6 import QtWidgets
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtTest import QTest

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
    from lspr_imaging_app.panels.image import ImagePanel
    from lspr_imaging_app.panels.image.render import RenderRequest, RenderResult
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.roi.overlay_geometry import CELL_OFFSET
    from lspr_imaging_app.selection import HighlightRangeModule, ReferenceFrameModule, SelectionModule
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

def _destroy(panel) -> None:
    """Destroy a test's panel now, in order (`tests/_qt_cleanup.destroy_panel` says why)."""
    destroy_panel(_APP, panel)

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

_CIRCLE_POINTS = 48  # must match panel._CIRCLE_POINTS


def _pump(seconds: float = 0.5) -> None:
    """Let the coalescing redraw timer fire and the render thread's result
    reach the GUI thread. The panel deliberately renders off-thread, so a
    test cannot assert on the image without giving that a chance to land."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _APP.processEvents()
        time.sleep(0.01)


def _pump_until(condition, seconds: float = 20.0) -> bool:
    """Like `_pump`, but returns True as soon as *condition* holds and False after *seconds*. For
    what the render thread has to deliver: a fixed pause is long enough on a quiet machine and came
    up short on a loaded CI runner (2026-10-18: `levels` was still None half a second after the load)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _APP.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


def _write_dataset(root: Path) -> ImageDataset:
    records = []
    rng = np.random.default_rng(3)
    for cube in (0, 1):
        for wavelength in (500.0, 550.0, 600.0):
            if cube == 1 and wavelength == 550.0:
                continue  # cube 1 is short a wavelength, on purpose
            path = root / f"c{cube}_w{int(wavelength)}.tif"
            frame = rng.uniform(100.0, 200.0, size=(64, 80)).astype(np.float32)
            frame[28:33, 38:43] += 4000.0
            tifffile.imwrite(str(path), frame)
            records.append(
                ImageRecord(key=ImageKey(wavelength_nm=wavelength, spectral_cube_index=cube), path=path)
            )
    return ImageDataset(folder=root, records=records, source_format="image_stack")


class RewriteImagePanelTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.dataset_model = _write_dataset(self.root)

        self.dataset = DatasetModule()
        self.geometry = GeometryModule()
        self.mask = MaskModule()
        self.chromatic = ChromaticModule()
        self.background = BackgroundModule()
        self.roi_toolbox = RoiToolbox()
        self.selection = SelectionModule()
        self.reference_frame = ReferenceFrameModule()
        self.highlight_range = HighlightRangeModule()
        self.mask_scope = MaskScopeModule()
        self.panel = ImagePanel(
            self.dataset, self.geometry, self.mask, self.chromatic,
            self.background, self.roi_toolbox, self.selection, ActiveToolModule(),
            self.reference_frame, self.highlight_range,
            mask_scope=self.mask_scope,
        )

    def tearDown(self) -> None:
        self.panel._renderer.stop()
        _destroy(self.panel)
        self._tmp.cleanup()

    def _ribbon_page(self, name: str):
        """The ribbon page of the tab called `name` (by name: the tab order has changed before and will again)."""
        ribbon = self.panel.ribbon.tool_ribbon
        return ribbon._stack.widget(ribbon._category_names.index(name))

    def _load(self) -> None:
        self.dataset.load_dataset(self.dataset_model)
        # The first picture is drawn once the render thread has delivered it: wait for that, not for a
        # fixed time. The image and its levels are set in the same `setImage` call.
        _pump_until(lambda: self.panel.canvas.image_item.image is not None and self.panel.canvas.image_item.levels is not None)
        _pump()

    # -- Background tab -----------------------------------------------------

    def test_background_tab_edits_reach_the_module_and_back(self) -> None:
        tab = self.panel.ribbon.background_tab
        tab._sigma_spin.setValue(30)
        tab._apply_button.setChecked(True)
        settings = self.background.settings()
        self.assertEqual(settings.flatten_background_sigma_px, 30.0)
        self.assertTrue(settings.flatten_background_enabled)
        # An external change (session restore) updates the controls without pushing back.
        self.background.restore_settings(replace(settings, flatten_background_sigma_px=60.0, flatten_background_enabled=False))
        self.assertEqual(tab._sigma_spin.value(), 60)
        self.assertFalse(tab._apply_button.isChecked())

    def test_info_icon_follows_the_open_ribbon_tab(self) -> None:
        ribbon = self.panel.ribbon.tool_ribbon
        ribbon.set_category("Background")
        self.assertIn("Time:", self.panel.ribbon.tool_info.toolTip())
        ribbon.set_category("ROIs")
        self.assertNotIn("Time:", self.panel.ribbon.tool_info.toolTip())
        ribbon.set_category("Corrections")
        self.assertIn("Chromatic", self.panel.ribbon.tool_info.toolTip())
        self.assertFalse(hasattr(self.panel.ribbon.background_tab, "_info_button"))

    def test_lowering_sigma_lowers_the_binning_to_match(self) -> None:
        tab = self.panel.ribbon.background_tab
        self.assertEqual(self.background.settings().flatten_background_binning, 8)
        tab._sigma_spin.setValue(24)  # 24 / 6 = 4
        self.assertEqual(self.background.settings().flatten_background_binning, 4)
        self.assertEqual(tab._binning_combo.currentData(), 4)
        tab._binning_combo.setCurrentIndex(tab._binning_combo.findData(8))  # user asks for too much
        self.assertEqual(self.background.settings().flatten_background_binning, 4)
        tab._sigma_spin.setValue(48)  # raising sigma never raises the binning by itself
        self.assertEqual(self.background.settings().flatten_background_binning, 4)

    def test_background_tab_turns_green_while_applied(self) -> None:
        self.background.set_flatten_background_settings(
            enabled=True, sigma_px=48.0, binning=2, exclude_area_rois=True,
            exclude_mask=False, exclusion_dilation_px=0,
        )
        self.assertIn("Background", self.panel.ribbon.tool_ribbon._applied)

    def test_show_background_renders_the_estimate_not_the_data(self) -> None:
        self._load()
        data = np.array(self.panel.canvas.image_item.image, copy=True)
        self.panel.ribbon.background_tab._show_button.click()
        _pump()
        shown = np.asarray(self.panel.canvas.image_item.image)
        self.assertEqual(shown.shape, data.shape)
        # The 4000-count bright spot is smoothed away in the estimate (sigma 48 px).
        self.assertLess(float(shown.max()), 1000.0)
        self.assertGreater(float(data.max()), 3000.0)
        # The Histogram/cursor keep describing the real frame.
        self.assertGreater(float(self.panel._current_display_image.max()), 3000.0)
        self.panel.ribbon.background_tab._show_button.click()
        _pump()
        self.assertGreater(float(np.asarray(self.panel.canvas.image_item.image).max()), 3000.0)

    # -- highlight tint (decided from the frame's min / max before any mask is built) -------

    def test_highlight_tint_is_hidden_when_the_range_covers_everything_or_nothing_and_shown_when_it_splits_the_image(self) -> None:
        self._load()
        self.assertIsNotNone(self.panel._last_data_range)
        low, high = self.panel._last_data_range
        tint = self.panel._highlight_tint
        tint.visible = True
        shown = []
        original = tint.show_layer  # every highlight picture goes through it (built here or on the worker, tint_overlays.py)
        tint.show_layer = lambda layer: (shown.append(int(np.count_nonzero(layer[..., 3]))), original(layer))[1]

        for name, rng in (("covers all", (low - 1, high + 1)), ("exactly all", (low, high)), ("above the data", (high + 10, high + 20)), ("below the data", (low - 20, low - 10))):
            self.highlight_range.set_range(*rng)
            self.panel._tints.update_highlight()
            self.assertFalse(tint.item.isVisible(), name)
        self.assertEqual(shown, [], "no mask was even painted for those")

        mid = (low + high) / 2.0
        self.highlight_range.set_range(low, mid)  # splits the image: some pixels in, some out
        self.panel._tints.update_highlight()
        self.assertGreaterEqual(len(shown), 1)  # (the range change itself already triggers one)
        self.assertGreater(shown[-1], 0)
        self.assertTrue(tint.item.isVisible())

    # -- lifecycle ------------------------------------------------------

    def test_empty_before_a_dataset_is_loaded(self) -> None:
        self.assertFalse(self.panel.navigation.cube_slider.isEnabled())
        self.assertIn("No dataset", self.panel._frame_text.status)

    def test_renders_a_real_image_after_load(self) -> None:
        self._load()
        self.assertTrue(self.panel.navigation.cube_slider.isEnabled())
        self.assertEqual((self.panel.navigation.cube_slider.minimum(), self.panel.navigation.cube_slider.maximum()), (0, 1))
        self.assertIsNotNone(self.panel.canvas.image_item.image)
        self.assertEqual(self.panel.canvas.image_item.image.shape, (64, 80))

    def test_rendering_happens_off_the_gui_thread(self) -> None:
        """CLAUDE.md: long image processing must not run on the main
        thread. Pinned because it is invisible when it regresses - the
        panel keeps working, it just freezes under load."""
        self.assertTrue(self.panel._renderer._thread.is_alive())
        self.assertEqual(self.panel._renderer._thread.name, "ImageRenderer")
        self.assertNotEqual(self.panel._renderer._thread.ident, __import__("threading").get_ident())

    def test_dataset_cleared_resets_the_panel(self) -> None:
        """`DatasetModule.clear_dataset` clears only its own reference and
        expects each holder of dataset-derived state to reset itself. This
        panel is the first real subscriber to that contract."""
        self._load()
        self.dataset.clear_dataset()
        _pump()
        self.assertIsNone(self.panel.canvas.image_item.image)
        self.assertFalse(self.panel.navigation.cube_slider.isEnabled())
        self.assertIn("No dataset", self.panel._frame_text.status)

    # -- geometry -------------------------------------------------------

    def test_crop_changes_the_displayed_image(self) -> None:
        self._load()
        self.geometry.set_image_tools_enabled(True)
        self.geometry.set_crop(8, 6, 48, 40)
        _pump()
        self.assertEqual(self.panel.canvas.image_item.image.shape, (40, 48))

        self.geometry.set_image_tools_enabled(False)
        _pump()
        self.assertEqual(self.panel.canvas.image_item.image.shape, (64, 80))

    # -- overlays -------------------------------------------------------

    def test_overlay_draws_one_sample_and_two_reference_circles_per_roi(self) -> None:
        self._load()
        self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.roi_toolbox.add_roi(60.0, 45.0, sample_diameter_px=10.0)
        _pump()

        sample_x, _ = self.panel.canvas.roi_overlay.sample_circles.outline_xy()
        reference_x, _ = self.panel.canvas.roi_overlay.reference_curve.getData()
        # N circles joined by N-1 NaN separators (the sample circles are one painted item, the rings one curve).
        self.assertEqual(len(sample_x), 2 * _CIRCLE_POINTS + 1)
        self.assertEqual(len(reference_x), 4 * _CIRCLE_POINTS + 3)

    def _count_renders(self) -> list:
        """Every render request the panel submits from here on (the real submit still runs)."""
        submitted: list = []
        real = self.panel._renderer.submit
        self.panel._renderer.submit = lambda request: (submitted.append(request), real(request))[1]
        self.addCleanup(lambda: setattr(self.panel._renderer, "submit", real))
        return submitted

    def test_a_roi_move_redraws_the_overlay_and_renders_nothing(self) -> None:
        """2026-10-21: a ROI edit used to re-render the whole frame (50-180 ms of preprocessing in the
        maintainer's session) although a ROI cannot change a pixel unless it feeds the background estimate."""
        self._load()
        roi_id = self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        _pump()
        self.assertFalse(self.panel._rois_change_pixels())  # flattening off: the ROIs feed nothing
        submitted = self._count_renders()
        drawn: list = []
        real_draw = self.panel._draw_roi_overlay
        self.panel._draw_roi_overlay = lambda **kw: (drawn.append(kw), real_draw(**kw))[1]
        self.addCleanup(lambda: setattr(self.panel, "_draw_roi_overlay", real_draw))

        self.roi_toolbox.move_roi(roi_id, 45.0, 32.0)
        _pump()
        self.assertEqual(submitted, [], "a ROI move must not re-render the frame")
        self.assertTrue(drawn, "the ROI overlay must still be redrawn")
        # The overlay really followed the ROI: its circle is centred on the new position (drawn half a cell in: `CELL_OFFSET`; the outline's mean is a hair off its middle).
        sample_x, _sample_y = self.panel.canvas.roi_overlay.sample_circles.outline_xy()
        self.assertAlmostEqual(float(np.nanmean(sample_x)), 45.0 + CELL_OFFSET, delta=0.25)

    def test_a_roi_move_still_renders_when_the_background_estimate_excludes_the_rois(self) -> None:
        """The one case where a ROI really does change the pixels: it is left out of the background estimate."""
        self._load()
        roi_id = self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.background.restore_settings(replace(
            self.background.settings(), flatten_background_enabled=True, flatten_background_exclude_area_rois=True,
        ))
        _pump()
        self.assertTrue(self.panel._rois_change_pixels())
        submitted = self._count_renders()
        self.roi_toolbox.move_roi(roi_id, 45.0, 32.0)
        _pump()
        self.assertEqual(len(submitted), 1, "the background estimate depends on this ROI, so the pixels change")

    def test_changing_which_rois_are_selected_never_renders(self) -> None:
        """The exclusion uses every ROI, never the selection, so a selection change cannot change a pixel - even
        with the background estimate switched on."""
        self._load()
        roi_id = self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.background.restore_settings(replace(
            self.background.settings(), flatten_background_enabled=True, flatten_background_exclude_area_rois=True,
        ))
        _pump()
        submitted = self._count_renders()
        self.selection.set_roi_selection({roi_id})
        _pump()
        self.selection.set_roi_selection(set())
        _pump()
        self.assertEqual(submitted, [])

    def test_selection_adds_a_highlight_border_without_removing_the_roi_from_its_curve(self) -> None:
        self._load()
        roi_a = self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.roi_toolbox.add_roi(60.0, 45.0, sample_diameter_px=10.0)
        self.selection.set_roi_selection({roi_a})
        _pump()

        self.assertEqual(len(self.panel.canvas.roi_overlay.selection_curve.getData()[0]), _CIRCLE_POINTS)
        # Since fa61b11 the selected ROI stays on its own curve too (border on top): 2 circles + 1 separator.
        self.assertEqual(len(self.panel.canvas.roi_overlay.sample_circles.outline_xy()[0]), 2 * _CIRCLE_POINTS + 1)

    def test_overlay_follows_the_chromatic_affine_once(self) -> None:
        """At a wavelength with a chromatic correction the circle must sit where
        `display_position` says (and where the mask is measured) - the affine's
        translation applied once, not twice (bug found 2026-10-07: the drawn
        circle was off by the translation, and click hit-testing disagreed with
        what was drawn)."""
        self._load()
        roi_id = self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        shifted = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, -2.0]])
        with patch.object(self.chromatic, "affine_for", return_value=shifted):
            self.panel._draw_roi_overlay()
            frame = (self.panel._current_cube(), self.panel._current_wavelength())
            center = self.roi_toolbox.display_position(roi_id, frame, shifted)
            xs, ys = self.panel.canvas.roi_overlay.sample_circles.outline_xy()
            self.assertEqual(center, (43.0, 28.0))  # pixel-index coordinates: the stored centre carried through the affine once
            drawn = (center[0] + CELL_OFFSET, center[1] + CELL_OFFSET)  # the canvas draws them half a cell in
            self.assertAlmostEqual(float(np.nanmean(xs[:-1])), drawn[0], places=6)
            self.assertAlmostEqual(float(np.nanmean(ys[:-1])), drawn[1], places=6)
            self.assertEqual(self.panel.roi_at(*drawn), roi_id)  # clicking where it is drawn selects it

    def _points(self, source) -> int:
        """Circles of one colour (a colour string; None = every circle) or on a curve item, counted by
        their points (NaN separators between circles do not count)."""
        if source is None or isinstance(source, str):
            xs = self.panel.canvas.roi_overlay.sample_circles.outline_xy(source)[0]
        else:
            xs = source.getData()[0]
        return 0 if xs is None else int(np.isfinite(xs).sum())

    def _default_color(self) -> str:
        return self.panel.canvas.roi_overlay.sample.color

    def test_each_roi_is_drawn_in_its_own_colour(self) -> None:
        self._load()
        self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.roi_toolbox.add_roi(60.0, 45.0, sample_diameter_px=10.0)
        self.roi_toolbox.add_roi(20.0, 15.0, sample_diameter_px=10.0)
        self.roi_toolbox.group_rois((1, 2), "A")  # each member gets its own tint
        _pump()

        first, second = (self.roi_toolbox.roi_by_id(i).sample_color_hex for i in (1, 2))
        self.assertNotEqual(first, second)
        for color in (first, second):
            self.assertEqual(self._points(color), _CIRCLE_POINTS, color)
            self.assertEqual(self.panel.canvas.roi_overlay.sample_circles.outline_color(color).name(), color)
        self.assertEqual(self._points(self._default_color()), _CIRCLE_POINTS, "the ungrouped ROI keeps the default colour")

    def test_recolouring_moves_a_roi_to_another_colour_and_leaves_nothing_on_the_old_one(self) -> None:
        self._load()
        self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.roi_toolbox.set_roi_colors((1,), "#112233")
        _pump()
        self.assertEqual(self._points("#112233"), _CIRCLE_POINTS)
        self.assertEqual(self._points(self._default_color()), 0)

        self.roi_toolbox.set_roi_colors((1,), "#445566")
        _pump()
        self.assertEqual(self._points("#112233"), 0)
        self.assertEqual(self._points("#445566"), _CIRCLE_POINTS)

        self.roi_toolbox.set_roi_colors((1,), None)
        _pump()
        self.assertEqual(self._points(self._default_color()), _CIRCLE_POINTS)

    def test_a_selected_roi_keeps_its_own_colour_and_gets_a_highlight_border(self) -> None:
        self._load()
        self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.roi_toolbox.add_roi(60.0, 45.0, sample_diameter_px=10.0)
        self.roi_toolbox.group_rois((1, 2), "A")
        self.selection.set_roi_selection({1})
        _pump()

        self.assertEqual(self._points(self.panel.canvas.roi_overlay.selection_curve), _CIRCLE_POINTS)
        # Since fa61b11 the selected ROI keeps its own colour and fill; the highlight is a border drawn on top.
        self.assertGreater(self._points(self.roi_toolbox.roi_by_id(1).sample_color_hex), 0, "still drawn in its own colour")
        self.assertEqual(self._points(self.roi_toolbox.roi_by_id(2).sample_color_hex), _CIRCLE_POINTS)

    def test_a_stored_colour_that_is_not_a_colour_falls_back_to_the_default(self) -> None:
        self._load()
        roi_id = self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.roi_toolbox.roi_by_id(roi_id).sample_color_hex = "not-a-colour"  # e.g. a damaged session file
        self.panel._draw_overlays()
        self.assertEqual(self._points(self._default_color()), _CIRCLE_POINTS)

    def test_an_ignored_roi_is_drawn_grey_whatever_its_own_colour_and_stays_on_the_image(self) -> None:
        self._load()
        self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.roi_toolbox.set_roi_colors((1,), "#ff0000")
        self.panel._draw_overlays()
        self.assertEqual(self._points("#ff0000"), _CIRCLE_POINTS)
        self.roi_toolbox.set_roi_ignored([1], True)
        self.panel._draw_overlays()
        self.assertEqual(self._points("#7f8794"), _CIRCLE_POINTS, "greyed, geometry still drawn")
        self.assertEqual(self._points("#ff0000"), 0)
        undo_manager.undo()
        self.panel._draw_overlays()
        self.assertEqual(self._points("#ff0000"), _CIRCLE_POINTS)

    def test_recolouring_leaves_no_leftover_colours_behind(self) -> None:
        self._load()
        self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        for i in range(60):
            self.roi_toolbox.set_roi_colors((1,), f"#{i + 1:02x}{i + 1:02x}ff")
            self.panel._draw_overlays()
        # one painted item: only the colour in use exists, nothing piles up however often a ROI is recoloured
        self.assertEqual(self.panel.canvas.roi_overlay.sample_circles.colors(), ["#3c3cff"])
        self.assertEqual(self._points("#3c3cff"), _CIRCLE_POINTS)

    def test_clearing_the_dataset_empties_every_roi_circle(self) -> None:
        self._load()
        self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.roi_toolbox.set_roi_colors((1,), "#112233")
        _pump()
        self.dataset.clear_dataset()
        _pump(0.2)
        self.assertEqual(self.panel.canvas.roi_overlay.sample_circles.circle_count(), 0)

    # -- interaction ----------------------------------------------------

    def test_hit_testing_by_image_coordinate(self) -> None:
        self._load()
        roi_a = self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        roi_b = self.roi_toolbox.add_roi(60.0, 45.0, sample_diameter_px=10.0)

        self.assertEqual(self.panel.roi_at(40.0, 30.0), roi_a)
        self.assertEqual(self.panel.roi_at(44.0, 30.0), roi_a)  # just inside the radius
        self.assertEqual(self.panel.roi_at(60.0, 45.0), roi_b)
        self.assertIsNone(self.panel.roi_at(5.0, 5.0))

    def test_a_drag_is_a_command_and_is_therefore_undoable(self) -> None:
        """The one-way-flow property. The panel contains no undo code at
        all; undo works because the drag went through `RoiToolbox`, whose
        `revert()` re-emits exactly what the original call emitted."""
        self._load()
        roi_a = self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        reasons: list[str] = []
        self.roi_toolbox.geometry_changed.connect(lambda change: reasons.append(change.reason))

        self.panel._on_drag(roi_a, 45.0, 35.0)
        self.assertIn("moved", reasons)
        self.assertEqual(self.roi_toolbox.roi_by_id(roi_a).center_x, 45.0)

        undo_manager.undo()
        self.assertEqual(self.roi_toolbox.roi_by_id(roi_a).center_x, 40.0)

    # -- uneven datasets and failures -----------------------------------

    def test_a_cube_short_a_wavelength_snaps_instead_of_erroring(self) -> None:
        self._load()
        self.selection.set_wavelength(550.0)
        self.panel.navigation.cube_slider.setValue(1)  # the signal a real click produces (index 1 = cube 1)
        _pump()

        self.assertIn(self.panel._current_wavelength(), (500.0, 600.0))
        self.assertIsNotNone(self.panel.canvas.image_item.image)
        self.assertNotIn("Cannot show", self.panel._tool_status)

    def test_a_missing_frame_is_reported_not_raised(self) -> None:
        self._load()
        _pump()  # let any coalesced redraw settle so it cannot supersede ours
        serial = self.panel._latest_serial + 1000
        self.panel._latest_serial = serial
        self.panel._renderer.submit(
            RenderRequest(
                cube_index=9, wavelength_nm=999.0,
                geometry=self.geometry.settings(), background=self.background.settings(),
                authored_mask=None, mask_warp_affine=None,
                rois=(), detection=self.roi_toolbox.detection_settings(),
                serial=serial,
            )
        )
        _pump()
        self.assertIn("Cannot show", self.panel._tool_status)

    def test_a_stale_render_result_is_dropped(self) -> None:
        """"Latest request wins": a frame superseded while in flight must
        not overwrite the newer one that already arrived."""
        self._load()
        before = self.panel._frame_text.status
        stale = RenderRequest(
            cube_index=0, wavelength_nm=500.0,
            geometry=self.geometry.settings(), background=self.background.settings(),
            authored_mask=None, mask_warp_affine=None,
            rois=(), detection=self.roi_toolbox.detection_settings(),
            serial=self.panel._latest_serial - 1,
        )
        self.panel._on_rendered(RenderResult(request=stale, image=np.zeros((4, 4), dtype=np.float32)))
        self.assertEqual(self.panel._frame_text.status, before)

    # -- ready-made picture from the render thread (2026-10-14) ----------------------------

    def _painted_rgba(self, item) -> "np.ndarray":
        from PyQt6.QtGui import QImage

        item.render()
        q = item.qimage.convertToFormat(QImage.Format.Format_RGBA8888)
        ptr = q.constBits()
        ptr.setsize(q.sizeInBytes())
        return np.frombuffer(ptr, np.uint8).reshape(q.height(), q.bytesPerLine() // 4, 4)[:, : q.width()].copy()

    def test_a_rotated_frame_is_drawn_from_the_render_threads_picture_and_looks_the_same(self) -> None:
        """Rotation leaves NaN corners; for such a frame the render thread hands over the finished 8-bit picture
        (`display_picture.py`). What the item paints must be what pyqtgraph itself paints for the same frame, and
        `.image` must still be the float frame (the cursor readout reads values from it)."""
        import pyqtgraph as pg

        self._load()
        self.geometry.set_image_tools_enabled(True)
        self.geometry.set_rotation(3.0)
        _pump()
        item = self.panel.canvas.image_item
        self.assertTrue(np.isnan(item.image).any(), "the rotated frame has no-data corners")
        self.assertEqual(item.image.dtype, np.float32)
        self.assertIsNotNone(item._prepared_qimage, "the picture made on the render thread is in use")
        reference = pg.ImageItem(axisOrder="row-major")
        reference.setImage(np.array(item.image, copy=True), autoLevels=True)
        np.testing.assert_array_equal(self._painted_rgba(item), self._painted_rgba(reference))
        finite = item.image[np.isfinite(item.image)]
        self.assertEqual(self.panel._last_data_range, (float(finite.min()), float(finite.max())))

    def test_the_background_view_leaves_no_data_pixels_empty_and_keeps_the_checker(self) -> None:
        """A frame with no-data pixels (here rotation corners; an export padded to the ROI grid has a border): the estimate is NaN there, so the
        background view is not larger than the frame; the checker stays on, and is still on after going back to the image."""
        self._load()
        self.geometry.set_image_tools_enabled(True)
        self.geometry.set_rotation(3.0)
        _pump()
        no_data = ~np.isfinite(np.asarray(self.panel.canvas.image_item.image))
        self.assertTrue(no_data.any())
        self.assertTrue(self.panel.canvas.no_data_item.isVisible())
        self.panel.ribbon.background_tab._show_button.click()
        _pump()
        estimate = np.asarray(self.panel.canvas.image_item.image)
        np.testing.assert_array_equal(~np.isfinite(estimate), no_data)
        self.assertTrue(self.panel.canvas.no_data_item.isVisible())
        self.panel.ribbon.background_tab._show_button.click()
        _pump()
        self.assertTrue(self.panel.canvas.no_data_item.isVisible())

    def test_an_upright_frame_is_drawn_by_pyqtgraph_and_its_range_comes_from_the_render_thread(self) -> None:
        self._load()
        item = self.panel.canvas.image_item
        self.assertFalse(np.isnan(item.image).any())
        self.assertIsNone(item._prepared_qimage)
        self.assertEqual(self.panel._last_data_range, (float(item.image.min()), float(item.image.max())))

    # -- fixed display range (2026-10-14, maintainer request: every frame must be comparable) --------

    def _levels_on_screen(self) -> np.ndarray:
        return np.asarray(self.panel.canvas.image_item.levels, dtype=np.float32)

    def _wait_for_levels(self, expected, atol: float = 0.0) -> None:
        """Pump until the picture on screen has the *expected* levels (the render thread draws them, so a
        fixed pause can come up short on a loaded runner). Returns either way: the caller's own assert
        reports a mismatch with the real numbers."""
        expected = np.asarray(expected, dtype=np.float32)

        def matches() -> bool:
            levels = self.panel.canvas.image_item.levels
            return levels is not None and np.allclose(np.asarray(levels, dtype=np.float32), expected, rtol=0, atol=atol)

        _pump_until(matches)

    @staticmethod
    def _type_into(edit, text: str) -> None:
        """What a user does in one of the Display range fields: replace the text, press Enter."""
        edit.setText(text)
        edit.editingFinished.emit()

    def test_a_fixed_display_range_gives_every_frame_the_same_levels_automatic_does_not(self) -> None:
        self._load()
        first_auto = self._levels_on_screen()
        self.selection.set_wavelength(550.0)
        _pump()
        self.assertFalse(np.array_equal(first_auto, self._levels_on_screen()), "automatic: each frame its own range")
        self.panel.set_display_range(True, 150.0, 3000.0)
        _pump()
        fixed = np.asarray((150.0, 3000.0), dtype=np.float32)
        np.testing.assert_array_equal(self._levels_on_screen(), fixed)
        self.selection.set_wavelength(500.0)
        _pump()
        np.testing.assert_array_equal(self._levels_on_screen(), fixed)
        self.panel.set_display_range(False, 150.0, 3000.0)  # back to automatic
        _pump()
        self.assertFalse(np.array_equal(self._levels_on_screen(), fixed))

    def test_the_fixed_range_picture_is_what_pyqtgraph_draws_with_those_levels(self) -> None:
        import pyqtgraph as pg

        self._load()
        self.panel.set_display_range(True, 150.0, 3000.0)
        _pump()
        item = self.panel.canvas.image_item
        reference = pg.ImageItem(axisOrder="row-major")
        reference.setImage(np.array(item.image, copy=True), autoLevels=False, levels=np.asarray((150.0, 3000.0), np.float32))
        np.testing.assert_array_equal(self._painted_rgba(item), self._painted_rgba(reference))

    def test_a_rotated_frame_with_a_fixed_range_gets_the_same_grey_as_a_frame_without_no_data_pixels(self) -> None:
        import pyqtgraph as pg

        self._load()
        self.geometry.set_image_tools_enabled(True)
        self.geometry.set_rotation(3.0)
        self.panel.set_display_range(True, 150.0, 3000.0)
        _pump()
        item = self.panel.canvas.image_item
        finite = np.isfinite(item.image)
        self.assertFalse(finite.all(), "the rotated frame has no-data corners")
        self.assertIsNotNone(item._prepared_qimage, "made on the render thread with the fixed range")
        np.testing.assert_array_equal(item.levels, np.asarray((150.0, 3000.0), dtype=np.float32))
        reference = pg.ImageItem(axisOrder="row-major")
        reference.setImage(np.where(finite, item.image, np.float32(0.0)), autoLevels=False, levels=np.asarray((150.0, 3000.0), np.float32))
        np.testing.assert_array_equal(self._painted_rgba(item)[..., :3][finite], self._painted_rgba(reference)[..., :3][finite])

    def test_the_view_tab_controls_drive_the_display_range(self) -> None:
        self._load()
        reported = []
        self.panel.display_range_changed.connect(lambda *args: reported.append(args))
        controls = self.panel.ribbon.view_tab.display_range_controls
        self.assertEqual(self.panel.display_range()[0], False)
        auto = self._levels_on_screen()
        self.assertEqual(controls._low_edit.text(), str(round(float(auto[0]))), "the greyed fields show this frame's own range")
        controls._toggle.click()  # a fixed range starts at the whole 16-bit scale
        self._wait_for_levels((0.0, 65535.0))
        self.assertEqual(reported[-1], (True, 0.0, 65535.0))
        np.testing.assert_array_equal(self._levels_on_screen(), np.asarray((0.0, 65535.0), np.float32))
        self._type_into(controls._high_edit, "2500")
        self._wait_for_levels((0.0, 2500.0))
        self.assertEqual(self.panel.display_range()[0:1] + self.panel.display_range()[2:], (True, 2500.0))
        self.assertEqual(float(self._levels_on_screen()[1]), 2500.0)
        self.assertEqual(reported[-1][2], 2500.0)
        controls._fit.click()  # this frame's own range
        self._wait_for_levels(auto, atol=0.51)
        np.testing.assert_allclose(self._levels_on_screen(), auto, rtol=0, atol=0.51)  # the fields hold whole numbers
        controls._full.click()  # and back to the whole 16-bit scale
        self._wait_for_levels((0.0, 65535.0))
        np.testing.assert_array_equal(self._levels_on_screen(), np.asarray((0.0, 65535.0), np.float32))

    def test_an_unusable_range_falls_back_to_automatic_and_says_so(self) -> None:
        self._load()
        controls = self.panel.ribbon.view_tab.display_range_controls
        controls._toggle.click()
        _pump()
        self._type_into(controls._low_edit, "3000")
        self._type_into(controls._high_edit, "2000")  # max below min
        _pump()
        self.assertIn("max must be above min", self.panel._tool_status)
        self.assertIsNone(self.panel._fixed_levels())
        self.assertNotEqual(float(self._levels_on_screen()[1]), float(controls._high_edit.text()), "shown at its own range meanwhile")

    def test_the_all_group_is_the_first_and_the_display_range_the_second_on_the_view_tab(self) -> None:
        """Maintainer's requests: the Display range group sits to the left of the Histogram (now Masks) group (2026-10-14); the All group
        (Show all / Hide all) is the very first one, in front of the Image group (2026-11-22)."""
        layout = self.panel.ribbon.view_tab.layout()
        all_group, image_group, histogram = (layout.itemAt(index).widget() for index in (0, 2, 4))  # odd items are separators
        self.assertTrue(all_group.isAncestorOf(self.panel.ribbon.view_tab._all_controls))
        self.assertTrue(image_group.isAncestorOf(self.panel.ribbon.view_tab.display_range_controls))
        self.assertTrue(histogram.isAncestorOf(self.panel.ribbon.view_tab.histogram_toggle))  # the Masks group holds the highlight's icon

    def test_restoring_the_display_range_does_not_report_it_as_a_user_change(self) -> None:
        self._load()
        reported = []
        self.panel.display_range_changed.connect(lambda *args: reported.append(args))
        self.panel.set_display_range(True, 150.0, 3000.0)
        _pump()
        self.assertEqual(reported, [])
        self.assertEqual(self.panel.ribbon.view_tab.display_range_controls.state(), (True, 150.0, 3000.0))

    def test_the_display_range_is_remembered_per_dataset(self) -> None:
        from types import SimpleNamespace

        from lspr_imaging_app.app_rewrite import _wire_display_range_persistence
        from lspr_imaging_app.panels.ui_state import UiStateStore
        from lspr_imaging_app.storage.ui_state_keys import DISPLAY_RANGE, read_display_range

        store = UiStateStore({})
        settings = SimpleNamespace(last_dataset_folder=str(self.root))
        _wire_display_range_persistence(SimpleNamespace(dataset=self.dataset), store, settings, self.panel)
        self._load()
        self.panel.ribbon.view_tab.display_range_controls._toggle.click()  # the user fixes the range
        self._type_into(self.panel.ribbon.view_tab.display_range_controls._high_edit, "2500")
        saved = read_display_range(store)
        self.assertEqual(saved[0], str(self.root))
        self.assertEqual(saved[1:], (True, saved[2], 2500.0))

        self.panel.set_display_range(False, 0.0, 0.0)  # e.g. another dataset was open in between
        self._load()  # the same dataset again: the range comes back
        self.assertEqual(self.panel.display_range(), (True, saved[2], 2500.0))

        store.set(DISPLAY_RANGE, {"dataset": "C:/another/run", "fixed": True, "min": 1.0, "max": 9.0})
        self._load()  # a range saved for a different dataset is not applied: automatic per frame
        self.assertFalse(self.panel.display_range()[0])
        self.assertIsNone(self.panel._fixed_levels())

    # -- cursor overlay (2026-09-29) -------------------------------------

    def test_cursor_overlay_reads_the_displayed_pixel(self) -> None:
        """Ported from the stable app's cursor-toggle overlay (maintainer's
        request) - here, reading `_image_item.image` directly rather than
        snapping to a 1D curve, since this is a 2D pixel lookup."""
        self._load()
        overlay = self.panel.tab_tools.cursor_overlay
        self.assertFalse(overlay._enabled)
        overlay.toggle()
        self.assertTrue(overlay._enabled)
        result = overlay._value_at(38.5, 30.5)
        self.assertIsNotNone(result)
        x, y, text = result
        self.assertEqual((x, y), (38.5, 30.5))
        self.assertIn("(38, 30)", text)
        expected = float(self.panel.canvas.image_item.image[30, 38])
        self.assertIn(f"{expected:.0f}", text)  # whole numbers, see no_data.format_pixel_value

    def test_cursor_overlay_off_image_stays_on_the_nearest_edge_pixel(self) -> None:
        self._load()
        overlay = self.panel.tab_tools.cursor_overlay
        overlay.toggle()
        height, width = self.panel.canvas.image_item.image.shape[:2]
        self.assertEqual(overlay._value_at(-5.0, -5.0)[:2], (0.5, 0.5))
        self.assertEqual(overlay._value_at(9999.0, 9999.0)[:2], (width - 0.5, height - 0.5))
        self.assertEqual(overlay._value_at(9999.0, 30.2)[:2], (width - 0.5, 30.5))

    # -- Cube/Wavelength slider (ported 2026-09-30, docs/image_area_slider_
    # redesign.md) --------------------------------------------------------

    def test_cube_and_wavelength_sliders_are_ranged_on_load(self) -> None:
        self._load()
        self.assertTrue(self.panel.navigation.cube_slider.isEnabled())
        self.assertEqual((self.panel.navigation.cube_slider.minimum(), self.panel.navigation.cube_slider.maximum()), (0, 1))
        self.assertTrue(self.panel.navigation.wavelength_slider.isEnabled())
        # cube 0 has all three wavelengths.
        self.assertEqual((self.panel.navigation.wavelength_slider.minimum(), self.panel.navigation.wavelength_slider.maximum()), (0, 2))

    def test_wavelength_slider_reranges_for_a_cube_short_a_wavelength(self) -> None:
        """The rewrite's `wavelengths_for_cube` is per-cube, unlike the
        stable app's single dataset-wide wavelength array - the slider must
        re-tick on every cube change, not just once at dataset load."""
        self._load()
        self.panel.navigation.cube_slider.setValue(1)  # cube 1 only has 500.0/600.0
        self.assertEqual(self.panel.navigation.wavelength_slider.maximum(), 1)

    def test_dragging_the_cube_slider_drives_selection(self) -> None:
        """The slider is the front door onto `SelectionModule.set_cube`."""
        self._load()
        self.panel.navigation.cube_slider.setValue(1)  # click/drag, same signal a real gesture produces
        self.assertEqual(self.selection.current_cube(), 1)

    def test_dragging_the_wavelength_slider_drives_selection(self) -> None:
        self._load()
        self.panel.navigation.wavelength_slider.setValue(2)  # index 2 -> 600.0 nm on cube 0
        self.assertEqual(self.selection.current_wavelength(), 600.0)

    def test_selection_changed_elsewhere_still_updates_the_nav_widgets(self) -> None:
        """The one-way-flow property applied to the nav widgets themselves:
        a change that did not come from this panel's own handlers (e.g. a
        future ROI-table "go to this ROI's cube" action) must still be
        reflected, not just changes the panel's own slider caused."""
        self._load()
        self.selection.set_cube(1)  # bypasses the panel's own slider handlers entirely
        self.assertEqual(self.panel.navigation.cube_slider.value(), 1)

    def test_reference_highlight_tracks_the_manual_reference_frame(self) -> None:
        self._load()
        self.reference_frame.set_manual_frame(1, 600.0)
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        self.assertIsNone(self.panel.navigation.cube_slider._reference_highlight_color)
        self.assertIsNone(self.panel.navigation.wavelength_slider._reference_highlight_color)

        self.selection.set_cube(1)
        self.selection.set_wavelength(600.0)
        self.assertIsNotNone(self.panel.navigation.cube_slider._reference_highlight_color)
        self.assertIsNotNone(self.panel.navigation.wavelength_slider._reference_highlight_color)

    def test_the_sliders_have_no_number_fields_next_to_them(self) -> None:
        """Removed 2026-10-18 (maintainer request): the typed cube / wavelength fields (with the wavelength
        autocomplete) that sat right of each slider. The current cube, wavelength and time are in the dock title
        bar; each row is now just title + slider."""
        for name in ("_cube_spin", "_wavelength_spin", "_wavelength_completer", "_roi_row_spacer"):
            self.assertFalse(hasattr(self.panel, name), name)
        self.assertFalse(hasattr(self.panel.navigation.mask_rows, "spacers"))

        def row_holding(layout, widget):
            """The (nested) layout that directly holds *widget*."""
            for index in range(layout.count()):
                item = layout.itemAt(index)
                if item.widget() is widget:
                    return layout
                child = item.layout()
                found = row_holding(child, widget) if child is not None else None
                if found is not None:
                    return found
            return None

        for slider in (self.panel.navigation.cube_slider, self.panel.navigation.wavelength_slider):
            row = row_holding(self.panel.navigation.layout(), slider)
            self.assertIsNotNone(row, "the slider sits in a row of the navigation bar")
            self.assertEqual(row.count(), 2, "title + slider, nothing after the slider")
            self.assertIsInstance(row.itemAt(0).widget(), QtWidgets.QLabel)
            self.assertIs(row.itemAt(1).widget(), slider)

    # -- navigation bar border (2026-09-30, maintainer request, reversed
    # same day) - the seam line added earlier 2026-09-30 turned out to read
    # as distracting rather than clarifying; the bar now sits flush against
    # the canvas with no line at all.

    def test_navigation_bar_has_no_border(self) -> None:
        style = self.panel.navigation.styleSheet()
        self.assertIn("border: none", style)
        self.assertNotIn("border-top", style)
        self.assertNotIn("border-left", style)
        self.assertNotIn("border-right", style)
        self.assertNotIn("border-bottom", style)

    def test_navigation_bar_theme_refresh_does_not_raise(self) -> None:
        """`NavigationBar.refresh_theme` is still called on every live theme
        switch (see `refresh_theme`) even though it sets no border color
        today - pinned so a future change there can't silently reintroduce
        a crash on theme switch without a test catching it."""
        from lspr_ui import APP_THEME, BRIGHT_THEME, set_active_theme

        set_active_theme(BRIGHT_THEME)
        try:
            self.panel.refresh_theme()
            self.assertIn("border: none", self.panel.navigation.styleSheet())
        finally:
            set_active_theme(APP_THEME)
            self.panel.refresh_theme()

    # -- outer layout margin (2026-09-30, real bug found via headless
    # geometry probe, maintainer report of "wide borders around the image
    # area, biggest from the top") -------------------------------------------

    def test_outer_layout_has_no_margin_or_spacing(self) -> None:
        """The outermost layout was the one layout in `_build_ui` left at
        Qt's style-default ~11px margin on all four sides - invisible as a
        distinct line (this panel's own background and the canvas's are the
        same color), but it padded out the canvas/toolbar/nav bar on every
        side, worst at the top where it stacked on top of the dock's own
        title bar. A 10px left/right margin was briefly added here too
        (maintainer's "small stylish" follow-up), then moved to just the
        nav bar's own `controls` layout - it was meant for the Cube/λ rows
        only, not the canvas/toolbar as well. Checked on the layout object
        directly, not post-layout widget geometry, since the latter needs a
        real show()/resize() pass this test's `setUp` never does."""
        outer_layout = self.panel.layout()
        self.assertEqual(outer_layout.contentsMargins().left(), 0)
        self.assertEqual(outer_layout.contentsMargins().top(), 0)
        self.assertEqual(outer_layout.contentsMargins().right(), 0)
        self.assertEqual(outer_layout.contentsMargins().bottom(), 0)
        self.assertEqual(outer_layout.spacing(), 0)

    def test_nav_bar_has_a_left_margin_only(self) -> None:
        """The Cube/λ titles shouldn't start flush against the dock's left
        edge (maintainer request) - scoped to this bar's own `controls`
        layout, not the whole panel. No right margin since 2026-10-18 (the
        gap between the sliders and the panel edge was too big): each slider
        still keeps `SIDE_INSET` px inside itself for its end tick labels."""
        controls_layout = self.panel.navigation.layout()
        self.assertEqual(controls_layout.contentsMargins().left(), 10)
        self.assertEqual(controls_layout.contentsMargins().top(), 0)
        self.assertEqual(controls_layout.contentsMargins().right(), 0)
        self.assertEqual(controls_layout.contentsMargins().bottom(), 0)

    # -- wavelength slider tick labels (2026-09-30, real bug) ----------------

    def test_wavelength_tick_labels_always_show_the_real_value_at_their_index(self) -> None:
        """Real bug, not cosmetic: the first-pass port labeled a tick with
        the nearest *round* 100 nm boundary ("400") while positioning it at
        whichever real value happened to be closest to that boundary - for
        this deliberately gappy set (nothing between 250 and 470), that put
        "400" on the index whose real value is 470, so clicking "400"
        actually selected 470 nm. Every label must now equal `values[index]`
        exactly, for any gap shape - never a fabricated round number."""
        values = (200.0, 250.0, 470.0, 500.0, 600.0)
        majors = self.panel.navigation.slider_marks.wavelength_slider_major_ticks(values)
        for index, label in majors.items():
            self.assertEqual(label, f"{values[index]:.0f}")
        # The exact reported symptom: the tick nearest 400 nm must read
        # "470", never "400", once it is positioned at index 2.
        self.assertEqual(majors[2], "470")
        self.assertNotIn("400", majors.values())

    def test_wavelength_tick_labels_cover_every_point_for_a_small_dataset(self) -> None:
        """Below the "nice interval" target-ticks threshold, every index
        gets its own label - matches `_cube_slider_major_ticks`'s identical
        shape for the same reason."""
        values = (405.3, 452.1, 498.9)
        majors = self.panel.navigation.slider_marks.wavelength_slider_major_ticks(values)
        self.assertEqual(majors, {0: "405", 1: "452", 2: "499"})

    def test_wavelength_tick_labels_empty_for_fewer_than_two_points(self) -> None:
        self.assertEqual(self.panel.navigation.slider_marks.wavelength_slider_major_ticks(()), {})
        self.assertEqual(self.panel.navigation.slider_marks.wavelength_slider_major_ticks((500.0,)), {})

    # -- wavelength axis gap break (2026-09-30, revised same day) -----------

    def test_wavelength_ticks_label_both_sides_of_a_real_gap(self) -> None:
        """Real scenario this was built for: a genuine 0 nm frame (a dark/
        reference image, still a real, selectable index) followed by a big
        jump to the first real spectral wavelength - `DataAxisSlider` draws
        the break glyph between whichever two indices this labels, so both
        must be labeled with their own real value, not left for the routine
        every-Nth-index rule to maybe skip."""
        values = (0.0, 470.0, 500.0, 550.0, 600.0)
        majors = self.panel.navigation.slider_marks.wavelength_slider_major_ticks(values)
        self.assertEqual(majors[0], "0")
        self.assertEqual(majors[1], "470")

    def test_wavelength_ticks_no_forced_labels_for_a_regular_grid(self) -> None:
        """The forced-labeling-around-a-gap rule must not fire when there is
        no real gap to mark - every label still comes from the ordinary
        every-Nth-index rule."""
        values = (470.0, 500.0, 550.0, 600.0, 650.0)
        majors = self.panel.navigation.slider_marks.wavelength_slider_major_ticks(values)
        self.assertEqual(majors, {index: f"{value:.0f}" for index, value in enumerate(values)})

    # -- navigation row layout polish (2026-09-30, maintainer request) ------

    def test_reference_jump_button_no_longer_exists(self) -> None:
        self.assertFalse(hasattr(self.panel, "_reference_jump_button"))

    def test_titles_share_one_width(self) -> None:
        """"Cube" and "λ (nm)" are different lengths - without a shared fixed
        width, the two sliders started at different x positions."""
        # Located by content rather than assuming child order.
        labels = {label.text(): label for label in self.panel.findChildren(QtWidgets.QLabel)}
        self.assertEqual(self.panel.navigation.cube_title.width(), labels["λ (nm)"].width())

    def test_cube_title_names_the_unit(self) -> None:
        self._load()
        self.assertEqual(self.panel.navigation.cube_title.text(), "Cube (#)")

    def test_set_reference_tick_marks_the_reference_cube_and_wavelength(self) -> None:
        self._load()
        self.reference_frame.set_manual_frame(1, 600.0)
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        # Cube 0 is viewed, but the marked ticks are the reference's own: cube 1 -> index 1,
        # and 600 nm in cube 0's wavelengths (500, 550, 600) -> index 2.
        self.assertEqual(self.panel.navigation.cube_slider._reference_tick_index, 1)
        self.assertEqual(self.panel.navigation.wavelength_slider._reference_tick_index, 2)

    def test_canvas_is_above_the_navigation_bar(self) -> None:
        """Moved to the bottom of the panel (2026-09-30, maintainer
        request) - the outer layout must place the canvas column before the
        navigation bar, not after. `panel.ribbon` (the top bar) lives inside that column, an
        unnamed sub-layout, so find *that* sub-layout's position rather
        than assuming a stored reference to it exists."""
        outer_layout = self.panel.layout()
        controls_index = outer_layout.indexOf(self.panel.navigation)
        canvas_index = None
        for i in range(outer_layout.count()):
            sub_layout = outer_layout.itemAt(i).layout()
            if sub_layout is not None and sub_layout.indexOf(self.panel.ribbon) != -1:
                canvas_index = i
                break
        self.assertIsNotNone(canvas_index)
        self.assertLess(canvas_index, controls_index)

    # -- frame status moved to the dock title bar (2026-09-30, maintainer
    # request) - the old bottom status row is gone; "Cube X, wl nm" is
    # emitted as `frame_status_changed` for the dock title bar's centered
    # subtitle instead, and no resolution text is shown anywhere anymore.

    def test_frame_status_reports_cube_and_wavelength_with_no_decimal(self) -> None:
        self._load()
        # No acquisition metadata in this dataset: not linked to experiment data, shown as N/A.
        self.assertEqual(self.panel._frame_text.status, "Cube 0, 500 nm | N/A")

    def test_frame_status_signal_fires_on_navigation(self) -> None:
        self._load()
        values: list[str] = []
        self.panel.frame_status_changed.connect(lambda text, _tooltip: values.append(text))
        self.panel.navigation.cube_slider.setValue(1)
        _pump()
        self.assertIn("Cube 1, 500 nm | N/A", values)

    def test_importing_metadata_refreshes_the_subtitle_without_a_frame_change(self) -> None:
        """The imported metadata emits `metadata_changed` for the same frame; the
        subtitle's tooltip must switch from "not linked" to "no comment recorded"
        (the panel re-describes its frame on `metadata_changed`)."""
        from lspr_core import ImagingAcquisitionMetadata, ImagingCubeTiming

        self._load()
        tooltips: list[str] = []
        self.panel.frame_status_changed.connect(lambda _text, tooltip: tooltips.append(tooltip))
        timing = ImagingCubeTiming(spectral_cube_index=0, wavelength_nm=500.0, acquired_at_unix_ms=1000)
        self.dataset.set_acquisition_metadata(
            ImagingAcquisitionMetadata(source_format="legacy_measuring_times_csv", image_timings=[timing])
        )
        self.assertTrue(tooltips)
        self.assertIn("No comment was recorded", tooltips[-1])

    def test_the_subtitle_shows_the_frames_own_time_between_cube_and_comment(self) -> None:
        """Maintainer's request (2026-10-14): each frame has its own experimental time, shown as H:MM:SS
        (M:SS under an hour) between "Cube X, wl nm" and the comment, and left out when the frame has none."""
        from lspr_core import ImagingAcquisitionMetadata, ImagingCommentEvent, ImagingCubeTiming

        self._load()
        timings = [
            ImagingCubeTiming(spectral_cube_index=cube, wavelength_nm=wavelength, acquired_at_unix_ms=ms)
            for cube, wavelength, ms in (
                (0, 500.0, 10_000), (0, 550.0, 13_240), (0, 600.0, 75_000), (1, 500.0, 3_735_000),  # (1, 600) has none
            )
        ]
        self.dataset.set_acquisition_metadata(
            ImagingAcquisitionMetadata(
                source_format="legacy_measuring_times_csv", image_timings=timings,
                comment_events=[ImagingCommentEvent(acquired_at_unix_ms=11_000, comment="buffer")],
            )
        )
        expected = {
            (0, 500.0): "Cube 0, 500 nm | 0:00.00 | N/A",  # t = 0 is the earliest frame; no comment recorded yet
            (0, 550.0): "Cube 0, 550 nm | 0:03.24 | buffer",  # tens of ms
            (0, 600.0): "Cube 0, 600 nm | 1:05.00 | buffer",
            (1, 500.0): "Cube 1, 500 nm | 1:02:05.00 | buffer",  # an hour in: H:MM:SS.ss
            (1, 600.0): "Cube 1, 600 nm | N/A",  # no timing: no time shown
        }
        for (cube, wavelength), text in expected.items():
            self.panel._frame_text.show_frame(cube, wavelength)
            self.assertEqual(self.panel._frame_text.status, text)

    def test_the_dock_fields_have_fixed_widths_and_the_comment_takes_the_rest(self) -> None:
        """2026-10-16, maintainer request: the dock's status is five left-aligned fields (role, cube,
        wavelength, time, comment); each but the comment is sized by the widest thing it can show in
        this dataset, so an empty one keeps its place."""
        from lspr_core import ImagingAcquisitionMetadata, ImagingCommentEvent, ImagingCubeTiming

        self._load()
        timings = [
            ImagingCubeTiming(spectral_cube_index=cube, wavelength_nm=wavelength, acquired_at_unix_ms=ms)
            for cube, wavelength, ms in ((0, 500.0, 10_000), (0, 550.0, 13_240))  # the other frames have none
        ]
        self.dataset.set_acquisition_metadata(
            ImagingAcquisitionMetadata(
                source_format="legacy_measuring_times_csv", image_timings=timings,
                comment_events=[ImagingCommentEvent(acquired_at_unix_ms=11_000, comment="buffer")],
            )
        )
        emitted: list[tuple] = []
        self.panel.frame_columns_changed.connect(emitted.append)
        self.panel._frame_text.show_frame(0, 550.0)
        with_everything = self.panel.frame_columns()
        self.panel._frame_text.show_frame(1, 600.0)
        without_time = self.panel.frame_columns()
        self.assertEqual(emitted, [with_everything, without_time])
        self.assertEqual([c.text for c in with_everything], ["Cube 0", "550 nm", "0:03.24", "buffer", ""])
        self.assertEqual([c.text for c in without_time], ["Cube 1", "600 nm", "", "N/A", ""])
        # Sizes: the same whatever is shown; cube / wavelength from this dataset (cubes 0-1, 500-600 nm).
        sizes = [c.widest for c in with_everything]
        self.assertEqual(sizes, [c.widest for c in without_time])
        self.assertEqual(sizes[4], "Dark background")
        self.assertEqual(sizes[0:2], ["Cube 1", "600 nm"])
        self.assertTrue(sizes[2])
        self.assertEqual(sizes[3], "")  # the comment: no fixed width
        self.assertIn("not linked to experiment data", without_time[3].tooltip)  # no timing for this frame
        self.assertEqual(with_everything[3].tooltip, "buffer")
        # A change of the cube unit re-measures the cube field (a start time is wider than a number).
        self.panel._frame_text._widest = ("stale", "stale")
        self.panel._on_cube_display_changed("cube")
        self.assertEqual(self.panel.frame_columns()[0].widest, "Cube 1")

    def test_a_message_without_a_frame_goes_in_the_comment_field(self) -> None:
        columns = self.panel.frame_columns()  # "No dataset loaded." from construction
        self.assertEqual([c.text for c in columns], ["", "", "", "No dataset loaded.", ""])
        self.assertEqual(columns[0].widest, "Cube 0")  # nothing loaded: placeholders, never an error
        self._load()
        self.panel._on_dataset_cleared()
        self.assertEqual([c.text for c in self.panel.frame_columns()], ["", "", "", "No dataset loaded.", ""])

    # -- top toolbar (2026-09-30, maintainer request - flipped from a
    # vertical strip on the canvas's left edge to a horizontal bar across
    # its top, "since frames are usually landscapes"; the cursor-readout
    # and "i" icons moved off the canvas corners and into this bar too).

    def test_tool_info_and_cursor_icon_live_in_the_top_bar(self) -> None:
        """The "i" icon is a plain widget in the shared top bar, right of the
        ribbon. The cursor toggle moved (2026-10-03) into the always-visible
        "General" group at the bar's left, before the ribbon; its readout text
        now shows in the canvas's top-left corner instead of in the bar."""
        top_bar_layout = self.panel.ribbon.layout()
        self.assertIs(self.panel.ribbon.tool_info.parent(), self.panel.ribbon)
        # (Moved again 2026-10-23: the cursor toggle is the first icon of the View tab's "Image" group.)
        self.assertIs(self.panel.tab_tools.cursor_overlay.icon_label.parent(), self.panel.ribbon.view_tab.display_range_controls)
        # The ribbon sits in its roll-up drawer (2026-10-16), which is what the bar's layout holds.
        ribbon_index = top_bar_layout.indexOf(self.panel.ribbon.drawer)
        info_index = top_bar_layout.indexOf(self.panel.ribbon.tool_info)
        self.assertNotEqual(ribbon_index, -1)
        self.assertIs(self.panel.ribbon.drawer.content, self.panel.ribbon.tool_ribbon)  # inside the drawer's scrolling wrapper (2026-10-24)
        self.assertIs(self.panel.ribbon.drawer.ribbon.parent(), self.panel.ribbon.drawer)
        self.assertLess(ribbon_index, info_index)

    def test_image_tools_tab_holds_a_transforms_section_wired_to_the_panels_own_modules(self) -> None:
        """"duplicate transform tools and put them in image tools of image
        panel" (maintainer request, 2026-09-30) - the ribbon's "Image tools"
        tab is a second `TransformsSection` instance, not the Workflow
        panel's own one moved here; it must share this panel's actual
        `GeometryModule`/`ActiveToolModule` so the two rows stay in sync
        (see `transforms_settings.py`'s module docstring)."""
        from lspr_imaging_app.panels.image.transforms_settings import TransformsSection

        section = self.panel.ribbon.transforms_section
        self.assertIsInstance(section, TransformsSection)
        # The tab's page is a small container (Transforms, 2026-09-30 - see
        # mask_overlay_controls.py for why the mask controls moved out to
        # their own "Mask" tab, 2026-10-01), not the TransformsSection
        # directly any more; it must still be reachable as a child of that
        # page.
        self.assertIs(section.parentWidget(), self._ribbon_page("Image tools"))

        section._rotate_button.click()
        self.assertIs(self.panel._active_tool.active(), ImageTool.ROTATE)

    # -- mask overlay (2026-09-30, maintainer request: "implement...the
    # mask overlay features" - show/hide + color + transparency, ported
    # from the stable app's `show_mask_check`/`mask_color_button`/
    # `mask_alpha_slider`; moved into its own "Mask" ribbon tab 2026-10-01,
    # maintainer request - keep the mask icons out of "Image tools") -------

    def test_mask_overlay_controls_are_a_hidden_twin_in_the_mask_tab(self) -> None:
        """Since 2026-11-23 the Mask tab has no "Visibility" group: the View rail beside the image has the
        mask's show / colour / transparency. The tab keeps the controls as the hidden twin the View rail
        mirrors and the Layers button reads; they belong to the Mask tab's page and are never shown there."""
        from lspr_imaging_app.panels.image.mask_overlay_controls import MaskOverlayControls

        controls = self.panel.ribbon.mask_tab.overlay_controls
        self.assertIsInstance(controls, MaskOverlayControls)
        page = self._ribbon_page("Mask")
        self.assertIs(controls.parentWidget(), page)
        self.assertTrue(controls.isHidden())
        self.assertEqual(page.layout().indexOf(controls), -1)

    def test_mask_scope_toggle_comes_first_left_of_a_divider(self) -> None:
        """Maintainer request, 2026-10-02: "put them on the left side and separate from rest by | line"; since
        2026-11-23 Scope is the first group of the Mask tab (commit "Scope first in Mask and ROIs tabs"): the
        Persistent/Individual toggle's group, then a divider, then the Selection group."""
        from lspr_imaging_app.panels.image.mask_scope_toggle import MaskScopeToggle

        tab = self.panel.ribbon.mask_tab
        toggle = tab._scope_toggle
        self.assertIsInstance(toggle, MaskScopeToggle)
        page = self._ribbon_page("Mask")
        self.assertIs(tab._separators[0].parentWidget(), page)

        # Each icon widget is wrapped in its own labelled group (caption below the icons, see the caption
        # test below); that wrapper, not the icon widget itself, sits directly in the page's row.
        toggle_group = toggle.parentWidget()
        selection_group = tab.selection_actions.parentWidget()
        self.assertIs(toggle_group.parentWidget(), page)
        self.assertIs(selection_group.parentWidget(), page)

        layout = page.layout()
        order = [layout.indexOf(w) for w in (toggle_group, tab._separators[0], selection_group)]
        self.assertEqual(order, [0, 1, 2])

    def test_mask_tab_scope_group_is_captioned_below_its_icon(self) -> None:
        """Maintainer request, 2026-10-02: "non-intrusive labels... under
        [each group]... center of section" - a caption below each group's
        icons, not above (unlike `lspr_ui`'s `toolbarSectionTitle`
        convention used elsewhere in the suite). The "Visibility" group left the tab on 2026-11-23."""
        state_label = self.panel.ribbon.mask_tab._scope_label
        self.assertEqual(state_label.text(), "Scope")
        self.assertFalse(hasattr(self.panel.ribbon.mask_tab, "_visibility_label"))

        toggle = self.panel.ribbon.mask_tab._scope_toggle
        toggle_group = toggle.parentWidget()
        self.assertIs(state_label.parentWidget(), toggle_group)
        group_layout = toggle_group.layout()
        self.assertLess(group_layout.indexOf(toggle), group_layout.indexOf(state_label))

    def test_mask_scope_toggle_shares_live_state_with_the_shared_mask_scope_module(self) -> None:
        """This toggle must never own its own private selection - clicking it
        pushes straight to the shared `MaskScopeModule`, exactly what lets a
        second copy elsewhere (the Workflow panel's `MaskHighlightActions`)
        stay in sync for free."""
        from lspr_imaging_app.image_tools import MaskScope

        toggle = self.panel.ribbon.mask_tab._scope_toggle
        toggle._individual_button.click()
        self.assertIs(self.mask_scope.scope(), MaskScope.INDIVIDUAL)

        self.mask_scope.set_scope(MaskScope.PERSISTENT)
        self.assertTrue(toggle._persistent_button.isChecked())

    def test_mask_overlay_draws_the_chosen_color_over_masked_pixels(self) -> None:
        self._load()
        mask = np.zeros((64, 80), dtype=bool)
        mask[10:20, 10:20] = True
        self.mask.set_mask_change((0, 500.0), "persistent", mask)
        _pump()

        self.assertTrue(self.panel._mask_tint.item.isVisible())
        overlay = self.panel._mask_tint.item.image
        self.assertEqual(overlay.shape, (64, 80, 4))
        color = self.panel._mask_tint.color
        expected = (color.red(), color.green(), color.blue(), int(round(self.panel._mask_tint.alpha * 255.0)))
        self.assertEqual(tuple(overlay[15, 15]), expected)
        self.assertEqual(tuple(overlay[0, 0]), (0, 0, 0, 0))

    def test_mask_overlay_hides_when_toggled_off_and_returns_when_toggled_on(self) -> None:
        self._load()
        mask = np.zeros((64, 80), dtype=bool)
        mask[10:20, 10:20] = True
        self.mask.set_mask_change((0, 500.0), "persistent", mask)
        _pump()
        self.assertTrue(self.panel._mask_tint.item.isVisible())

        self.panel.ribbon.mask_tab.overlay_controls._toggle_button.click()
        self.assertFalse(self.panel._mask_tint.item.isVisible())

        self.panel.ribbon.mask_tab.overlay_controls._toggle_button.click()
        self.assertTrue(self.panel._mask_tint.item.isVisible())

    def test_mask_overlay_color_and_alpha_changes_redraw_without_a_new_render(self) -> None:
        """Color/alpha are cosmetic-only: changing them must not touch the
        async pixel-render pipeline (`TintOverlays.mask_state` cache is reused),
        only the overlay tint itself - same "cosmetic vs computational"
        distinction the rest of this rewrite already draws."""
        self._load()
        mask = np.zeros((64, 80), dtype=bool)
        mask[10:20, 10:20] = True
        self.mask.set_mask_change((0, 500.0), "persistent", mask)
        _pump()

        serial_before = self.panel._latest_serial
        new_color = QColor("#38bdf8")
        self.panel.ribbon.mask_tab.overlay_controls.color_changed.emit(new_color)
        self.panel.ribbon.mask_tab.overlay_controls.alpha_changed.emit(0.2)

        self.assertEqual(self.panel._latest_serial, serial_before)
        overlay = self.panel._mask_tint.item.image
        self.assertEqual(tuple(overlay[15, 15]), (new_color.red(), new_color.green(), new_color.blue(), 51))

    def test_mask_overlay_hides_while_a_preview_tool_is_active(self) -> None:
        """Same "wrong coordinate space" reasoning as the ROI overlay: a
        preview tool (rotate/crop) shows the uncropped image, a different
        canvas than the authored mask was resolved against."""
        self._load()
        mask = np.zeros((64, 80), dtype=bool)
        mask[10:20, 10:20] = True
        self.mask.set_mask_change((0, 500.0), "persistent", mask)
        _pump()
        self.assertTrue(self.panel._mask_tint.item.isVisible())

        self.panel._active_tool.set_active(ImageTool.ROTATE, True)
        _pump()
        self.assertFalse(self.panel._mask_tint.item.isVisible())

    # -- the Mask tab's tool section: "Manual edit" (a tool picker, 2026-10-02) until 2026-11-16, then the Feature map's own section --

    def test_feature_map_group_sits_in_the_mask_tab_after_a_second_divider(self) -> None:
        """A captioned group in the "Mask" tab page, after the Visibility group and a divider (the convention the State | Visibility pair
        uses). It was "Manual edit" (a picker over the Feature map and the Eraser); the Eraser and the picker were retired 2026-11-16,
        so the Feature map's controls sit in the group directly and the caption carries its name."""
        from lspr_imaging_app.panels.image.mask_edit_panels import FeatureMapEditPanel

        page = self._ribbon_page("Mask")
        tab = self.panel.ribbon.mask_tab
        self.assertIsInstance(tab.features_panel, FeatureMapEditPanel)
        features_group = tab.features_panel.parentWidget()
        self.assertIs(features_group.parentWidget(), page)
        self.assertIs(tab._separators[1].parentWidget(), page)
        self.assertEqual(tab._features_label.text(), "Feature map")

        layout = page.layout()
        selection_index = layout.indexOf(tab._selection_actions.parentWidget())
        separator_index = layout.indexOf(tab._separators[1])
        features_index = layout.indexOf(features_group)
        self.assertLess(selection_index, separator_index)
        self.assertLess(separator_index, features_index)

    def test_scope_then_selection_lead_the_mask_tab_and_there_is_no_general_group(self) -> None:
        """2026-11-23: Scope (was "State") is the first group, Selection the second; "General" (Clear) is gone: Clear whole mask is
        in the image's right-click menu on a mask pixel."""
        page = self._ribbon_page("Mask")
        tab = self.panel.ribbon.mask_tab
        self.assertFalse(hasattr(tab, "_clear_action"))
        self.assertEqual(tab._scope_label.text(), "Scope")
        layout = page.layout()
        scope_index = layout.indexOf(tab._scope_toggle.parentWidget())
        selection_index = layout.indexOf(tab._selection_actions.parentWidget())
        self.assertEqual(scope_index, 0)
        self.assertEqual(selection_index, 2, "Selection follows the Scope group and its divider")
        self.assertEqual(len(tab._separators), 5)

    def test_png_group_sits_after_the_feature_map_group_behind_a_divider(self) -> None:
        """"these two icons [load/save] should be in 'PNG' section" -
        placed after the Feature map group (before 2026-11-16: "Manual edit"), same divider convention as every other
        group boundary in this tab."""
        page = self._ribbon_page("Mask")
        png_group = self.panel.ribbon.mask_tab._png_actions.parentWidget()
        self.assertIs(png_group.parentWidget(), page)
        self.assertIs(self.panel.ribbon.mask_tab._separators[3].parentWidget(), page)
        self.assertEqual(self.panel.ribbon.mask_tab._png_label.text(), "PNG")

        layout = page.layout()
        features_group = self.panel.ribbon.mask_tab.features_panel.parentWidget()
        features_index = layout.indexOf(features_group)
        separator_index = layout.indexOf(self.panel.ribbon.mask_tab._separators[3])
        png_index = layout.indexOf(png_group)
        self.assertGreaterEqual(features_index, 0)
        self.assertLess(features_index, separator_index)
        self.assertLess(separator_index, png_index)

    def test_png_group_order_is_load_then_save(self) -> None:
        actions = self.panel.ribbon.mask_tab._png_actions
        layout = actions.layout()
        self.assertLess(layout.indexOf(actions._load_button), layout.indexOf(actions._save_button))

    def test_clear_mask_prompts_and_only_wipes_on_confirmation(self) -> None:
        """"add an icon of clean... to clean the mask entirely" - wipes the
        *whole* timeline (every cube/scope), and only after the user
        confirms, since Mask has no undo (see `MaskModule.clear_all_masks`'s
        own docstring)."""
        self._load()
        mask = np.zeros((64, 80), dtype=bool)
        mask[10:20, 10:20] = True
        self.mask.set_mask_change((0, 500.0), "persistent", mask)
        self.mask.set_mask_change((1, 500.0), "individual", mask)

        menu = self.panel._interaction._mask_menu
        with patch(
            "lspr_imaging_app.panels.image.mask_menu_actions.QMessageBox.question",
            return_value=QtWidgets.QMessageBox.StandardButton.No,
        ):
            menu.run("Clear whole mask", 15.0, 15.0)
        self.assertIsNotNone(self.mask.resolve_mask_source((0, 500.0)), "declining the prompt must not clear anything")

        with patch(
            "lspr_imaging_app.panels.image.mask_menu_actions.QMessageBox.question",
            return_value=QtWidgets.QMessageBox.StandardButton.Yes,
        ):
            menu.run("Clear whole mask", 15.0, 15.0)
        self.assertIsNone(self.mask.resolve_mask_source((0, 500.0)))
        self.assertIsNone(self.mask.resolve_mask_source((1, 500.0)))

    def test_right_click_menu_removes_only_the_blob_under_the_pointer(self) -> None:
        """2026-11-23: "Remove blob" takes the 8-connected blob under the pointer out of the mask (one undo step) and leaves the others."""
        self._load()
        mask = np.zeros((64, 80), dtype=bool)
        mask[10:20, 10:20] = True
        mask[40:50, 50:60] = True
        self.mask.set_mask_change((0, 500.0), "persistent", mask)
        menu = self.panel._interaction._mask_menu
        _pump_until(lambda: menu.on_mask_pixel(15.5, 15.5))  # the tint's resolved mask is ready once the frame has been redrawn
        self.assertFalse(menu.on_mask_pixel(30.5, 30.5))
        menu.run("Remove blob", 15.5, 15.5)
        _pump_until(lambda: not menu.on_mask_pixel(15.5, 15.5))
        self.assertTrue(menu.on_mask_pixel(55.5, 45.5), "the other blob stays")

    def test_the_mask_tab_offers_its_menu_off_the_mask_too(self) -> None:
        """2026-12-04: with the Mask tab open a right-click anywhere on the image offers Mask > Convert to selection, Delete mask (at the
        shown scope) and Clear whole mask; on another tab only a click on a mask pixel does. 2026-12-19: over an image the menu always ends with
        "Export image with overlays...", so a frame without a mask (and no selection) offers just that entry, never an empty menu."""
        export = "Export image with overlays..."
        frame_only = "Image frame only"  # the switch under the export (2026-12-22)
        self._load()
        interaction = self.panel._interaction
        menu = interaction._mask_menu
        offered: list[list[str]] = []
        picked: list[str | None] = [None]

        def fake_menu(_parent, entries, **_kwargs):
            offered.append([label for label, available in entries if available])
            return picked[0]

        def right_click(x: float, y: float) -> list[str] | None:
            offered.clear()
            scene_pos = interaction._plot.vb.mapViewToScene(QPointF(x, y))
            # (the panel is never shown here, so its view box is a few pixels large: "inside the view" is taken as given)
            with patch("lspr_imaging_app.panels.image.interaction.show_tool_context_menu", fake_menu), patch.object(interaction, "_in_view", return_value=True):
                interaction._click_select(None, scene_pos, Qt.MouseButton.RightButton)
            return offered[0] if offered else None

        self.assertTrue(self.panel.ribbon.tool_ribbon.set_category("Mask"))
        self.assertEqual(right_click(30.5, 30.5), [export, frame_only], "no mask and no selection: only the export (and its switch)")
        mask = np.zeros((64, 80), dtype=bool)
        mask[10:20, 10:20] = True
        self.mask.set_mask_change((0, 500.0), "persistent", mask)
        _pump_until(lambda: menu.on_mask_pixel(15.5, 15.5))

        self.assertEqual(right_click(30.5, 30.5), ["Mask", "Delete mask (from this frame on)", "Clear whole mask", export, frame_only])
        self.assertEqual(right_click(15.5, 15.5), ["Mask", "Remove blob", "Delete mask (from this frame on)", "Clear whole mask", export, frame_only])

        self.assertTrue(self.panel.ribbon.tool_ribbon.set_category("Image tools"))
        # off the mask on another tab: no Delete / Clear entries as before; since the export opens the menu everywhere (2026-12-19) it also carries
        # the Mask submenu (Convert to selection) whenever the frame has a mask
        self.assertEqual(right_click(30.5, 30.5), ["Mask", export, frame_only])
        self.assertIn("Delete mask (from this frame on)", right_click(15.5, 15.5))

        self.panel.ribbon.tool_ribbon.set_category("Mask")
        picked[0] = "Delete mask (from this frame on)"
        right_click(30.5, 30.5)
        _pump_until(lambda: not menu.has_mask())
        self.assertIsNone(self.mask.resolve_mask_source((0, 500.0)))
        undo_manager.undo()
        self.assertIsNotNone(self.mask.resolve_mask_source((0, 500.0)))

    def test_the_image_menu_extends_a_persistent_mask_to_the_start_of_its_cube(self) -> None:
        """2026-12-22 (maintainer): an ignore mask drawn at the reference wavelength also covers the wavelengths recorded before it."""
        extend = "Extend mask to the start of this cube"
        self._load()
        self.mask.set_wavelength_order(self.dataset.wavelengths_for_cube)  # the app's recording order (ascending: no frame times here)
        interaction = self.panel._interaction
        menu = interaction._mask_menu
        offered: list[list[str]] = []
        picked: list[str | None] = [None]

        def fake_menu(_parent, entries, **_kwargs):
            offered.append([label for label, available in entries if available])
            return picked[0]

        def right_click(x: float, y: float) -> list[str]:
            offered.clear()
            scene_pos = interaction._plot.vb.mapViewToScene(QPointF(x, y))
            with patch("lspr_imaging_app.panels.image.interaction.show_tool_context_menu", fake_menu), patch.object(interaction, "_in_view", return_value=True):
                interaction._click_select(None, scene_pos, Qt.MouseButton.RightButton)
            return offered[0] if offered else []

        cube = int(self.selection.current_cube())
        first, later = self.dataset.wavelengths_for_cube(cube)[:2]
        mask = np.zeros((64, 80), dtype=bool)
        mask[10:20, 10:20] = True
        self.mask.set_mask_change((cube, later), "persistent", mask)
        self.selection.set_wavelength(later)
        _pump_until(lambda: menu.on_mask_pixel(15.5, 15.5) and self.panel._current_wavelength() == later)
        _pump_until(lambda: extend in right_click(15.5, 15.5))  # the editor follows the frame once it is rendered
        self.assertIn(extend, right_click(15.5, 15.5))
        self.assertIsNone(self.mask.resolve_mask_source((cube, first)))

        picked[0] = extend
        right_click(15.5, 15.5)
        self.assertIsNotNone(self.mask.resolve_mask_source((cube, first)))
        picked[0] = None
        self.assertNotIn(extend, right_click(15.5, 15.5))  # it starts at the cube's first wavelength now
        undo_manager.undo()
        self.assertIsNone(self.mask.resolve_mask_source((cube, first)))

    def test_save_then_load_round_trips_the_current_mask(self) -> None:
        """"copy icons from mask to load/save mask as file" - Save writes
        whatever `resolve_mask_source` currently resolves at this frame;
        Load replaces the current frame/scope's mask with the file's
        content, through the real `image_tools.mask.io` PNG codec, not a
        mock of it."""
        self._load()
        mask = np.zeros((64, 80), dtype=bool)
        mask[5:9, 5:9] = True
        self.mask.set_mask_change((0, 500.0), "persistent", mask)

        destination = self.root / "exported_mask.png"
        with patch(
            "lspr_imaging_app.panels.image.mask_file_actions.QFileDialog.getSaveFileName",
            return_value=(str(destination), "PNG image (*.png)"),
        ):
            self.panel.ribbon.mask_tab._png_actions._save_button.click()
        self.assertTrue(destination.exists())

        self.mask.clear_all_masks()
        self.assertIsNone(self.mask.resolve_mask_source((0, 500.0)))

        with patch(
            "lspr_imaging_app.panels.image.mask_file_actions.QFileDialog.getOpenFileName",
            return_value=(str(destination), "Mask images (*.png *.bmp *.tif *.tiff)"),
        ):
            self.panel.ribbon.mask_tab._png_actions._load_button.click()
        _frame, resolved_mask, scope = self.mask.resolve_mask_source((0, 500.0))
        self.assertEqual(scope, "persistent")
        np.testing.assert_array_equal(resolved_mask, mask)

    def test_the_mask_tab_has_no_tool_picker_any_more(self) -> None:
        """2026-11-16: the Eraser and the "Manual edit" picker are gone; the Feature map is the one tool and has no picker to pick it from."""
        tab = self.panel.ribbon.mask_tab
        for retired in ("_edit_picker", "_edit_stack", "_edit_tool", "_grain_eraser", "_eraser_panel"):
            self.assertFalse(hasattr(tab, retired), retired)

    def test_the_removed_tools_are_in_the_selection_toolbar_instead(self) -> None:
        """2026-11-15: Histogram selection, Threshold, Local contrast -> "Select by value"; Morphology -> "Modify selection"; Draw -> the
        selection brush. Each is a button of the toolbar beside the image."""
        from lspr_imaging_app.selection import AreaSelectionMode

        toolbar = self.panel._selection_tools.toolbar
        for mode in (AreaSelectionMode.HISTOGRAM, AreaSelectionMode.THRESHOLD, AreaSelectionMode.CONTRAST):
            self.assertIsNotNone(toolbar.tool_button(mode))
        self.assertIsNotNone(toolbar.modify_button)
        self.assertIsNotNone(toolbar.tool_button(AreaSelectionMode.BRUSH))

    def test_disabled_action_buttons_keep_the_same_icon_color_as_enabled_ones(self) -> None:
        """"Not all +/- icons are same, you change only those in histogram selection. All other should be changed as well"
        (2026-10-02 maintainer request) - Qt grays a disabled QToolButton's icon by default; `action_button`
        (`mask_edit_common.py`) registers the identical full-color pixmap for both the Normal and Disabled icon modes, so this must hold
        for every button regardless of its current enabled state. Checked on the Selection group's Add (disabled until something is
        selected; the Feature map's own Apply button, used until 2026-11-23, is gone)."""
        from PyQt6.QtGui import QIcon

        apply_button = self.panel.ribbon.mask_tab.selection_actions.add_button
        self.assertFalse(apply_button.isEnabled())
        icon = apply_button.icon()
        normal_image = icon.pixmap(44, 44, QIcon.Mode.Normal).toImage()
        disabled_image = icon.pixmap(44, 44, QIcon.Mode.Disabled).toImage()
        self.assertEqual(normal_image, disabled_image)

    # -- histogram highlight overlay (2026-10-02, "Histogram" ribbon tab) ----

    def test_histogram_highlight_overlay_controls_live_in_the_view_tab(self) -> None:
        """The "View" tab (renamed from "Histogram" 2026-10-06; moved from first to after Background 2026-10-22) holds
        the controls, in its "Histogram" captioned group."""
        from lspr_imaging_app.panels.image.histogram_highlight_overlay_controls import (
            HistogramHighlightOverlayControls,
        )

        controls = self.panel.ribbon.view_tab.highlight_controls
        self.assertIsInstance(controls, HistogramHighlightOverlayControls)
        view_tab = self.panel.ribbon.view_tab
        # 2026-11-21: the icon is the switch (a left click); the colour and transparency are in the menu of its right-click.
        popup = view_tab.menu_for(view_tab.histogram_toggle).actions()[0].defaultWidget()
        self.assertTrue(popup.isAncestorOf(controls), "in the highlight's right-click menu")
        self.assertFalse(popup.isAncestorOf(view_tab.histogram_toggle), "the switch is the icon itself")
        mask_popup = view_tab.menu_for(view_tab.mask_toggle).actions()[0].defaultWidget()
        self.assertTrue(mask_popup.isAncestorOf(view_tab._mask_controls))
        masks_section = view_tab.layout().itemAt(4).widget()  # all, divider, image, divider, masks
        self.assertTrue(masks_section.isAncestorOf(view_tab.mask_toggle), "in the Masks section")

    def test_view_tab_mask_icons_mirror_the_mask_tab(self) -> None:
        view_controls = self.panel.ribbon.view_tab._mask_controls
        mask_controls = self.panel.ribbon.mask_tab.overlay_controls
        before = self.panel._mask_tint.visible
        view_controls._toggle_button.click()
        self.assertEqual(self.panel._mask_tint.visible, not before)
        self.assertEqual(mask_controls._toggle_button.isChecked(), not before)
        mask_controls._alpha_slider.setValue(37)
        self.assertEqual(view_controls._alpha_slider.value(), 37)
        self.assertAlmostEqual(self.panel._mask_tint.alpha, 0.37)

    def test_histogram_highlight_overlay_draws_the_chosen_color_over_selected_pixels(self) -> None:
        """The dataset's bright patch (`_write_dataset`: rows 28-32, cols
        38-42, ~4000-4200) isolated by a (3000, 5000) range - mirrors
        `test_mask_overlay_draws_the_chosen_color_over_masked_pixels`."""
        self._load()
        self.highlight_range.set_range(3000.0, 5000.0)
        _pump()

        self.assertTrue(self.panel._highlight_tint.item.isVisible())
        overlay = self.panel._highlight_tint.item.image
        self.assertEqual(overlay.shape, (64, 80, 4))
        color = self.panel._highlight_tint.color
        expected = (color.red(), color.green(), color.blue(), int(round(self.panel._highlight_tint.alpha * 255.0)))
        self.assertEqual(tuple(overlay[30, 40]), expected)
        self.assertEqual(tuple(overlay[0, 0]), (0, 0, 0, 0))

    def test_histogram_highlight_overlay_hides_when_toggled_off_and_returns_when_toggled_on(self) -> None:
        self._load()
        self.highlight_range.set_range(3000.0, 5000.0)
        _pump()
        self.assertTrue(self.panel._highlight_tint.item.isVisible())

        self.panel.ribbon.view_tab.highlight_controls._toggle_button.click()
        self.assertFalse(self.panel._highlight_tint.item.isVisible())

        self.panel.ribbon.view_tab.highlight_controls._toggle_button.click()
        self.assertTrue(self.panel._highlight_tint.item.isVisible())

    def test_histogram_highlight_overlay_hides_when_the_whole_image_falls_in_range(self) -> None:
        """A full-image selection (e.g. the range `HistogramPanel` seeds on
        first load, before the user narrows it) carries no information as a
        tint - same reasoning as the stable app's own fixed-sensor-range
        check, applied against the actual displayed image's range instead
        (see `TintOverlays.update_highlight`'s docstring)."""
        self._load()
        image = self.panel._current_display_image
        self.highlight_range.set_range(float(image.min()), float(image.max()))
        _pump()
        self.assertFalse(self.panel._highlight_tint.item.isVisible())

    def test_histogram_highlight_overlay_color_and_alpha_changes_redraw_without_a_new_render(self) -> None:
        """Cosmetic-only, like the mask overlay's own equivalent test: must
        not touch the async pixel-render pipeline."""
        self._load()
        self.highlight_range.set_range(3000.0, 5000.0)
        _pump()

        serial_before = self.panel._latest_serial
        new_color = QColor("#f472b6")
        self.panel.ribbon.view_tab.highlight_controls.color_changed.emit(new_color)
        self.panel.ribbon.view_tab.highlight_controls.alpha_changed.emit(0.3)

        self.assertEqual(self.panel._latest_serial, serial_before)
        overlay = self.panel._highlight_tint.item.image
        self.assertEqual(tuple(overlay[30, 40]), (new_color.red(), new_color.green(), new_color.blue(), 76))

    def test_histogram_highlight_overlay_updates_when_the_range_changes_with_no_new_render(self) -> None:
        """The other half of the shared-state symmetry
        `test_lspri_rewrite_histogram_panel.py` already pins from the
        Histogram-panel side: a plain `HighlightRangeModule.set_range` call
        (what a drag on the Histogram plot ultimately does) must redraw this
        overlay too, with no reference to `HistogramPanel` anywhere in
        `ImagePanel`."""
        self._load()
        serial_before = self.panel._latest_serial
        self.highlight_range.set_range(3000.0, 5000.0)
        self.assertEqual(self.panel._latest_serial, serial_before)
        self.assertTrue(self.panel._highlight_tint.item.isVisible())

    def test_play_config_fields_describe_what_is_switched_on(self) -> None:
        """The `c_*` tags the Play log records carry (`playback.window` / `playback.summary`): a log of a Play
        run says which overlays each second was drawn with."""
        self._load()
        fields = self.panel._play_config_fields()
        self.assertEqual(
            set(fields),
            {
                "c_target_fps", "c_speed", "c_rois", "c_sample", "c_reference", "c_labels", "c_group_labels",
                "c_landmarks", "c_mask", "c_highlight", "c_background", "c_bg_estimate", "c_thin",
                "c_ov_hits", "c_ov_misses", "c_ov_states", "c_ov_mb",
            },
        )
        self.assertFalse(fields["c_background"])
        self.assertFalse(fields["c_labels"])
        self.assertFalse(fields["c_mask"])
        self.assertGreater(fields["c_target_fps"], 0.0)
        self.panel.canvas.roi_overlay.labels_visible = True
        self.panel.canvas.roi_overlay.reference.visible = False
        changed = self.panel._play_config_fields()
        self.assertTrue(changed["c_labels"])
        self.assertFalse(changed["c_reference"])
        self.highlight_range.set_range(3000.0, 5000.0)
        self.assertTrue(self.panel._play_config_fields()["c_highlight"])

    # -- overlay layer cache (overlay_cache.py): the same wavelength shows the same overlay in every cube ---------------

    def _step_overlay(self, cube: int, wavelength: float) -> None:
        """What the slideshow does per frame for the overlay: select the frame, run the per-frame redraw, paint once. The view is
        held still (no picture is kept for `SETTLE_MS` after a pan / zoom, and loading the dataset just set the view range)."""
        self.panel.canvas.roi_overlay.layers._view_settled()
        self.selection.set_cube(cube)
        self.selection.set_wavelength(wavelength)
        self.panel._draw_roi_overlay(only_if_changed=True)
        self.panel.canvas.view.grab()  # a paint: this is where a picture is made and kept

    def _chromatic_shifts(self):
        """`affine_for` patched to a different shift per wavelength (like a chromatic correction)."""
        shifts = {w: np.array([[1.0, 0.0, 1.5 * index], [0.0, 1.0, -index]]) for index, w in enumerate((500.0, 550.0, 600.0))}
        return patch.object(self.chromatic, "affine_for", side_effect=lambda frame: shifts[frame[1]])

    def test_the_overlay_is_drawn_once_per_wavelength_and_reused_for_every_cube(self) -> None:
        self._load()
        self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        wavelengths = (500.0, 550.0, 600.0)
        shifts = {w: np.array([[1.0, 0.0, 1.5 * index], [0.0, 1.0, -index]]) for index, w in enumerate(wavelengths)}
        layers = self.panel.canvas.roi_overlay.layers
        with patch.object(self.chromatic, "affine_for", side_effect=lambda frame: shifts[frame[1]]):
            with patch.object(self.panel.canvas.roi_overlay, "draw", wraps=self.panel.canvas.roi_overlay.draw) as draw:
                for _lap in range(2):  # the first lap(s) make the pictures
                    for wavelength in wavelengths:
                        self._step_overlay(0, wavelength)
                made = draw.call_count
                self.assertGreaterEqual(made, 3)
                self.assertLessEqual(made, 6)
                self.assertEqual(layers.cached_states, 3)
                for wavelength in wavelengths:  # another cube, the same wavelengths: no re-draw at all
                    self._step_overlay(1, wavelength) if wavelength != 550.0 else self._step_overlay(0, wavelength)
                self.assertEqual(draw.call_count, made, "a cached overlay state was drawn again")
        self.assertGreater(layers.hits, 0)

    def test_a_forced_overlay_redraw_is_cached_again_once_it_holds(self) -> None:
        """2026-12-16 (`docs/image_panel_perf_audit_2026-12-16.md` finding 1): after a ROI click or edit the overlay was painted directly
        at every repaint (marching ants, cursor readout) until two frame steps; now it is cached once it has held for `SETTLE_MS`."""
        from PyQt6.QtTest import QTest

        from lspr_imaging_app.panels.image.overlay_cache import SETTLE_MS

        self._load()
        self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        layers = self.panel.canvas.roi_overlay.layers
        self.panel._draw_roi_overlay()  # what a ROI click, edit or style change runs
        self.assertTrue(layers.settle_pending)
        self.panel.canvas.view.grab()
        self.assertEqual(layers.cached_states, 0, "not before it has held")
        QTest.qWait(SETTLE_MS + 150)
        self.panel.canvas.view.grab()
        self.assertEqual(layers.cached_states, 1)

    def test_a_roi_timeline_does_not_make_every_cube_a_new_overlay_state(self) -> None:
        """testing12: three ROIs with ONE persistent change (cube 79 of 314) made the overlay cache treat every cube as a
        different state (the cube number was in the key whenever any timeline existed): 0 hits, memory full of useless pictures."""
        self._load()
        roi_id = self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.roi_toolbox.move_roi(roi_id, 44.0, 33.0, cube=0, scope="persistent")  # a timeline exists, with one change
        self.assertTrue(self.roi_toolbox.has_timeline())
        self.assertEqual(self.roi_toolbox.geometry_segment(0), self.roi_toolbox.geometry_segment(1))
        layers = self.panel.canvas.roi_overlay.layers
        with self._chromatic_shifts():
            with patch.object(self.panel.canvas.roi_overlay, "draw", wraps=self.panel.canvas.roi_overlay.draw) as draw:
                for _lap in range(2):
                    for wavelength in (500.0, 550.0, 600.0):
                        self._step_overlay(0, wavelength)
                made = draw.call_count
                for wavelength in (500.0, 600.0):  # cube 1 has no 550 nm: the same overlay states, another cube
                    self._step_overlay(1, wavelength)
                self.assertEqual(draw.call_count, made, "the overlay was drawn again for another cube of the same geometry")
        self.assertGreater(layers.hits, 0)
        self.assertEqual(layers.cached_states, 3)

    def test_editing_a_roi_drops_the_cached_overlay(self) -> None:
        self._load()
        roi_id = self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        layers = self.panel.canvas.roi_overlay.layers
        with self._chromatic_shifts():
            for _lap in range(2):
                for wavelength in (500.0, 550.0, 600.0):
                    self._step_overlay(0, wavelength)
            self.assertGreater(layers.cached_states, 0)
            self.roi_toolbox.set_roi_colors((roi_id,), "#112233")  # a ROI edit bumps the revision: a new epoch
            self._step_overlay(0, 500.0)
            self.assertEqual(layers.cached_states, 0)
            self.assertIn("#112233", self.panel.canvas.roi_overlay.sample_circles.colors())

    def test_a_forced_redraw_starts_the_cache_afresh(self) -> None:
        self._load()
        self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        layers = self.panel.canvas.roi_overlay.layers
        with self._chromatic_shifts():
            for _lap in range(2):
                for wavelength in (500.0, 550.0, 600.0):
                    self._step_overlay(0, wavelength)
            self.assertGreater(layers.cached_states, 0)
            self.panel._draw_roi_overlay()  # what a style / label / group-label change calls
            self.assertEqual(layers.cached_states, 0)

    def test_tool_info_and_cursor_icon_match_the_bars_other_icons(self) -> None:
        """"make cursor and i icon same as other icons in the bar" (maintainer
        request). The "i" icon still shares `style_bar_icon_button`'s look with
        Select/Add ROI. The cursor toggle now sits in "General" and uses the
        ribbon's 28px icon size (same as the area-selection picker beside it,
        2026-10-03); it is fixed-width now, since its live text left the button."""
        from lspr_ui import transparent_icon_button_stylesheet

        from lspr_imaging_app.panels.image.canvas_tools import _BUTTON_SIZE, _ICON_SIZE
        from lspr_imaging_app.panels.image.general_group import BUTTON_SIZE, ICON_SIZE

        info = self.panel.ribbon.tool_info
        self.assertEqual(info.height(), _BUTTON_SIZE)
        self.assertEqual(info.width(), _BUTTON_SIZE)
        self.assertEqual(info.iconSize().width(), _ICON_SIZE)
        self.assertEqual(info.styleSheet(), transparent_icon_button_stylesheet())
        cursor = self.panel.tab_tools.cursor_overlay.icon_label
        self.assertEqual((cursor.width(), cursor.height()), (BUTTON_SIZE, BUTTON_SIZE))
        self.assertEqual(cursor.iconSize().width(), ICON_SIZE)

    def test_top_bar_sits_above_the_view_with_a_bottom_border(self) -> None:
        """"make there a bo[r]der on the bottom to separate it from the
        image area" (maintainer request) - the seam belongs to the shared
        top bar now, not the old per-strip borders `CanvasToolsBar` and the
        cursor icon used to draw."""
        outer_layout = self.panel.layout()
        canvas_column = None
        for i in range(outer_layout.count()):
            sub_layout = outer_layout.itemAt(i).layout()
            if sub_layout is not None and sub_layout.indexOf(self.panel.ribbon) != -1:
                canvas_column = sub_layout
                break
        self.assertIsNotNone(canvas_column)
        # Since 2026-11-14 the view sits in a row with the selection toolbar, below the top bar (the row is the side rails' widget since 2026-11-22).
        self.assertTrue(self.panel.side_rails.isAncestorOf(self.panel.canvas.view))
        self.assertLess(canvas_column.indexOf(self.panel.ribbon), canvas_column.indexOf(self.panel.side_rails))
        style = self.panel.ribbon.styleSheet()
        self.assertIn("border: none", style)
        self.assertNotIn("border-bottom", style)  # the edge line under the top ribbon was removed, 2026-10-18

    def test_the_tool_ribbon_dividers_span_the_icons_not_the_captions(self) -> None:
        """Maintainer (2026-10-18): the | between the groups of the top ribbon ran the full row height, caption
        included, so its centre sat ~11 px below the icons'. Now each line is as tall as an icon button and
        starts where the icon row starts - in every tab."""
        from lspr_imaging_app.panels.image.tool_ribbon import ImageToolRibbon
        from lspr_imaging_app.panels.ribbon_group import RibbonSeparator

        self._load()
        ribbon = self.panel.findChild(ImageToolRibbon)
        self.panel.resize(1400, 400)
        self.panel.show()
        try:
            def extent(widget, top: int, bottom: int) -> tuple[int, int]:  # a y-range of `widget`, in the ribbon's coordinates
                return (
                    ribbon.mapFromGlobal(widget.mapToGlobal(QPoint(0, top))).y(),
                    ribbon.mapFromGlobal(widget.mapToGlobal(QPoint(0, bottom))).y(),
                )

            def first_icon(page):
                icons = [
                    b for b in page.findChildren(QtWidgets.QToolButton)
                    if b.isVisibleTo(page) and b.text() == "" and not b.icon().isNull() and b.height() >= 20
                ]
                return icons[0]

            checked = 0
            for index, name in enumerate(ribbon._category_names):
                ribbon.set_category(name)
                _pump(0.1)
                page = ribbon._stack.widget(index)
                icon_top, icon_bottom = extent(first_icon(page), 0, first_icon(page).height())
                separators = [s for s in page.findChildren(RibbonSeparator) if s.isVisibleTo(page)]
                self.assertTrue(separators, f"{name}: the tab has dividers")
                for separator in separators:
                    top, bottom = separator.line_span()
                    line = extent(separator, top, bottom)
                    self.assertEqual(line[1] - line[0], icon_bottom - icon_top, f"{name}: as tall as an icon button")
                    self.assertAlmostEqual(line[0], icon_top, delta=1, msg=f"{name}: starts where the icons start")
                    checked += 1
            self.assertGreaterEqual(checked, 6)
        finally:
            self.panel.hide()

    def test_the_ribbons_scroll_instead_of_setting_the_panels_minimum_width(self) -> None:
        """2026-10-24, maintainer request: the Image panel can be made narrower than its ribbon rows. The panel's own minimum
        is no longer the ribbons' (it was ~760 px); a narrow panel scrolls the ribbon with an arrow at each edge and
        choosing a tab brings it into view."""
        from PyQt6.QtCore import QPoint

        self.assertLess(self.panel.minimumSizeHint().width(), 250)
        self.panel.resize(380, 600)
        self.panel.show()
        _pump(0.2)
        top, slider = self.panel.ribbon.drawer.ribbon, self.panel.navigation.ribbon_drawer.ribbon
        self.assertTrue(top.is_overflowing())
        self.assertTrue(slider.is_overflowing())
        ribbon = self.panel.ribbon.tool_ribbon
        last_tab = ribbon.tab_button(ribbon._category_names[-1])
        ribbon.set_category(ribbon._category_names[-1])
        _pump(0.2)
        viewport = top._area.viewport()
        left = last_tab.mapTo(viewport, QPoint(0, 0)).x()
        self.assertGreaterEqual(left, 0)
        self.assertLessEqual(left + last_tab.width(), viewport.width())
        self.panel.resize(1500, 600)  # room again: no arrows
        _pump(0.2)
        self.assertFalse(top.is_overflowing())
        self.panel.hide()

    def test_the_top_ribbon_takes_all_the_room_the_bar_has_and_scrolls_only_when_the_panel_is_really_too_narrow(self) -> None:
        """2026-10-29, maintainer report: on a wide panel the ribbon scrolled (arrows) with half of the bar empty. The bar gave the ribbon only its own natural
        width (a stretch after it took the rest), so a ribbon that was allocated a little too little showed arrows beside an empty bar. The drawer now takes the
        bar's spare room: the ribbon's width is the bar's, and it scrolls only when the panel really is narrower than its row."""
        self.panel.resize(2000, 600)
        self.panel.show()
        _pump(0.3)
        drawer, top = self.panel.ribbon.drawer, self.panel.ribbon.drawer.ribbon
        try:
            for name in self.panel.ribbon.tool_ribbon._category_names:
                self.panel.ribbon.tool_ribbon.set_category(name)
                _pump(0.1)
                self.assertGreater(drawer.width(), 1500, f"{name}: the drawer fills the bar up to the info icon, not just as wide as its row")
                self.assertFalse(top.is_overflowing(), f"{name}: ribbon {top.width()} px wide, its row needs {top.content.minimumSizeHint().width()} px")
                # the "i" icon sits right after the ribbon, at the end of the bar (no empty stretch between them)
                self.assertLessEqual(self.panel.ribbon.tool_info.geometry().left() - drawer.geometry().right(), 12, name)
            self.panel.ribbon.tool_ribbon.set_category("ROIs")
            self.panel.resize(700, 600)  # a panel that really is too narrow for the row scrolls
            _pump(0.3)
            self.assertTrue(top.is_overflowing())
            self.panel.resize(2000, 600)  # and is whole again when there is room
            _pump(0.3)
            self.assertFalse(top.is_overflowing())
        finally:
            self.panel.hide()

    def test_double_click_on_empty_space_rolls_the_tool_ribbon_up_and_the_handle_rolls_it_down(self) -> None:
        """2026-10-16, maintainer request: the top ribbon rolls up like the slider ribbon,
        leaving just a "..." handle (the "i" icon goes with the ribbon), remembered across
        restarts; buttons keep their own double-clicks."""
        from lspr_imaging_app.panels.ui_state import UiStateStore

        drawer = self.panel.ribbon.drawer
        store = UiStateStore()
        self.panel.restore_ui_state(store)
        self.panel.show()
        _pump(0.1)
        self.assertTrue(drawer.is_expanded())
        self.assertTrue(drawer._handle.isHidden())  # no handle while the ribbon is shown
        full_height = self.panel.ribbon.height()
        # A double-click on a tab button is the button's own: nothing rolls up.
        QTest.mouseDClick(self.panel.ribbon.tool_ribbon._tab_buttons[0], Qt.MouseButton.LeftButton)
        _pump(0.3)
        self.assertTrue(drawer.is_expanded())
        # Empty space inside the ribbon (under the "General" group; the event reaches the bar).
        ribbon = self.panel.ribbon.tool_ribbon
        QTest.mouseDClick(ribbon, Qt.MouseButton.LeftButton, pos=QPoint(3, ribbon.height() - 3))
        _pump(0.4)  # the roll-up is animated
        self.assertFalse(drawer.is_expanded())
        self.assertTrue(drawer.ribbon.isHidden())  # the scrolling wrapper that holds the ribbon
        self.assertFalse(drawer._handle.isHidden())
        self.assertTrue(self.panel.ribbon.tool_info.isHidden())
        self.assertLess(self.panel.ribbon.height(), full_height // 2)
        self.assertIs(store.get("image/top_ribbon_open"), False)
        drawer._handle.click()
        _pump(0.4)
        self.assertTrue(drawer.is_expanded())
        self.assertFalse(drawer.ribbon.isHidden())
        self.assertFalse(self.panel.ribbon.tool_info.isHidden())
        self.assertTrue(drawer._handle.isHidden())
        self.assertGreaterEqual(self.panel.ribbon.height(), full_height - 2)
        self.assertIs(store.get("image/top_ribbon_open"), True)
        # The bar's own empty margin works too, and a saved "rolled up" state comes back without animating.
        QTest.mouseDClick(self.panel.ribbon, Qt.MouseButton.LeftButton, pos=QPoint(1, 1))
        _pump(0.4)
        self.assertFalse(drawer.is_expanded())
        store.set("image/top_ribbon_open", True)
        self.panel.restore_ui_state(store)
        self.assertTrue(drawer.is_expanded())
        store.set("image/top_ribbon_open", False)
        self.panel.restore_ui_state(store)
        self.assertFalse(drawer.is_expanded())
        self.panel.hide()


class RewriteImagePanelViewportPersistenceTest(unittest.TestCase):
    """Regression tests for the viewport (pan/zoom) restore-on-launch feature
    (2026-09-30, maintainer request: "image area, position... should be
    restorable during app launch"). `AppSettings.image_view_*` /
    `ImagePanel(initial_view_range=...)` / `view_range_changed` ->
    `app_rewrite.py`'s `_persist` wiring - see
    `test_lspri_rewrite_visual_settings_restore.py` for the full round trip
    through `build_main_window`."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.dataset_model = _write_dataset(self.root)
        self.dataset = DatasetModule()

    def tearDown(self) -> None:
        self.panel._renderer.stop()
        _destroy(self.panel)
        self._tmp.cleanup()

    def _build_panel(self, *, initial_view_range=None) -> "ImagePanel":
        panel = ImagePanel(
            self.dataset, GeometryModule(), MaskModule(), ChromaticModule(),
            BackgroundModule(), RoiToolbox(), SelectionModule(), ActiveToolModule(),
            ReferenceFrameModule(), HighlightRangeModule(),
            mask_scope=MaskScopeModule(), initial_view_range=initial_view_range,
        )
        self.panel = panel
        panel.resize(400, 280)
        panel.show()
        return panel

    @staticmethod
    def _center(lo: float, hi: float) -> float:
        return (lo + hi) / 2.0

    def test_no_saved_range_leaves_pyqtgraph_auto_range_in_charge(self) -> None:
        """First-ever launch (or an older settings file predating this
        field): `initial_view_range=None` must not call `setRange` at all -
        only pin that the panel still renders normally."""
        panel = self._build_panel(initial_view_range=None)
        self.dataset.load_dataset(self.dataset_model)
        _pump()
        self.assertTrue(panel._view_range_restored)
        self.assertIsNotNone(panel.canvas.image_item.image)

    def test_a_saved_range_is_applied_after_the_first_render(self) -> None:
        """`setAspectLocked(True)` (panel.py's `_build_ui`) means an exact
        `setRange(..., padding=0)` can end up slightly wider than requested
        on whichever axis needs to grow to match the ViewBox's actual screen
        pixel aspect - it never shrinks or re-centers, though (confirmed
        empirically: same center, span >= requested). So this pins the two
        things a restore actually promises - the *requested* center, and a
        span no smaller than requested - rather than exact pixel bounds,
        which the aspect lock makes environment-dependent."""
        # The full auto-fit in a panel of this very size, measured first (2026-10-16): how wide a span the aspect lock
        # produces depends on how much canvas height the chrome (ribbons, slider rows) leaves in this small panel, and
        # every added row used to need a new absolute bound below (260 -> 400 -> 600). Relative to this it cannot drift.
        baseline = self._build_panel(initial_view_range=None)
        self.dataset.load_dataset(self.dataset_model)
        _pump()
        full_x_range = baseline.canvas.plot.vb.viewRange()[0]
        full_span = full_x_range[1] - full_x_range[0]
        baseline._renderer.stop()
        baseline.close()
        self.dataset = DatasetModule()
        panel = self._build_panel(initial_view_range=((5.0, 45.0), (2.0, 30.0)))
        self.dataset.load_dataset(self.dataset_model)
        _pump()
        x_range, y_range = panel.canvas.plot.vb.viewRange()
        self.assertAlmostEqual(self._center(*x_range), 25.0, delta=0.5)
        self.assertAlmostEqual(self._center(*y_range), 16.0, delta=0.5)
        self.assertGreaterEqual(x_range[1] - x_range[0], 39.5)
        self.assertGreaterEqual(y_range[1] - y_range[0], 27.5)
        # And clearly not the full-image auto-fit - proof this is the
        # restored range, not the pre-existing default. The bound was 70.0
        # before the Image panel's top bar grew a second ribbon row
        # (`tool_ribbon.py`, 2026-09-30), then 150.0 once that row's own
        # height grew further, then 160.0 when `TransformsSection.ROW_HEIGHT`
        # grew 36px -> 50px (2026-10-02, Rotation/Flip/Crop/Calibrate each
        # becoming their own captioned group). This is a third bump, to
        # 180.0: observed value drifted again to 168.24, but
        # `tool_ribbon.py`'s `_ROW_HEIGHT` is `max()` of three terms (canvas
        # tools bar, TransformsSection, a 42px literal) - none depend on the
        # Mask tab content changed this round (icon colors, the "Manual
        # edit" label's wrapping), so this one bump is most likely test-order/
        # font-metric variance rather than a real further shrink of the
        # toolbar. A real auto-fit on this fixture is ~200, measured
        # directly - 180 keeps real headroom against that while still being
        # nowhere near it, not pinned to the exact pixel geometry of one
        # particular toolbar height (same reasoning as the earlier bumps).
        self.assertLess(x_range[1] - x_range[0], 0.7 * full_span)  # was an absolute bound; on 2026-10-16 the ROI row pushed the restored span to 442 px, over the old 400. History of the absolute bound: 260 -> 400, 2026-10-14: the slider ribbon (~36 px) takes canvas height in this 280 px panel and the aspect lock turns less height into more x span; measured: restored span 302 vs full auto-fit 830 (ratio 0.36, was 0.37), so it is still clearly the restored range. 190 -> 260, 2026-10-04: the new "Chromatic Corrections" tab label widens the tab strip (the ribbon's minimum width) and so the canvas; measured here: restored span 203 vs full auto-fit 550, so it is still clearly the restored range

    def test_the_saved_range_is_never_reapplied_on_a_later_frame_change(self) -> None:
        """Restoring must be a one-shot: navigating to a different frame
        after restore must not snap the view back, or the user could never
        actually zoom/pan during the session."""
        panel = self._build_panel(initial_view_range=((5.0, 45.0), (2.0, 30.0)))
        self.dataset.load_dataset(self.dataset_model)
        _pump()
        panel.canvas.plot.vb.setRange(xRange=(0.0, 80.0), yRange=(0.0, 64.0), padding=0.0)
        panel._selection.set_wavelength(550.0)
        _pump()
        x_range, _ = panel.canvas.plot.vb.viewRange()
        # Moved to (roughly) the manual target's own center, not snapped
        # back to the restored range's center (25.0).
        self.assertAlmostEqual(self._center(*x_range), 40.0, delta=2.0)

    def test_panning_emits_view_range_changed_after_the_debounce(self) -> None:
        panel = self._build_panel(initial_view_range=None)
        self.dataset.load_dataset(self.dataset_model)
        _pump()
        received: list[tuple[float, float, float, float]] = []
        panel.view_range_changed.connect(lambda *args: received.append(args))
        panel.canvas.plot.vb.setRange(xRange=(10.0, 50.0), yRange=(5.0, 40.0), padding=0.0)
        _pump(1.0)  # longer than _VIEW_RANGE_PERSIST_DEBOUNCE_MS
        self.assertTrue(received)
        x_min, x_max, y_min, y_max = received[-1]
        self.assertAlmostEqual(self._center(x_min, x_max), 30.0, delta=0.5)
        self.assertAlmostEqual(self._center(y_min, y_max), 22.5, delta=0.5)
        self.assertGreaterEqual(x_max - x_min, 39.5)
        self.assertGreaterEqual(y_max - y_min, 34.5)


if __name__ == "__main__":
    unittest.main()

"""End-to-end tests for the Image panel's "Corrections" (formerly Chromatic) tab.

A real `QApplication` built in-process, never `.exec()`; real widgets; real
TIFF files (synthetic dark-disk sweep with a known chromatic transform, see
`tests/_lspri_chromatic_synthetic.py`); driven by direct `.click()`/signal
calls, no screen coordinates. The run happens on the real background thread
and the result lands on the GUI thread, like in the app.

Pinned here: the run -> progress -> result -> module state chain, the
Default/Detailed switch, the Apply switch really changing what consumers see,
one undo step, a readable failure, and cancellation.
"""

from __future__ import annotations

import gc
import sys
import tempfile
import time
import unittest
from pathlib import Path

from PyQt6 import QtWidgets
from PyQt6.QtCore import QCoreApplication, QEvent, Qt

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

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
        MaskModule,
        MaskScopeModule,
    )
    from lspr_imaging_app.panels.image import ImagePanel
    from lspr_imaging_app.panels.image.chromatic_tab import ChromaticUiValues
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.roi.overlay_geometry import CELL_OFFSET
    from lspr_imaging_app.selection import HighlightRangeModule, ReferenceFrameModule, SelectionModule
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from tests import _lspri_chromatic_synthetic as synth  # noqa: E402


def _pump_until(condition, timeout: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        _APP.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


def _write_dataset(root: Path, blank: bool = False, cubes: tuple[int, ...] = (0, 1)) -> ImageDataset:
    records = []
    for cube in cubes:
        for wavelength in synth.WAVELENGTHS:
            path = root / f"c{cube}_w{int(wavelength)}.tif"
            frame = np.full(synth.SHAPE, 40000.0, dtype=np.float32) if blank else synth.make_frame(wavelength, seed=cube)
            tifffile.imwrite(str(path), frame)
            records.append(ImageRecord(key=ImageKey(wavelength_nm=wavelength, spectral_cube_index=cube), path=path))
    return ImageDataset(folder=root, records=records, source_format="image_stack")


class ChromaticTabTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.dataset = DatasetModule()
        self.geometry = GeometryModule()
        self.chromatic = ChromaticModule()
        self.reference_frame = ReferenceFrameModule()
        self.panel = ImagePanel(
            self.dataset, self.geometry, MaskModule(), self.chromatic, BackgroundModule(), RoiToolbox(),
            SelectionModule(), ActiveToolModule(), self.reference_frame, HighlightRangeModule(),
            mask_scope=MaskScopeModule(),
        )
        self.tab = self.panel.ribbon.chromatic_tab
        self.reference_frame.set_manual_frame(0, synth.REFERENCE_NM)
        self.reference_frame.set_mode("manual")

    def tearDown(self) -> None:
        self.panel._chromatic_auto.shutdown()
        self.panel._renderer.stop()
        # Destroy the panel now, here, in order. Left alone (it was) the panels of all earlier tests wait for the cyclic garbage
        # collector's first full pass and are destroyed in one go in the middle of a later test's event loop, which crashes Qt natively
        # (the known "many panels GC'd at once" crash class; with the collector off this file never crashed, and a one-line change
        # elsewhere in the app moved it from 0 to ~50 % of the runs; 2026-10-18).
        self.panel.hide()
        self.panel.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        _APP.processEvents()
        gc.collect()
        self._tmp.cleanup()

    def _load(self, blank: bool = False, cubes: tuple[int, ...] = (0, 1)) -> None:
        self.dataset.load_dataset(_write_dataset(self.root, blank=blank, cubes=cubes))
        _pump_until(lambda: self.panel.canvas.image_item.image is not None, 10.0)

    def _run_and_wait(self) -> None:
        self.tab.run_button().click()
        self.assertTrue(self.panel._chromatic_auto.is_running())
        self.assertTrue(_pump_until(lambda: not self.panel._chromatic_auto.is_running()))
        _APP.processEvents()

    # -- the tab exists and starts idle ---------------------------------------

    def test_tab_is_in_the_ribbon_and_idle_without_a_dataset(self) -> None:
        ribbon = self.panel.ribbon.tool_ribbon
        self.assertIn("Corrections", ribbon._category_names)
        button = ribbon._tab_buttons[ribbon._category_names.index("Corrections")]
        self.assertIn("Image corrections", button.toolTip())  # short label, full name in the tooltip
        self.assertFalse(self.tab.run_button().isEnabled())
        self.assertIn("Load a dataset", self.tab.status_text())

    def test_the_position_check_sits_in_this_tab_and_not_in_the_analysis_tab(self) -> None:
        """One Corrections tab holds both: the chromatic groups (by wavelength) and the position group (by time) (2026-12-06)."""
        group = self.panel.ribbon.position_group
        self.assertTrue(self.tab.isAncestorOf(group))
        self.assertFalse(self.panel.ribbon.analysis_tab.isAncestorOf(group))
        self.assertFalse(hasattr(self.panel.ribbon.analysis_tab, "position_button"))

    def test_one_chromatic_group_and_settings_on_run_right_click(self) -> None:
        """2026-12-15: one group, view toggles first, then Run, Clear, wand; no gear button, the settings are Run's right-click menu."""
        tab = self.tab
        row = [tab.show_button(), tab.scope_button(), tab.run_button(), tab.clear_button(), tab.apply_button()]
        parent = row[0].parentWidget()
        self.assertTrue(all(button.parentWidget() is parent for button in row))
        xs = [parent.layout().indexOf(button) for button in row]
        self.assertEqual(xs, sorted(xs))
        self.assertEqual(tab.run_button().contextMenuPolicy(), Qt.ContextMenuPolicy.CustomContextMenu)
        self.assertTrue(tab.settings_menu().isAncestorOf(tab.popover()))
        self.assertFalse(hasattr(tab, "_gear_button"))

    def test_default_and_detailed_switch_set_the_values(self) -> None:
        pop = self.tab.popover()
        self.assertEqual((pop.landmark_count(), pop.stride()), (15, 3))
        self.assertEqual(pop.switch().choice(), "Default")
        pop.switch().button("Detailed").click()
        self.assertEqual((pop.landmark_count(), pop.stride()), (32, 1))
        pop._stride.setValue(2)  # a hand edit leaves neither preset selected
        self.assertIsNone(pop.switch().choice())
        pop.switch().button("Default").click()
        self.assertEqual((pop.landmark_count(), pop.stride()), (15, 3))

    # -- a real run ----------------------------------------------------------------

    def test_run_fits_the_true_correction_and_it_is_one_undo_step(self) -> None:
        self._load()
        pop = self.tab.popover()
        pop._count.setValue(12)
        pop._stride.setValue(2)
        self._run_and_wait()

        self.assertIn("landmarks", self.tab.status_text())
        self.assertIn("fit error", self.tab.status_text())
        self.assertTrue(self.chromatic.settings().chromatic_correction_enabled)
        self.assertGreaterEqual(len(self.chromatic.models()), len(synth.WAVELENGTHS))

        # The fitted correction moves a point the way the true optics did (cube 1 too: the model is static).
        point = np.array([[250.0, 140.0]])
        for cube in (0, 1):
            matrix = self.chromatic.affine_for((cube, 600.0))
            got = (point @ matrix[:, :2].T + matrix[:, 2])[0]
            expected = synth.transform(point, 600.0)[0]
            self.assertLess(float(np.hypot(*(got - expected))), 0.4)

        self.assertEqual(undo_manager.undo_label, "Automatic chromatic correction")
        undo_manager.undo()
        self.assertEqual(self.chromatic.models(), ())
        self.assertFalse(self.chromatic.settings().chromatic_correction_enabled)

    def test_the_apply_switch_changes_what_consumers_see(self) -> None:
        self._load()
        self.tab.popover()._count.setValue(12)
        self._run_and_wait()
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.assertFalse(np.allclose(self.chromatic.affine_for((0, 600.0)), identity))
        self.tab.apply_button().setChecked(False)
        self.assertTrue(np.allclose(self.chromatic.affine_for((0, 600.0)), identity))
        self.tab.apply_button().setChecked(True)
        self.assertFalse(np.allclose(self.chromatic.affine_for((0, 600.0)), identity))

    def test_landmark_overlay_shows_and_hides(self) -> None:
        self._load()
        self.tab.popover()._count.setValue(12)
        self._run_and_wait()
        self.panel.canvas.decorations.draw_landmarks()
        self.assertEqual(len(self.panel.canvas.landmark_fitted_item.data), 12)
        self.assertEqual(len(self.panel.canvas.landmark_observed_item.data), 12)  # 550 nm was tracked
        self.tab.show_button().setChecked(False)
        _APP.processEvents()
        self.panel.canvas.decorations.draw_landmarks()
        self.assertEqual(len(self.panel.canvas.landmark_fitted_item.data), 0)

    def test_view_group_holds_the_overlay_toggles_and_scope_switches_modes(self) -> None:
        self._load()
        self.tab.popover()._count.setValue(12)
        self._run_and_wait()
        # Current wavelength: 12 fitted dots, 12 estimated crosses (550 nm was tracked), and a line per cross to its dot.
        self.panel.canvas.decorations.draw_landmarks()
        self.assertEqual(len(self.panel.canvas.landmark_fitted_item.data), 12)
        self.assertEqual(len(self.panel.canvas.landmark_observed_item.data), 12)
        self.assertGreater(len(self.panel.canvas.landmark_line_item.getData()[0]), 0)
        # Every wavelength at once: a fitted dot per landmark per wavelength (many colours), crosses where tracked, path lines.
        self.tab.scope_button().setChecked(True)
        _APP.processEvents()
        self.panel.canvas.decorations.draw_landmarks()
        self.assertEqual(len(self.panel.canvas.landmark_fitted_item.data), 12 * len(synth.WAVELENGTHS))
        self.assertEqual(len(self.panel.canvas.landmark_observed_item.data), len(self.chromatic.landmarks()))
        colours = {brush.color().name() for brush in self.panel.canvas.landmark_fitted_item.data["brush"]}
        self.assertEqual(len(colours), len(synth.WAVELENGTHS))
        # Hiding landmarks disables the scope switch and empties the overlay.
        self.tab.show_button().setChecked(False)
        self.assertFalse(self.tab.scope_button().isEnabled())
        self.panel.canvas.decorations.draw_landmarks()
        self.assertEqual(len(self.panel.canvas.landmark_fitted_item.data), 0)

    def test_with_the_correction_on_each_landmark_converges_to_one_point(self) -> None:
        """The overlay is a check of the correction: switched on, landmarks are
        shown corrected, so every wavelength's dot lands on the same spot and the
        tracked crosses scatter only by the fit error; switched off, the raw
        chromatic shift (a streak per landmark) is shown."""
        self._load()
        self.tab.popover()._count.setValue(12)
        self._run_and_wait()
        self.tab.scope_button().setChecked(True)
        _APP.processEvents()
        count, wavelengths = 12, len(synth.WAVELENGTHS)

        def spreads() -> tuple[float, float]:
            self.panel.canvas.decorations.draw_landmarks()
            dots = self.panel.canvas.landmark_fitted_item.data
            dots = np.column_stack([dots["x"], dots["y"]]).reshape(wavelengths, count, 2)
            crosses = self.panel.canvas.landmark_observed_item.data
            crosses = np.column_stack([crosses["x"], crosses["y"]]).reshape(-1, count, 2)
            widest = lambda arr: float(np.max(np.hypot(*(arr - arr.mean(axis=0)).transpose(2, 0, 1))))  # noqa: E731
            return widest(dots), widest(crosses)

        self.assertTrue(self.chromatic.settings().chromatic_correction_enabled)
        dot_spread, cross_spread = spreads()
        self.assertLess(dot_spread, 1e-6)  # exactly one point per landmark
        self.assertLess(cross_spread, 0.5)  # the fit error, well under a pixel
        self.tab.apply_button().setChecked(False)
        _APP.processEvents()
        dot_spread, cross_spread = spreads()
        self.assertGreater(dot_spread, 1.0)  # raw: the chromatic shift is visible
        self.assertGreater(cross_spread, 1.0)
        self.tab.apply_button().setChecked(True)
        _APP.processEvents()
        self.assertLess(spreads()[0], 1e-6)

    def test_landmarks_are_drawn_on_the_features_they_mark(self) -> None:
        """Half-pixel convention (`roi/overlay_geometry.CELL_OFFSET`): the tracker works on pixel arrays, so a landmark is a pixel-index
        point (a disk centred on pixel row 60, column 66 is at x = 66, y = 60), while the canvas draws that pixel over [66, 67) x [60, 61).
        The synthetic disks have a known centre, so the dots (switched on = every wavelength corrected onto one point per landmark) must
        sit on that centre + `CELL_OFFSET`, not on the bare centre, which is half a pixel up and to the left of the disk."""
        self._load()
        self.tab.popover()._count.setValue(12)
        self._run_and_wait()
        self.tab.scope_button().setChecked(True)
        _APP.processEvents()
        self.panel.canvas.decorations.draw_landmarks()
        dots = self.panel.canvas.landmark_fitted_item.data
        dots = np.column_stack([dots["x"], dots["y"]]).reshape(len(synth.WAVELENGTHS), 12, 2)
        landmarks = dots.mean(axis=0)
        true = synth.disk_centres()
        nearest = true[np.argmin(np.hypot(*(landmarks[:, None, :] - true[None, :, :]).transpose(2, 0, 1)), axis=1)]
        offsets = landmarks - (nearest + CELL_OFFSET)  # drawn - where the disk's middle is on the canvas
        message = f"mean offset (x, y) = {offsets.mean(axis=0)}, worst = {np.hypot(*offsets.T).max():.3f} px"
        self.assertLess(float(np.abs(offsets.mean(axis=0)).max()), 0.15, message)
        self.assertLess(float(np.hypot(*offsets.T).max()), 0.5, message)

    def test_each_wavelength_has_its_own_colour_also_in_single_wavelength_mode(self) -> None:
        self._load()
        self.tab.popover()._count.setValue(12)
        self._run_and_wait()
        seen = {}
        for wavelength in (synth.WAVELENGTHS[0], synth.REFERENCE_NM, synth.WAVELENGTHS[-1]):
            self.panel._selection.set_wavelength(wavelength)
            _pump_until(lambda: False, 0.3)
            self.panel.canvas.decorations.draw_landmarks()
            seen[wavelength] = self.panel.canvas.landmark_fitted_item.opts["brush"].color().name()  # one shared brush in this mode
        self.assertEqual(len(set(seen.values())), 3)

    def test_view_toggles_are_reported_for_saving_and_restored(self) -> None:
        seen = []
        self.panel.chromatic_view_changed.connect(lambda show, every: seen.append((show, every)))
        self.tab.scope_button().setChecked(True)
        self.tab.show_button().setChecked(False)
        self.assertEqual(seen, [(True, True), (False, True)])
        panel = ImagePanel(
            DatasetModule(), GeometryModule(), MaskModule(), ChromaticModule(), BackgroundModule(), RoiToolbox(),
            SelectionModule(), ActiveToolModule(), ReferenceFrameModule(), HighlightRangeModule(),
            mask_scope=MaskScopeModule(), initial_chromatic_view=(False, True),
        )
        try:
            self.assertFalse(panel.ribbon.chromatic_tab.show_button().isChecked())
            self.assertTrue(panel.ribbon.chromatic_tab.scope_button().isChecked())
            self.assertFalse(panel.canvas.decorations.landmarks_visible)
            self.assertTrue(panel.canvas.decorations.landmarks_all_wavelengths)
        finally:
            panel._renderer.stop()

    def test_clear_removes_landmarks_and_correction(self) -> None:
        self._load()
        self.tab.popover()._count.setValue(12)
        self._run_and_wait()
        self.tab.clear_button().click()
        self.assertEqual(self.chromatic.models(), ())
        self.assertEqual(self.chromatic.landmarks(), ())
        self.assertFalse(self.chromatic.settings().chromatic_correction_enabled)

    def test_the_tab_is_green_exactly_while_the_correction_is_applied(self) -> None:
        self._load()
        ribbon = self.panel.ribbon.tool_ribbon
        button = ribbon._tab_buttons[ribbon._category_names.index("Corrections")]
        self.assertNotIn("34, 197, 94", button.styleSheet())  # not applied yet
        self.tab.popover()._count.setValue(12)
        self._run_and_wait()
        self.assertIn("34, 197, 94", button.styleSheet())  # accent green fill, even though another tab could be open
        self.assertIn("applied", button.toolTip())
        self.tab.apply_button().setChecked(False)
        self.assertNotIn("34, 197, 94", button.styleSheet())
        self.tab.apply_button().setChecked(True)
        self.assertIn("34, 197, 94", button.styleSheet())
        self.tab.clear_button().click()
        self.assertNotIn("34, 197, 94", button.styleSheet())

    def test_the_correction_controls_live_in_the_widget_not_the_popover(self) -> None:
        pop = self.tab.popover()
        for name in ("_apply", "_show_landmarks", "_clear"):
            self.assertFalse(hasattr(pop, name), name)
        self.assertTrue(self.tab.show_button().isVisibleTo(self.tab))
        self.assertTrue(self.tab.apply_button().isVisibleTo(self.tab))
        self.assertTrue(self.tab.clear_button().isVisibleTo(self.tab))

    # -- popover values are remembered when applied ----------------------------

    def test_values_are_emitted_for_saving_only_after_a_successful_run(self) -> None:
        saved = []
        self.tab.settings_applied.connect(saved.append)
        self._load(blank=True)
        self._run_and_wait()  # fails: no features
        self.assertEqual(saved, [])
        self.dataset.clear_dataset()
        fresh = self.root / "second"  # a new folder: the plane loader caches by path, so reusing files would reuse the blanks
        fresh.mkdir()
        self.dataset.load_dataset(_write_dataset(fresh))
        _pump_until(lambda: self.panel.canvas.image_item.image is not None, 10.0)
        pop = self.tab.popover()
        pop._count.setValue(12)
        pop._stride.setValue(2)
        pop._border.setValue(7)
        self._run_and_wait()
        self.assertEqual(len(saved), 1)
        self.assertEqual((saved[0].landmark_count, saved[0].stride, saved[0].border_percent), (12, 2, 7.0))

    def test_saved_values_come_back_in_the_popover(self) -> None:
        from lspr_imaging_app.panels.image.chromatic_tab import ChromaticUiValues

        panel = ImagePanel(
            DatasetModule(), GeometryModule(), MaskModule(), ChromaticModule(), BackgroundModule(), RoiToolbox(),
            SelectionModule(), ActiveToolModule(), ReferenceFrameModule(), HighlightRangeModule(),
            mask_scope=MaskScopeModule(),
            initial_chromatic_values=ChromaticUiValues(landmark_count=32, stride=1, border_percent=8.0, max_step_px=6.5, feature_diameter_px=30.0),
        )
        try:
            values = panel.ribbon.chromatic_tab.values()
            self.assertEqual((values.landmark_count, values.stride, values.border_percent, values.max_step_px, values.feature_diameter_px),
                             (32, 1, 8.0, 6.5, 30.0))
            self.assertEqual(panel.ribbon.chromatic_tab.popover().switch().choice(), "Detailed")
        finally:
            panel._renderer.stop()

    # -- failures are shown --------------------------------------------------

    def test_featureless_images_fail_with_a_readable_message(self) -> None:
        self._load(blank=True)
        self._run_and_wait()
        self.assertEqual(self.chromatic.models(), ())
        self.assertTrue(self.tab.status_text())
        self.assertNotIn("Not computed", self.tab.status_text())
        self.assertIn("feature", self.tab.status_text().lower())

    def test_dark_frame_as_reference_is_refused_with_a_message(self) -> None:
        self._load()
        self.reference_frame.set_manual_frame(0, 0.0)
        self.tab.run_button().click()
        self.assertFalse(self.panel._chromatic_auto.is_running())
        self.assertIn("dark background", self.tab.status_text())

    def test_cancel_stops_the_run_and_changes_nothing(self) -> None:
        self._load()
        self.tab.popover()._count.setValue(12)
        self.tab.run_button().click()
        self.tab.run_button().click()  # the same button is Cancel while running
        self.assertTrue(_pump_until(lambda: not self.panel._chromatic_auto.is_running()))
        _APP.processEvents()
        self.assertEqual(self.chromatic.models(), ())
        self.assertIn("Cancelled", self.tab.status_text())

    # -- the stability check inside Run (2026-12-01) --------------------------------------

    def test_the_stability_tick_is_in_the_popover_off_by_default_and_saved_with_the_values(self) -> None:
        pop = self.tab.popover()
        self.assertFalse(pop.check_stability())
        pop._check.setChecked(True)
        self.assertTrue(pop.values().check_stability)
        pop._check.setChecked(False)
        pop.set_values(ChromaticUiValues(check_stability=True))
        self.assertTrue(pop.check_stability())

    def test_run_without_the_tick_opens_no_window(self) -> None:
        self._load()
        self.tab.popover()._count.setValue(12)
        self._run_and_wait()
        self.assertIsNone(self.tab.stability_dialog())

    def test_run_with_the_tick_compares_the_cubes_and_installs_the_reference_correction_as_before(self) -> None:
        self._load()  # two cubes with the same optics
        pop = self.tab.popover()
        pop._count.setValue(12)
        pop._stride.setValue(2)
        pop._check.setChecked(True)
        applied: list[ChromaticUiValues] = []
        self.tab.settings_applied.connect(applied.append)
        self._run_and_wait()

        # The normal Run result is all there ...
        self.assertTrue(self.chromatic.settings().chromatic_correction_enabled)
        self.assertGreaterEqual(len(self.chromatic.models()), len(synth.WAVELENGTHS))
        self.assertEqual(undo_manager.undo_label, "Automatic chromatic correction")
        self.assertEqual([v.check_stability for v in applied], [True])  # remembered with the other values
        # ... and the comparison window with it.
        dialog = self.tab.stability_dialog()
        self.assertIsNotNone(dialog)
        self.assertEqual(dialog.table().rowCount(), 2)  # the reference cube (0) and cube 1
        self.assertIn("(reference)", dialog.table().item(0, 0).text())
        self.assertTrue(dialog.table().item(1, 3).text().replace(".", "").isdigit())  # cube 1's worst point, in px
        headers = [dialog.table().horizontalHeaderItem(c).text() for c in range(dialog.table().columnCount())]
        inside, area, peers = (headers.index(name) for name in ("Worst inside landmarks (px)", "Landmark area", "Vs other cubes, median (px)"))
        self.assertTrue(dialog.table().item(1, inside).text().replace(".", "").isdigit())
        self.assertTrue(dialog.table().item(1, area).text().endswith("%"))
        self.assertTrue(dialog.table().item(0, peers).text().replace(".", "").isdigit())  # the reference row is compared too
        self.assertNotIn("most unlike", dialog.headline())  # two cubes: neither is "the odd one"
        self.assertTrue(dialog.headline().startswith("Stable."), dialog.headline())
        dialog.close()

    def test_the_headline_names_the_reference_when_it_is_the_odd_cube(self) -> None:
        from lspr_imaging_app.image_tools.chromatic.stability import CubeStability, StabilityResult
        from lspr_imaging_app.panels.image.chromatic_stability_dialog import headline_text

        rows = (
            CubeStability(0, 0.0, True, kept_count=19),
            CubeStability(1, 0.5, False, kept_count=15, max_px=1.2, rms_px=0.3, worst_wavelength_nm=720.0, inside_max_px=0.4),
            CubeStability(2, 1.0, False, kept_count=16, max_px=1.4, rms_px=0.4, worst_wavelength_nm=720.0, inside_max_px=0.5),
        )
        result = StabilityResult(0, 550.0, rows, 5.6, (300, 450), pairs=((0, 1, 1.2), (0, 2, 1.4), (1, 2, 0.2)))
        text = headline_text(result)
        self.assertIn("Not stable. Cube 2", text)
        self.assertIn("0.50 px inside the area both cubes' landmarks cover", text)
        self.assertIn("cube 0 (the reference) is the most unlike the rest (median worst point 1.30 px", text)
        self.assertIn("differ among themselves by at most 0.20 px", text)

    def test_the_correction_installed_is_the_same_with_and_without_the_check(self) -> None:
        self._load()
        pop = self.tab.popover()
        pop._count.setValue(12)
        pop._stride.setValue(2)
        self._run_and_wait()
        without = [m.affine_matrix for m in self.chromatic.models() if m.spectral_cube_index == 0]
        undo_manager.undo()
        pop._check.setChecked(True)
        self._run_and_wait()
        with_check = [m.affine_matrix for m in self.chromatic.models() if m.spectral_cube_index == 0]
        self.assertEqual(without, with_check)
        self.tab.stability_dialog().close()

    def test_cancelling_a_run_with_the_check_installs_nothing_and_shows_no_window(self) -> None:
        self._load()
        pop = self.tab.popover()
        pop._count.setValue(12)
        pop._check.setChecked(True)
        self.tab.run_button().click()
        self.tab.run_button().click()  # the same button is Cancel while running
        self.assertTrue(_pump_until(lambda: not self.panel._chromatic_auto.is_running()))
        _APP.processEvents()
        self.assertEqual(self.chromatic.models(), ())
        self.assertIsNone(self.tab.stability_dialog())
        self.assertIn("Cancelled", self.tab.status_text())

    def test_the_tick_on_a_one_cube_dataset_says_why_nothing_was_compared(self) -> None:
        self._load(cubes=(0,))
        pop = self.tab.popover()
        pop._count.setValue(12)
        pop._stride.setValue(2)
        pop._check.setChecked(True)
        self._run_and_wait()
        self.assertTrue(self.chromatic.settings().chromatic_correction_enabled)  # the Run itself worked
        self.assertIsNone(self.tab.stability_dialog())
        self.assertIn("only one cube", self.tab.status_text())


    # -- Corrections tab audit 2026-12-16 (`docs/corrections_tab_audit_2026-12-16.md`) -------------------------------------------

    def _finished(self) -> list[tuple]:
        seen: list[tuple] = []
        self.panel._chromatic_auto.task_finished.connect(lambda *args: seen.append(args))
        return seen

    def test_b1_a_run_that_cannot_start_says_why_on_the_status_bar(self) -> None:
        self._load()
        said: list[str] = []
        self.panel.tool_status_changed.connect(said.append)
        self.tab._resolve_reference = lambda: None  # Find reference still searching
        self.tab.run_button().click()
        self.assertFalse(self.panel._chromatic_auto.is_running())
        self.assertEqual(len(said), 1)
        self.assertIn("Choose a reference frame first", said[0])

    def test_b2_the_stability_check_skips_an_incomplete_last_cube_and_the_correction_is_installed(self) -> None:
        records = []
        for cube in (0, 1, 2):
            for wavelength in synth.WAVELENGTHS:
                if cube == 2 and wavelength > 560:
                    continue  # the acquisition was stopped in the middle of cube 2
                path = self.root / f"c{cube}_w{int(wavelength)}.tif"
                tifffile.imwrite(str(path), synth.make_frame(wavelength, seed=cube))
                records.append(ImageRecord(key=ImageKey(wavelength_nm=wavelength, spectral_cube_index=cube), path=path))
        self.dataset.load_dataset(ImageDataset(folder=self.root, records=records, source_format="image_stack"))
        _pump_until(lambda: self.panel.canvas.image_item.image is not None, 10.0)
        summaries: list = []
        self.panel._chromatic_auto.completed.connect(summaries.append)
        self.tab.popover()._check.setChecked(True)
        self._run_and_wait()
        self.assertTrue(self.chromatic.has_fitted_models, self.tab.status_text())
        self.assertEqual([row.cube_index for row in summaries[-1].stability.rows], [0, 1])  # the last complete cube is the last probe

    def test_b2_a_probe_cube_without_an_image_is_a_row_with_the_reason_not_a_failed_run(self) -> None:
        from lspr_imaging_app.image_tools.chromatic import auto_landmarks as al
        from lspr_imaging_app.image_tools.chromatic.stability import run_stability_check
        from lspr_imaging_app.image_tools.chromatic.wavelength_interpolation import sampled_wavelengths

        wavelengths = synth.WAVELENGTHS
        params = al.AutoLandmarkParams(
            reference_wavelength_nm=synth.REFERENCE_NM, all_wavelengths_nm=wavelengths,
            sample_wavelengths_nm=tuple(sampled_wavelengths(list(wavelengths), 5)), landmark_count=12,
        )
        baseline = al.detect_and_track(params, lambda w: synth.make_frame(w))

        def load(cube: int, wavelength: float):
            if cube == 2 and wavelength > 560:
                raise KeyError(f"No record found for spectral_cube_index={cube}, wavelength={wavelength}")
            return synth.make_frame(wavelength, seed=cube)

        result = run_stability_check(params, 0, baseline, (1, 2), load)
        failed = {row.cube_index: row.error for row in result.failed}
        self.assertEqual(list(failed), [2])
        self.assertIn("incomplete cube", failed[2])
        self.assertEqual([row.cube_index for row in result.compared], [1])

    def test_b3_a_result_that_arrives_during_a_drag_waits_for_it_and_is_its_own_undo_step(self) -> None:
        self._load()
        finished = self._finished()
        self.tab.run_button().click()
        undo_manager.begin_batch("Move ROIs")
        self.assertTrue(_pump_until(lambda: self.panel._chromatic_auto._thread is None))
        _APP.processEvents()
        self.assertTrue(self.panel._chromatic_auto.is_running())  # held: Run is still its Stop
        self.assertFalse(self.chromatic.has_fitted_models)
        self.assertEqual(finished, [])
        undo_manager.end_batch()  # the drag moved nothing: no step of its own
        _APP.processEvents()
        self.assertTrue(self.chromatic.has_fitted_models)
        self.assertFalse(self.panel._chromatic_auto.is_running())
        self.assertEqual([f[1] for f in finished], ["completed"])
        self.assertEqual(undo_manager.undo_label, "Automatic chromatic correction")

    def test_b3_stop_while_a_result_is_held_drops_it(self) -> None:
        self._load()
        finished = self._finished()
        self.tab.run_button().click()
        undo_manager.begin_batch("Move ROIs")
        try:
            self.assertTrue(_pump_until(lambda: self.panel._chromatic_auto._thread is None))
            _APP.processEvents()
            self.tab.run_button().click()  # Stop
            self.assertFalse(self.panel._chromatic_auto.is_running())
        finally:
            undo_manager.end_batch()
        _APP.processEvents()
        self.assertFalse(self.chromatic.has_fitted_models)
        self.assertEqual([f[1] for f in finished], ["cancelled"])

    def test_b4_a_flip_during_the_run_ends_it_with_the_reason_and_installs_nothing(self) -> None:
        self._load()
        finished = self._finished()
        self.tab.run_button().click()
        self.geometry.set_flip(True, False)
        self.assertTrue(_pump_until(lambda: not self.panel._chromatic_auto.is_running()))
        _APP.processEvents()
        self.assertFalse(self.chromatic.has_fitted_models)
        self.assertEqual(finished[-1][1], "failed")
        self.assertIn("rotated, flipped or cropped during the run", finished[-1][2])

    def test_b5_another_dataset_opened_during_the_run_ends_it_with_the_reason(self) -> None:
        self._load()
        finished = self._finished()
        self.tab.run_button().click()
        other = Path(tempfile.mkdtemp(dir=self.root))
        self.dataset.load_dataset(_write_dataset(other))
        self.assertTrue(_pump_until(lambda: not self.panel._chromatic_auto.is_running()))
        _APP.processEvents()
        self.assertFalse(self.chromatic.has_fitted_models)
        self.assertEqual(finished[-1][1], "failed")
        self.assertIn("Another dataset was opened", finished[-1][2])

    def test_b6_a_frame_ignored_at_run_time_still_gets_its_correction(self) -> None:
        self._load()
        far = max(synth.WAVELENGTHS)
        self.tab._is_spectral = lambda cube, wavelength: not (cube == 1 or wavelength == far)  # cube 1 and the last wavelength ignored
        self._run_and_wait()
        fitted = self.chromatic.fitted_affine_for((0, far - 10.0))
        self.assertGreater(abs(fitted[0, 2]), 0.1)  # a real correction where the landmarks were followed
        self.assertTrue(np.array_equal(self.chromatic.fitted_affine_for((1, far - 10.0)), fitted))  # the ignored cube: the same one
        # the ignored end wavelength: the nearest followed wavelength's correction (held, not extrapolated), not the identity
        self.assertTrue(np.array_equal(self.chromatic.fitted_affine_for((0, far)), fitted))

    def test_b7_clear_also_drops_a_correction_without_landmarks_in_one_undo_step(self) -> None:
        self._load()
        self._run_and_wait()
        self.chromatic.restore_state(self.chromatic.settings(), self.chromatic.model_table(), ())
        _APP.processEvents()
        self.tab.clear_button().click()
        _APP.processEvents()
        self.assertFalse(self.chromatic.has_fitted_models)
        self.assertFalse(self.tab.apply_button().isEnabled())
        self.assertEqual(undo_manager.undo_label, "Clear chromatic correction")
        undo_manager.undo()
        self.assertTrue(self.chromatic.has_fitted_models)

    def test_b9_the_wavelength_hint_counts_as_run_does(self) -> None:
        self._load()
        pop = self.tab.popover()
        pop._stride.setValue(1)
        self.tab._refresh_spread_hint()
        total = len(synth.WAVELENGTHS)
        self.assertEqual(pop._spread_hint.text(), f"{total} of {total} wavelengths")
        self.tab._is_spectral = lambda _cube, wavelength: wavelength != synth.WAVELENGTHS[0]
        self.tab._refresh_spread_hint()
        self.assertEqual(pop._spread_hint.text(), f"{total - 1} of {total - 1} wavelengths")


if __name__ == "__main__":
    unittest.main()

"""Stripes (the ROIs tab's stripe-array pop-out): a real `StripePanel`, `StripeFindController`, `StripeFindTask` (real threads), `RoiToolbox` and a pyqtgraph plot on a
synthetic striped image.

No dataset and nothing drawn to the screen is looked at: the checks read state (outlines counted, messages, ROIs made)."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))
from tests._paths import ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

try:
    import pyqtgraph as pg
    from PyQt6.QtWidgets import QApplication, QWidget

    from lspr_imaging_app.image_tools import ChromaticModule, GeometryModule
    from lspr_imaging_app.image_tools.background.module import BackgroundModule
    from lspr_imaging_app.panels.image.stripe_find import StripeFindController
    from lspr_imaging_app.panels.ui_state import UiStateStore
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.roi.stripe_find_task import StripeFindTask
    from lspr_imaging_app.selection import AreaSelectionModule, SelectionModule
    from lspr_imaging_app.undo import undo_manager
    from _stripe_synth import striped
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

_APP = QApplication.instance() or QApplication([])
IMAGE = striped(ruler_gap=4)  # 9 stripes (7 used with Skip edge stripes), one darker gap


def _wait(controller: "StripeFindController", seconds: float = 20.0) -> None:
    """Run the event loop until the load and the find have answered (the threads' results arrive as queued signals)."""
    controller._timer.stop()
    controller._recompute()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        _APP.processEvents()
        if not controller._pending and not controller._task.is_loading() and not controller._task.is_finding():
            _APP.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError("the stripe finder did not answer in time")


class ControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.toolbox = RoiToolbox()
        self.selection = SelectionModule()
        self.area = AreaSelectionModule()
        self.host = QWidget()
        self.plot = pg.PlotItem()
        self.task = StripeFindTask()
        self.statuses: list[str] = []
        self.loads = 0
        original = self.task.load

        def counted(*args, **kwargs):
            self.loads += 1
            return original(*args, **kwargs)

        self.task.load = counted  # type: ignore[method-assign]
        self.controller = StripeFindController(
            plot=self.plot, toolbox=self.toolbox, selection=self.selection, area_selection=self.area, image_shape=lambda: IMAGE.shape,
            chromatic=ChromaticModule(), geometry=GeometryModule(), background=BackgroundModule(), task=self.task, current_frame=lambda: (0, 600.0),
            resolve_reference=lambda: (0, 600.0), load_plane=lambda _cube, _wavelength: IMAGE, has_dataset=lambda: True, host=self.host,
        )
        self.controller.status.connect(self.statuses.append)

    def tearDown(self) -> None:
        self.controller.close()
        self.task.shutdown()
        self.host.close()
        undo_manager.clear()

    def test_preview_then_apply_makes_samples_and_shared_references_in_one_undo_step(self) -> None:
        self.controller.panel.column_width.setValue(100)
        self.controller.open()
        _wait(self.controller)
        # 7 stripes x 3 columns samples; the gaps beside them (8, minus the darker one) x 3; grey: 2 edge stripes, 1 odd gap, 2 cut bands
        self.assertEqual(self.controller.ghost_count(), 7 * 3 + 7 * 3 + 5)
        self.assertTrue(self.controller.panel.apply_button.isEnabled())
        self.assertIn("7 used", self.controller.panel._stat_values["stripes"].text())
        self.assertIn("fewer reference ROIs", self.controller.panel.message())  # the two stripes beside the darker gap
        self.controller.apply()
        self.assertEqual(len(self.toolbox.rois()), 42)
        self.assertFalse(self.controller.is_open())
        self.assertIn("21 sample and 21 reference ROIs", self.statuses[-1])
        undo_manager.undo()
        self.assertEqual(len(self.toolbox.rois()), 0)

    def test_a_settings_change_finds_again_without_loading_again(self) -> None:
        self.controller.open()
        _wait(self.controller)
        self.assertEqual(self.loads, 1)
        self.controller.panel.column_width.setValue(50)
        _wait(self.controller)
        self.controller.panel.skip_edge.setChecked(False)
        _wait(self.controller)
        self.assertEqual(self.loads, 1)  # the image is cached; only the finding runs again
        self.assertIn("9 used", self.controller.panel._stat_values["stripes"].text())

    def test_fixed_height_switches_which_fields_are_used(self) -> None:
        panel = self.controller.panel
        self.assertTrue(panel.edge_margin.isEnabled())
        self.assertFalse(panel.sample_height.isEnabled())
        panel.height_mode.setCurrentIndex(panel.height_mode.findData("fixed"))
        self.assertFalse(panel.edge_margin.isEnabled())
        self.assertTrue(panel.sample_height.isEnabled())
        self.assertEqual(panel.settings().height_mode, "fixed")

    def test_a_problem_is_shown_and_apply_is_off(self) -> None:
        self.controller.panel.column_width.setValue(1000)
        self.controller.open()
        _wait(self.controller)
        self.assertFalse(self.controller.panel.apply_button.isEnabled())
        self.assertIn("does not fit", self.controller.panel.message())
        self.assertEqual(self.controller.ghost_count(), 0)
        self.controller.apply()
        self.assertEqual(len(self.toolbox.rois()), 0)
        self.assertIn("nothing made", self.statuses[-1])

    def test_closing_makes_nothing_and_clears_the_outlines(self) -> None:
        self.controller.open()
        _wait(self.controller)
        self.controller.close()
        self.assertEqual(self.controller.ghost_count(), 0)
        self.assertEqual(len(self.toolbox.rois()), 0)

    def test_settings_are_remembered(self) -> None:
        saved: list[dict] = []
        store = UiStateStore({"stripes/column_width_px": 35, "stripes/references": "after", "stripes/number_by": "columns"}, on_changed=saved.append)
        self.controller.bind_ui_state(store)
        self.assertEqual(self.controller.panel.column_width.value(), 35)
        self.assertEqual(self.controller.panel.settings().references, "after")
        self.assertEqual(self.controller.panel.numbering.by(), "columns")
        self.controller.panel.skip_edge.setChecked(False)
        store.flush()  # (the store writes after a short pause; flush is what quitting does)
        self.assertIs(saved[-1]["stripes/skip_edge_stripes"], False)

    def test_use_cut_bands_is_a_setting_and_is_remembered(self) -> None:
        panel = self.controller.panel
        self.assertFalse(panel.settings().use_cut_bands)
        saved: list[dict] = []
        store = UiStateStore({"stripes/use_cut_bands": True, "stripes/cut_min_share": 0.7}, on_changed=saved.append)
        self.controller.bind_ui_state(store)
        self.assertTrue(panel.use_cut.isChecked())
        self.assertAlmostEqual(panel.settings().cut_min_share, 0.7)
        panel.use_cut.setChecked(False)
        store.flush()
        self.assertIs(saved[-1]["stripes/use_cut_bands"], False)

    def test_radius_fields_are_used_only_with_within_radius_and_are_remembered(self) -> None:
        panel = self.controller.panel
        self.assertFalse(panel.link_radius.isEnabled())
        self.assertFalse(panel.link_max.isEnabled())
        saved: list[dict] = []
        store = UiStateStore({"stripes/references": "radius", "stripes/link_radius_px": 30.0, "stripes/link_max": 3, "stripes/align_columns": True},
                             on_changed=saved.append)
        self.controller.bind_ui_state(store)
        self.assertTrue(panel.link_radius.isEnabled() and panel.link_max.isEnabled())
        settings = panel.settings()
        self.assertEqual((settings.references, settings.link_radius_px, settings.link_max, settings.align_columns), ("radius", 30.0, 3, True))
        panel.link_max.setValue(0)
        self.assertEqual(panel.link_max.text(), "No limit")
        panel.align.setChecked(False)
        store.flush()
        self.assertEqual(saved[-1]["stripes/link_max"], 0)
        self.assertIs(saved[-1]["stripes/align_columns"], False)

    def test_within_radius_applies_links_across_columns(self) -> None:
        panel = self.controller.panel
        panel.references.setCurrentIndex(panel.references.findData("radius"))
        panel.link_radius.setValue(200.0)
        self.controller.open()
        _wait(self.controller)
        self.controller.apply()
        samples = [roi for roi in self.toolbox.rois() if roi.role == "sample"]
        self.assertTrue(samples)
        self.assertTrue(all(len(roi.reference_roi_ids) > 2 for roi in samples))  # more than the two neighbouring gaps


if __name__ == "__main__":
    unittest.main()

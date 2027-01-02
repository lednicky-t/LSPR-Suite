"""Image panel > Analysis ribbon tab (Update, right-click Complete scan, Scan file): the real button, the real `ScanTask` and a small real
dataset (2026-10-23; moved from the Workflow panel 2026-10-24; Scan + Fast scan buttons and the Mode pick-up became one Update button 2026-12-04).

Driven through `QToolButton.click()`, never by screen coordinate. The window is not shown: the modules of the app are built
(`app_rewrite._build_modules`), an `AnalysisTab` is made and `wire_analysis_scan` connects it, exactly as `build_main_window` does. Design: apps/LSPRi/eva/docs/analysis_redesign_plan_2026-10-19.md, section 18.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile
from PyQt6 import QtWidgets

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent
from tests._scan_in_process import scan_in_process

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app import app_rewrite
    from lspr_imaging_app.app_wiring import analysis_scan as analysis_scan_wiring
    from lspr_imaging_app.analysis import scan_store
    from lspr_imaging_app.analysis.scan_pool import WarmPool
    from lspr_imaging_app.dataset.model import ImageDataset, ImageKey, ImageRecord
    from lspr_imaging_app.panels.ui_state import UiStateStore
    from lspr_imaging_app.panels.image.analysis_tab import COMPLETE_TEXT, FOLLOW_TEXT, UPDATE_TEXT, AnalysisTab
    from lspr_imaging_app.startup_tracker import STARTUP_TASK_ID, StartupStep, StartupTracker
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

H, W = 64, 80


def _pump_a_little(seconds: float = 0.3) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _APP.processEvents()
        time.sleep(0.005)


def _write_dataset(root: Path) -> ImageDataset:
    records = []
    rng = np.random.default_rng(3)
    base = rng.uniform(900.0, 1100.0, size=(H, W)).astype(np.float32)
    for cube in (0, 1, 2):
        for wavelength in (500.0, 550.0, 600.0):
            path = root / f"cube{cube}_wl{int(wavelength)}.tif"
            tifffile.imwrite(str(path), base + cube * 40.0 + (wavelength - 500.0) * 0.5)
            records.append(ImageRecord(key=ImageKey(wavelength_nm=wavelength, spectral_cube_index=cube), path=path))
    return ImageDataset(folder=root, records=records, source_format="image_stack")


def _pump(until, seconds: float = 90.0) -> None:
    deadline = time.monotonic() + seconds
    while not until() and time.monotonic() < deadline:
        _APP.processEvents()
        time.sleep(0.005)


class ScanRowTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.m = app_rewrite._build_modules()
        scan_in_process(self)
        self.row = AnalysisTab()
        self.ui_state = UiStateStore({})
        analysis_scan_wiring.wire_analysis_scan(self.m, self.row, self.ui_state)
        self.finished: list[tuple] = []
        self.m.analysis_scan.task_finished.connect(lambda *args: self.finished.append(args))

    def tearDown(self) -> None:
        self.m.analysis_scan.shutdown()
        self.row.deleteLater()
        self._tmp.cleanup()

    def _open_dataset(self, with_rois: bool = True) -> None:
        self.m.dataset.load_dataset(_write_dataset(self.root))
        if with_rois:
            self.m.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=6.0)
            self.m.roi_toolbox.add_roi(55.0, 34.0, sample_diameter_px=6.0)

    def _menu_entry(self, text: str):
        menu = self.row.context_menu()
        self.addCleanup(menu.deleteLater)
        return next(action for action in menu.actions() if action.text() == text)

    def _press_complete(self) -> None:  # right-click > Complete scan: every cube again
        self.finished.clear()
        self._menu_entry(COMPLETE_TEXT).trigger()

    def _press_update(self) -> None:  # a click on the button: only what is out of date
        self.finished.clear()
        self.row.run_button.click()

    def _wait_finished(self) -> None:
        _pump(lambda: bool(self.finished))
        _APP.processEvents()

    def _scan_file(self) -> Path:
        session_id = self.m.session_coordinator.active_session_id()
        return self.root / "sessions" / session_id / "analysis" / scan_store.FILE_NAME

    def test_a_late_signal_after_the_tab_is_gone_reaches_nothing(self) -> None:
        # The modules outlive the tab (a window closing): a staleness check that answered late once called into the deleted Update button.
        from PyQt6 import sip

        row = AnalysisTab()
        analysis_scan_wiring.wire_analysis_scan(self.m, row, UiStateStore({}))
        sip.delete(row)  # the C++ widget is gone, the modules stay
        errors: list = []
        with mock.patch.object(sys, "excepthook", lambda *args: errors.append(args)):
            self.m.scan_results.staleness_changed.emit()
            self.m.scan_results.results_changed.emit()
            self.m.selection.range_changed.emit()
            self.m.dataset.dataset_cleared.emit()
            self.m.session_coordinator.active_session_changed.emit(None)
            self.m.analysis_scan.task_finished.emit("analysis_scan", "completed", "late")
            self.m.analysis_scan.failed.emit("late")
            _pump_a_little(0.1)
        self.assertEqual([str(e[1]) for e in errors], [])

    def test_run_without_a_dataset_says_so_and_starts_nothing(self) -> None:
        self._press_update()
        self.assertIn("Open a dataset", self.row.status_text())
        self.assertFalse(self.m.analysis_scan.is_running())

    def test_update_on_a_new_session_scans_every_cube_saves_and_shows_the_result(self) -> None:
        self._open_dataset()
        self.assertEqual(self.row.status_text(), "No scan yet.")
        self.assertEqual(self.row._run_caption.text(), "Update")  # nothing stored: there is work to do
        self._press_update()
        self.assertTrue(self.row.is_running())  # the button is a Stop button now
        self.assertEqual(self.row._run_caption.text(), "Stop")
        self._wait_finished()
        self.assertEqual(self.finished[0][1], "completed")
        self.assertFalse(self.row.is_running())
        self.assertIn("saved to scan.h5", self.row.status_text())
        stored = scan_store.read_scan(self._scan_file())
        self.assertEqual((stored.roi_ids, stored.wavelength_nm), ((1, 2), (500.0, 550.0, 600.0)))
        self.assertTrue(stored.computed().all())
        self.assertTrue(np.isfinite(stored.values["mean"]).all())

    def test_update_of_an_unchanged_session_is_up_to_date_but_complete_scan_reads_every_cube_again(self) -> None:
        self._open_dataset()
        self._press_complete()
        self._wait_finished()
        self._press_update()
        self._wait_finished()
        self.assertIn("up to date", self.row.status_text())
        self._press_complete()
        self._wait_finished()
        self.assertIn("scanned in", self.row.status_text())
        self.assertNotIn("already current", self.row.status_text())

    def test_the_face_says_up_to_date_after_a_scan_and_update_again_after_a_change(self) -> None:
        self._open_dataset()
        self._press_update()
        self._wait_finished()
        _pump(lambda: self.row.out_of_date() == 0, 20.0)  # the check after the reload
        self.assertEqual(self.row._run_caption.text(), "Up to date")
        self.assertIn("Up to date", self.row.run_button.toolTip())
        self.m.roi_toolbox.move_roi(1, 41.0, 30.0)
        self.assertIsNone(self.row.out_of_date())  # not known until the check has run: never "Up to date" meanwhile
        self.assertEqual(self.row._run_caption.text(), "Update")
        _pump(lambda: bool(self.row.out_of_date()), 20.0)
        self.assertEqual(self.row.out_of_date(), 3)
        self.assertIn("3 cubes out of date", self.row.run_button.toolTip())
        self._press_update()  # a click is Update, whatever the face
        self._wait_finished()
        self.assertIn("scanned in", self.row.status_text())

    def test_the_button_is_stop_while_a_scan_runs_and_offers_no_menu_then(self) -> None:
        self._open_dataset()
        self._press_update()
        self.assertTrue(self.row.is_running())
        self.assertEqual(self.row._run_caption.text(), "Stop")
        self.assertIsNone(self.row.context_menu())
        self.row.run_button.click()  # Stop
        self._wait_finished()
        self.assertEqual(self.finished[0][1], "cancelled")
        self.assertEqual(self.row._run_caption.text(), "Update")
        self.assertIsNotNone(self.row.context_menu())

    def test_the_right_click_menu_offers_update_and_complete_scan(self) -> None:
        asked: list[bool] = []
        self.row.run_requested.connect(asked.append)
        menu = self.row.context_menu()
        self.addCleanup(menu.deleteLater)
        entries = [action for action in menu.actions() if not action.isSeparator()]
        self.assertEqual([action.text() for action in entries], [UPDATE_TEXT, COMPLETE_TEXT, f"{FOLLOW_TEXT} (no cube range set)"])
        self.assertTrue(all(not action.icon().isNull() for action in entries))
        for action in entries[:2]:
            action.trigger()
        self.assertEqual(asked, [True, False])  # True = only what is out of date
        self.assertTrue(entries[2].isCheckable() and not entries[2].isChecked())  # off by default

    def test_moving_a_roi_makes_the_next_update_read_again(self) -> None:
        self._open_dataset()
        self._press_update()  # nothing stored yet: everything is out of date
        self._wait_finished()
        self.m.roi_toolbox.move_roi(1, 41.0, 30.0)
        self._press_update()
        self._wait_finished()
        self.assertIn("scanned in", self.row.status_text())

    def test_with_rois_selected_update_and_complete_scan_cover_those_only(self) -> None:
        self._open_dataset()
        self.m.selection.set_roi_selection({2})
        self.assertIn("Limited to 1 selected ROI.", self.row.run_button.toolTip())
        menu = self.row.context_menu()
        self.addCleanup(menu.deleteLater)
        self.assertEqual([a.text() for a in menu.actions()][:2], [f"{UPDATE_TEXT} (1 selected ROI)", f"{COMPLETE_TEXT} (1 selected ROI)"])
        self._press_update()
        self._wait_finished()
        self.assertIn("limited to 1 selected", self.row.status_text())
        stored = scan_store.read_scan(self._scan_file())
        self.assertTrue((stored.cell_hash[:, 1] != 0).all())
        self.assertFalse((stored.cell_hash[:, 0] != 0).any())
        self.m.selection.set_roi_selection(set())  # nothing selected: every ROI
        self.assertNotIn("Limited to", self.row.run_button.toolTip())
        self._press_update()
        self._wait_finished()
        self.assertTrue((scan_store.read_scan(self._scan_file()).cell_hash != 0).all())

    def _follow_entry(self):
        menu = self.row.context_menu()
        self.addCleanup(menu.deleteLater)
        return next(action for action in menu.actions() if action.text().startswith(FOLLOW_TEXT))

    def test_ticked_to_follow_the_range_a_scan_reads_its_cubes_only(self) -> None:
        self._open_dataset()
        self.m.selection.set_cube_range((1, 2))
        self.m.selection.set_wavelength_range((550.0, 600.0))
        self.assertNotIn("Limited to", self.row.run_button.toolTip())  # a range alone does not limit the scan
        self._follow_entry().trigger()
        self.assertTrue(self.ui_state.get("analysis/follow_range"))
        self.assertIn("Limited to cubes 1 to 2", self.row.run_button.toolTip())
        self.assertEqual(self._menu_entry(f"{UPDATE_TEXT} (cubes 1-2)").isEnabled(), True)
        self._press_update()
        self._wait_finished()
        self.assertIn("limited to the 2 cubes of the range", self.row.status_text())
        stored = scan_store.read_scan(self._scan_file())
        self.assertEqual((stored.cell_hash != 0).all(axis=1).tolist(), [False, True, True])
        self.assertEqual(stored.wavelength_nm, (500.0, 550.0, 600.0))  # the wavelength range is not the scan's
        _pump(lambda: self.row.out_of_date() == 0, 20.0)  # the face answers for the range
        self.assertEqual(self.row._run_caption.text(), "Up to date")
        self.assertIn("1 cube outside the range out of date", self.row.run_button.toolTip())
        self.finished.clear()
        self._menu_entry(f"{COMPLETE_TEXT} (cubes 1-2)").trigger()
        self._wait_finished()
        self.assertFalse((scan_store.read_scan(self._scan_file()).cell_hash[0] != 0).any())
        self._follow_entry().trigger()  # tick off: every cube, whatever the range
        self.assertFalse(self.ui_state.get("analysis/follow_range"))
        _pump(lambda: self.row.out_of_date() == 1, 20.0)  # the reloaded file is checked again on a thread
        self.assertEqual(self.row.out_of_date(), 1)
        self._press_update()
        self._wait_finished()
        self.assertTrue((scan_store.read_scan(self._scan_file()).cell_hash != 0).all())

    def test_the_follow_tick_is_restored_and_does_nothing_without_a_range(self) -> None:
        row = AnalysisTab()
        self.addCleanup(row.deleteLater)
        analysis_scan_wiring.wire_analysis_scan(self.m, row, UiStateStore({"analysis/follow_range": True}))
        self.assertTrue(row.follows_range())
        self.assertEqual(row.scope_line(), "")

    def test_stop_cancels_through_the_row(self) -> None:
        self._open_dataset()
        self._press_complete()
        self.row.run_button.click()  # while it runs, the same button stops it
        self._wait_finished()
        self.assertEqual(self.finished[0][1], "cancelled")
        self.assertIn("saved", self.row.status_text())

    def test_no_rois_is_explained_not_crashed(self) -> None:
        self._open_dataset(with_rois=False)
        self._press_update()
        self._wait_finished()
        self.assertEqual(self.finished[0][1], "failed")
        self.assertIn("no ROIs", self.row.status_text())

    # -- worker processes kept ready between scans (the Mode pick-up was retired 2026-12-04) ------------------------------------

    def test_a_bare_window_starts_no_worker_processes_and_a_saved_mode_is_ignored(self) -> None:
        # `main()` switches Performance on; the wiring alone (tests) keeps Normal, so a test window starts no processes.
        m2 = app_rewrite._build_modules()
        self.addCleanup(m2.analysis_scan.shutdown)
        row2 = AnalysisTab()
        self.addCleanup(row2.deleteLater)
        analysis_scan_wiring.wire_analysis_scan(m2, row2, UiStateStore({"analysis/mode": "performance"}))
        self.assertEqual(m2.analysis_scan.mode(), "normal")
        self.assertEqual(row2.pool_state_line(), "")

    def test_the_pool_lines_say_what_the_workers_do_and_a_failure_is_announced(self) -> None:
        shown: list[str] = []
        self.row.status_message.connect(shown.append)
        self.row.set_pool_state("ready", 2)
        self.assertIn("2 ready (about 300 MB while idle)", self.row.pool_state_line())
        self.assertIn("2 ready", self.row.info_html())
        self.row.set_pool_state("idle", 0)
        self.assertIn("closed after a while without a scan", self.row.pool_state_line())
        self.assertEqual(shown, [])
        self.row.set_pool_state("failed", 0)
        self.assertTrue(shown and "could not be kept ready" in shown[0])

    def test_the_workers_start_when_startup_is_done_and_the_tab_says_when_they_are_ready(self) -> None:
        m2 = app_rewrite._build_modules()
        self.addCleanup(m2.analysis_scan.shutdown)
        row2 = AnalysisTab()
        self.addCleanup(row2.deleteLater)
        startup = StartupTracker([StartupStep("x", "waiting", lambda: True)])
        from lspr_imaging_app.panels.panel_task import PanelTask

        class _IdleTable:  # no start-up calculation to wait for
            task = PanelTask("roi_table_steps", "ROI / Groups")

            def calculate_at_startup(self) -> None:
                pass

        with mock.patch.object(WarmPool, "start", return_value={7, 8}) as start:
            analysis_scan_wiring.wire_analysis_scan(m2, row2, UiStateStore({}))
            m2.analysis_scan.set_mode("performance", start_pool=False)  # what `main()` does
            # Since 2026-11-11 the workers are started by the start-up calculation's wiring, once the ROI / Groups calculation has ended.
            app_rewrite._wire_startup_calculation(startup, _IdleTable(), m2.analysis_scan.start_pool)
            _pump_a_little()
            start.assert_not_called()  # the application is still starting: no seven processes now
            startup.task_finished.emit(STARTUP_TASK_ID, "completed", "")
            _pump(lambda: start.called, 10.0)
            self.assertTrue(start.called)
            _pump(lambda: "ready" in row2.pool_state_line(), 10.0)
            self.assertIn("2 ready", row2.pool_state_line())

    def test_the_scan_file_button_shows_only_while_there_is_a_file_and_opens_its_folder(self) -> None:
        opened: list[str] = []
        real = analysis_scan_wiring.QDesktopServices.openUrl
        analysis_scan_wiring.QDesktopServices.openUrl = staticmethod(lambda url: opened.append(url.toLocalFile()) or True)
        self.addCleanup(lambda: setattr(analysis_scan_wiring.QDesktopServices, "openUrl", real))
        self.assertFalse(self.row.scan_file_button_visible())
        self._open_dataset()
        self.assertFalse(self.row.scan_file_button_visible())  # a session, but no scan yet
        self._press_update()
        self._wait_finished()
        _pump(lambda: self.row.scan_file_button_visible(), 5.0)
        self.assertTrue(self.row.scan_file_button_visible())
        self.row.folder_button.click()
        self.assertEqual([Path(p) for p in opened], [self._scan_file().parent])
        self.m.dataset.clear_dataset()
        _APP.processEvents()
        self.assertFalse(self.row.scan_file_button_visible())

    def test_a_refusal_goes_to_the_status_bar_signal_but_the_quiet_text_does_not(self) -> None:
        shown: list[str] = []
        self.row.status_message.connect(shown.append)
        self._press_update()  # no dataset
        self.assertEqual(len(shown), 1)
        self.assertIn("Open a dataset", shown[0])
        self._open_dataset()
        self.assertEqual(len(shown), 1)  # "No scan yet." is quiet

    def test_an_existing_scan_file_is_described_when_a_session_opens(self) -> None:
        self._open_dataset()
        self._press_update()
        self._wait_finished()
        line = scan_store.describe_file(self._scan_file())
        self.assertIn("3 of 3 cubes saved", line)
        self.assertIn("2 ROIs", line)
        self.assertIsNone(scan_store.describe_file(self.root / "nothing.h5"))
        (self.root / "bad.h5").write_bytes(b"x")
        self.assertIn("cannot be read", scan_store.describe_file(self.root / "bad.h5"))


if __name__ == "__main__":
    unittest.main()

"""File -> Session -> Recent Sessions and Find Sessions (2026-12-03).

Real small datasets (TIFF stacks, an OME-Zarr export) with sessions written by `storage/session.py`; the File menu wired as `build_main_window` does. Driven through
`QAction.trigger()` and widget calls, message boxes patched.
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

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_core import ImagingAcquisitionMetadata
    from lspr_core.imaging_models import ImagingCubeTiming, ImagingPlan, ImagingPlanStep

    from lspr_imaging_app import app_rewrite
    from lspr_imaging_app.dataset.io import load_dataset
    from lspr_imaging_app.dataset.ome_zarr_export import export_ome_zarr_dataset
    from lspr_imaging_app.dataset.session_search import describe_home, search_sessions
    from lspr_imaging_app.domain.roi_model import AreaRoi, AreaRoiGroup
    from lspr_imaging_app.frame_naming import FrameNamingScheme
    from lspr_imaging_app.panels import file_menu as file_menu_module
    from lspr_imaging_app.panels import session_finder
    from lspr_imaging_app.panels.ui_state import UiStateStore
    from lspr_imaging_app.plan.state import AddedStep, PlanEditsState
    from lspr_imaging_app.progress import Cancelled
    from lspr_imaging_app.storage import recent_sessions
    from lspr_imaging_app.storage.recent_sessions import RecentSession
    from lspr_imaging_app.storage.session import SessionState, save_session, session_path
    from lspr_imaging_app.storage.session_index import create_session, load_session_index, session_dir_for, set_active_session
    from lspr_imaging_app.storage.ui_state_keys import RECENT_SESSIONS, SESSION_SEARCH_FOLDER
    from lspr_imaging_app.storage.workspace import save_acquisition_metadata_sidecar
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

H, W = 32, 40
CUBES = (0, 1, 2)
WAVELENGTHS = (500, 550)
T0 = 1_700_000_000_000
CUBE_MS = 60_000


def _write_images(home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    for cube in CUBES:
        for wavelength in WAVELENGTHS:
            tifffile.imwrite(str(home / f"WL{wavelength}Frame{cube}.tif"), np.full((H, W), 1000 + cube, dtype=np.uint16))


def _write_timed_metadata(home: Path) -> None:
    """Three cubes a minute apart; two measured steps, 90 s and 60 s, the first starting with the first image."""
    timings = [
        ImagingCubeTiming(spectral_cube_index=cube, wavelength_nm=float(wl), acquired_at_unix_ms=T0 + cube * CUBE_MS + i * 1000)
        for cube in CUBES
        for i, wl in enumerate(WAVELENGTHS)
    ]
    steps = [
        ImagingPlanStep(step=1, label="water wash", start_unix_ms=T0, end_unix_ms=T0 + 90_000),
        ImagingPlanStep(step=2, label="glycerol 5 %", start_unix_ms=T0 + 90_000, end_unix_ms=T0 + 150_000),
    ]
    metadata = ImagingAcquisitionMetadata(source_format="test", image_timings=timings, plan=ImagingPlan(source_file="plan.csv", steps=steps))
    save_acquisition_metadata_sidecar(home / "analysis" / "acquisition_metadata.json", metadata)


def _save(home: Path, session_id: str, **state: object) -> None:
    save_session(session_dir_for(home, session_id), SessionState(**state), FrameNamingScheme.for_dataset(list(CUBES), [float(w) for w in WAVELENGTHS]))


def _roi(number: int, role: str = "sample") -> AreaRoi:
    return AreaRoi(area_roi_id=number, label=f"ROI {number}", center_x=10.0, center_y=10.0, role=role)


def _dataset_with_sessions(home: Path, *, timed: bool = True) -> tuple[str, str]:
    """A dataset with two sessions: the first has 3 sample ROIs, 1 reference and a group; the second (active) was never saved."""
    _write_images(home)
    if timed:
        _write_timed_metadata(home)
    first = create_session(home).session_id
    _save(home, first, rois=(_roi(1), _roi(2), _roi(3), _roi(4, "reference")), groups=(AreaRoiGroup(group_id=1, name="Gold dots"),))
    second = create_session(home).session_id
    return first, second


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    return {str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns) for path in root.rglob("*") if path.is_file()}


def _pump_until(condition, seconds: float = 20.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _APP.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    return False


class RecentListTests(unittest.TestCase):
    def test_the_last_opened_comes_first_once_and_ten_are_kept(self) -> None:
        entries: tuple = ()
        for number in range(14):
            entries = recent_sessions.with_opened(entries, RecentSession(f"C:/data/{number}", "s", ""))
        self.assertEqual(len(entries), recent_sessions.RECENT_LIMIT)
        self.assertEqual(entries[0].home, "C:/data/13")
        entries = recent_sessions.with_opened(entries, RecentSession("c:\\DATA\\7", "s", "again"))  # the same folder written another way
        self.assertEqual((entries[0].label, len(entries)), ("again", 10))
        self.assertEqual(sum(recent_sessions.folder_key(e.home) == recent_sessions.folder_key("C:/data/7") for e in entries), 1)

    def test_a_damaged_saved_list_is_read_leniently(self) -> None:
        raw = [None, 3, {"home": ""}, {"home": "C:/a", "session_id": "x"}, {"home": "C:/b", "session_id": 4}]
        self.assertEqual(recent_sessions.decode(raw), (RecentSession("C:/a", "x", ""),))
        self.assertEqual(recent_sessions.decode("nonsense"), ())


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _search(self, **kwargs) -> tuple[list, object]:
        rows: list = []
        report = search_sessions(self.root, rows.extend, **kwargs)
        return rows, report

    def test_every_session_below_the_folder_is_found_and_described_without_writing_anything(self) -> None:
        deep = self.root / "2026" / "run A"
        first, second = _dataset_with_sessions(deep)
        _dataset_with_sessions(self.root / "run B", timed=False)
        (self.root / "empty folder").mkdir()
        before = _tree(self.root)
        rows, report = self._search()
        self.assertEqual(_tree(self.root), before)
        self.assertEqual((report.datasets, report.sessions, report.problems), (2, 4, ()))
        saved, blank = [row for row in rows if row.home == deep]
        self.assertEqual((saved.record.session_id, saved.active, blank.record.session_id, blank.active), (first, False, second, True))
        self.assertEqual((saved.rois, saved.reference_rois, saved.group_names), (3, 1, ("Gold dots",)))
        self.assertIsNotNone(saved.saved_unix_s)
        self.assertIsNone(blank.saved_unix_s)
        self.assertEqual(blank.rois, 0)
        data = saved.dataset
        self.assertEqual((data.type_label, data.images, data.cubes, data.wavelengths, data.wavelength_span_nm), ("TIFF stack", 6, 3, 2, (500.0, 550.0)))
        self.assertEqual(data.data_bytes, sum(path.stat().st_size for path in deep.glob("*.tif")))
        self.assertGreaterEqual(saved.session_bytes, session_path(session_dir_for(deep, first)).stat().st_size)
        self.assertEqual((saved.plan.steps, saved.plan.seconds, saved.plan.notes), (2, 150.0, ("water wash", "glycerol 5 %")))
        self.assertAlmostEqual(data.recorded_s, (2 * CUBE_MS + 1000 + 1) / 1000.0)
        untimed = next(row for row in rows if row.home == self.root / "run B")
        self.assertEqual((untimed.plan.known, untimed.plan.steps, untimed.dataset.recorded_s), (True, 0, None))

    def test_the_plan_is_the_one_the_session_shows(self) -> None:
        home = self.root / "run"
        first, _second = _dataset_with_sessions(home)
        edits = PlanEditsState(added=(AddedStep(uid=1, start_unix_ms=T0 + 200_000, end_unix_ms=T0 + 500_000, label="rinse"),))
        _save(home, first, plan_edits=edits)
        found = next(row for row in describe_home(home) if row.record.session_id == first)
        m = app_rewrite._build_modules()
        m.dataset.load_dataset(load_dataset(home))
        m.session_coordinator.switch_to(first)
        self.assertTrue(_pump_until(lambda: not m.session_load.is_running() and len(m.experiment_plan.steps()) == 3))
        steps = m.experiment_plan.steps()
        self.assertEqual((found.plan.steps, found.plan.notes), (3, tuple(step.label for step in steps)))
        self.assertAlmostEqual(found.plan.seconds, (max(s.end_unix_ms for s in steps) - min(s.start_unix_ms for s in steps)) / 1000.0)
        m.session_autosave.flush()

    def test_a_plan_without_timestamps_is_counted_in_cubes(self) -> None:
        home = self.root / "run"
        first, _second = _dataset_with_sessions(home, timed=False)
        _save(home, first, plan_edits=PlanEditsState(added=(AddedStep(uid=1, start_unix_ms=0, end_unix_ms=2000, label="x", by_cube=True),)))
        found = next(row for row in describe_home(home) if row.record.session_id == first)
        self.assertEqual((found.plan.steps, found.plan.seconds, found.plan.cubes), (1, None, 2))
        self.assertEqual(session_finder.plan_text(found), "1 step · 2 cubes")

    def test_an_ome_zarr_dataset_is_described_and_its_chunks_are_not_walked(self) -> None:
        source = self.root / "source"
        _write_images(source)
        destination = Path(export_ome_zarr_dataset(load_dataset(source), self.root / "zarr" / "run.ome.zarr"))
        create_session(destination)
        rows, report = self._search()
        self.assertEqual([row.dataset.type_label for row in rows], ["OME-Zarr"])
        self.assertGreater(rows[0].dataset.data_bytes, 0)
        self.assertLess(report.folders, 5)  # the root, source, zarr and the store's own top folder

    def test_what_cannot_be_read_keeps_its_row_and_says_why(self) -> None:
        home = self.root / "run"
        first, _second = _dataset_with_sessions(home)
        session_path(session_dir_for(home, first)).write_text("{ not json", encoding="utf-8")
        copied = self.root / "sessions only"  # the images are somewhere else
        create_session(copied)
        broken = self.root / "broken"
        (broken / "sessions").mkdir(parents=True)
        (broken / "sessions" / "index.json").write_text("[]", encoding="utf-8")
        rows, report = self._search()
        damaged = next(row for row in rows if row.record.session_id == first and row.home == home)
        self.assertEqual((damaged.rois, damaged.group_names), (None, None))
        self.assertIn("damaged", damaged.problem)
        lonely = next(row for row in rows if row.home == copied)
        self.assertEqual((lonely.dataset.type_label, lonely.plan.known), ("", False))
        self.assertTrue(lonely.dataset.problem)
        self.assertEqual(len(report.problems), 1)
        self.assertIn("broken", report.problems[0])
        self.assertIn("not found", session_finder.summary_text(lonely))

    def test_a_cancel_ends_the_search(self) -> None:
        _dataset_with_sessions(self.root / "run")
        with self.assertRaises(Cancelled):
            self._search(cancelled=lambda: True)

    def test_durations_read_as_time(self) -> None:
        self.assertEqual([session_finder.duration_text(s) for s in (42.4, 150.0, 5025.0)], ["42 s", "2 min 30 s", "1 h 23 min"])


class MenuAndWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.a, self.b = self.root / "run A", self.root / "run B"
        self.a_first, self.a_second = _dataset_with_sessions(self.a)
        self.b_first, self.b_second = _dataset_with_sessions(self.b)
        self.m = app_rewrite._build_modules()
        self.window = QtWidgets.QMainWindow()
        self.ui_state = UiStateStore({})
        self.menu = app_rewrite._build_menu_bar(self.window).file
        self.actions = app_rewrite._wire_file_menu(self.menu, self.window, self.m, self.ui_state)
        self.extras = self.actions.session_extras

    def tearDown(self) -> None:
        self.extras.search_task.shutdown()
        self.m.session_autosave.flush()
        self.window.deleteLater()
        _APP.processEvents()
        self._tmp.cleanup()

    def _open(self, home: Path, session_id: str | None = None) -> None:
        self.actions.load_folder(home, session_id)
        self.assertTrue(_pump_until(lambda: self.m.session_coordinator.home() == home and not self.m.dataset.is_loading() and not self.m.session_load.is_running()))
        _APP.processEvents()

    def _recent(self) -> list:
        return [action for action in self.extras.recent_menu.actions() if not action.isSeparator() and action.text() != "Clear List"]

    def test_the_session_menu_ends_with_recent_and_find(self) -> None:
        texts = [a.text() for a in self.actions.session_menu.actions() if not a.isSeparator()]
        self.assertEqual(texts, ["New Session", "Recent Sessions", "Find Sessions..."])
        self.assertFalse(self.extras.recent_menu.isEnabled())
        self._open(self.a)
        texts = [a.text() for a in self.actions.session_menu.actions() if not a.isSeparator()]
        self.assertEqual((texts[0], texts[-2:], len(texts)), ("New Session", ["Recent Sessions", "Find Sessions..."], 5))

    def test_a_recent_session_of_another_dataset_opens_with_that_session(self) -> None:
        self._open(self.a, self.a_first)
        self.assertEqual(self.m.session_coordinator.active_session_id(), self.a_first)
        self._open(self.b)
        entries = self._recent()
        self.assertEqual(len(entries), 2)
        self.assertFalse(entries[0].isEnabled())  # the open one
        self.assertIn("run A", entries[1].text())
        set_active_session(self.a, self.a_second)  # what that dataset would open with is not what was asked for
        entries[1].trigger()
        self.assertTrue(_pump_until(lambda: self.m.session_coordinator.home() == self.a and not self.m.session_load.is_running()))
        self.assertEqual(self.m.session_coordinator.active_session_id(), self.a_first)
        self.assertTrue(_pump_until(lambda: len(self.m.roi_toolbox.rois()) == 4))
        saved = recent_sessions.decode(self.ui_state.get(RECENT_SESSIONS.key))
        self.assertEqual([(Path(e.home).name, e.session_id) for e in saved], [("run A", self.a_first), ("run B", self.b_second)])

    def test_a_session_of_the_open_dataset_is_switched_to(self) -> None:
        self._open(self.a)
        with mock.patch.object(self.m.dataset, "load_dataset_from_folder") as load:
            self.actions.open_session(self.a, self.a_first)
        load.assert_not_called()
        self.assertEqual(self.m.session_coordinator.active_session_id(), self.a_first)

    def test_a_folder_that_is_gone_is_said(self) -> None:
        with mock.patch.object(file_menu_module.QMessageBox, "warning") as warning, mock.patch.object(self.m.dataset, "load_dataset_from_folder") as load:
            self.actions.open_session(self.root / "moved away", "x")
        load.assert_not_called()
        self.assertIn("not connected", warning.call_args.args[2])

    def test_a_session_that_is_gone_is_said_and_the_dataset_opens(self) -> None:
        with mock.patch.object(file_menu_module.QMessageBox, "warning") as warning:
            self._open(self.a, "2000-01-01_000000")
            self.assertTrue(_pump_until(lambda: warning.called))
        self.assertIn("no longer", warning.call_args.args[2])
        self.assertEqual(self.m.session_coordinator.active_session_id(), load_session_index(self.a).active_session_id)

    def test_opening_a_folder_by_hand_forgets_an_earlier_wish(self) -> None:
        self.m.session_coordinator.open_on_next_bind((self.a, self.a_first))
        self._open(self.a)
        self.assertEqual(self.m.session_coordinator.active_session_id(), self.a_second)

    def test_clearing_the_list_keeps_the_open_session(self) -> None:
        self._open(self.a)
        self._open(self.b)
        self.extras.clear()
        self.assertEqual([Path(e.home).name for e in self.extras.entries()], ["run B"])

    def test_find_sessions_lists_filters_and_opens(self) -> None:
        self.extras.find_action.trigger()
        finder = self.extras.finder
        finder.folder_edit.setText(str(self.root))
        finder.search_button.click()
        self.assertTrue(_pump_until(lambda: not self.extras.search_task.is_running() and len(finder.rows()) == 4))
        self.assertIn("4 sessions in 2 datasets", finder.status.text())
        self.assertEqual(self.ui_state.get(SESSION_SEARCH_FOLDER.key), str(self.root))
        self.assertFalse(finder.open_button.isEnabled())
        finder.filter_edit.setText("gold")  # a group's name
        shown = [row for row in range(finder.table.rowCount()) if not finder.table.isRowHidden(row)]
        self.assertEqual(len(shown), 2)
        row = next(r for r in shown if finder.table.item(r, session_finder.COL_FOLDER).text() == "run B")
        finder.table.selectRow(row)
        self.assertEqual(finder.selected().record.session_id, self.b_first)
        self.assertIn("Gold dots", finder.summary.toPlainText())
        self.assertEqual(finder.table.item(row, session_finder.COL_ROIS).text(), "3 + 1 ref")
        self.assertEqual(finder.table.item(row, session_finder.COL_PLAN).text(), "2 steps · 2 min 30 s")
        finder.open_button.click()
        self.assertTrue(_pump_until(lambda: self.m.session_coordinator.home() == self.b and not self.m.session_load.is_running()))
        self.assertEqual(self.m.session_coordinator.active_session_id(), self.b_first)
        self.assertFalse(finder.isVisible())

    def test_sorting_a_filled_table_keeps_each_row_its_session(self) -> None:
        self.extras.show_finder()
        finder = self.extras.finder
        finder.folder_edit.setText(str(self.root))
        finder.search()
        self.assertTrue(_pump_until(lambda: not self.extras.search_task.is_running() and len(finder.rows()) == 4))
        for column in range(len(session_finder.COLUMNS)):
            finder.table.sortByColumn(column, session_finder.Qt.SortOrder.AscendingOrder)
            for row in range(finder.table.rowCount()):
                finder.table.selectRow(row)
                self.assertEqual(finder.table.item(row, session_finder.COL_ROIS).text(), session_finder.rois_text(finder.selected()))

    def test_a_folder_that_does_not_exist_is_said(self) -> None:
        self.extras.show_finder()
        self.extras.finder.folder_edit.setText(str(self.root / "nowhere"))
        self.extras.finder.search()
        self.assertIn("Folder not found", self.extras.finder.status.text())
        self.assertFalse(self.extras.search_task.is_running())


if __name__ == "__main__":
    unittest.main()

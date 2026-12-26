"""Regression tests of the session save / load audit (2026-12-17, apps/LSPRi/eva/docs/session_save_load_audit_2026-12-17.md).

B1 a dataset whose session index cannot be read must not keep (and save into) the previous dataset's session; B2 new metadata is not a new
dataset (no session reload, Undo kept); B3 parts a load leaves out are reported and the file as read is kept; B4 editing is paused while a
session loads; S2 the session lock; S3 schema 1.23 provenance keys; S4-S6 the session index; S8 the "not saved" reason; T1 every
`SessionState` field survives a save and a load.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import fields
from pathlib import Path
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from PyQt6 import QtWidgets  # noqa: E402
from PyQt6.QtCore import Qt as QtCore_Qt  # noqa: E402

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

try:
    from lspr_core import ImagingAcquisitionMetadata, ImagingCubeTiming
    from lspr_imaging_app.analysis import AnalysisSettingsModule
    from lspr_imaging_app.app_wiring.session import SessionParts, build_session_autosave, wire_session_coordinator
    from lspr_imaging_app.dataset import DatasetModule
    from lspr_imaging_app.domain.roi_model import AreaRoi
    from lspr_imaging_app.domain.roi_shapes import Circle
    from lspr_imaging_app.frame_naming import FrameNamingScheme
    from lspr_imaging_app.image_tools import BackgroundModule, ChromaticModule, GeometryModule, MaskModule
    from lspr_imaging_app.image_tools.mask.model import MaskChange
    from lspr_imaging_app.panels.session_prompts import NOT_GATED_DOCKS, SessionPrompts
    from lspr_imaging_app.pixel_grid import PixelGrid
    from lspr_imaging_app.process_identity import process_started_s
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.selection import SelectionModule
    from lspr_imaging_app.selection.experiment_plan_module import ExperimentPlanModule
    from lspr_imaging_app.storage import session as session_module
    from lspr_imaging_app.storage import session_index, session_lock
    from lspr_imaging_app.storage import session_load_task as session_load_module
    from lspr_imaging_app.storage.session import (
        AS_READ_PREFIX,
        SessionState,
        load_session,
        save_session,
        session_path,
    )
    from lspr_imaging_app.storage.session_coordinator import SessionCoordinator
    from lspr_imaging_app.storage.session_load_task import SessionLoadTask
    from lspr_imaging_app.storage.session_lock import LOCKED_NEW, LOCKED_READ_ONLY
    from lspr_imaging_app.undo import undo_manager
    from lspr_imaging_app.version import APP_NAME, APP_VERSION
except ImportError as exc:  # pragma: no cover
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

from tests.integration.test_lspri_rewrite_session_autosave import _write_dataset  # noqa: E402

NAMING = FrameNamingScheme(cube_digits=1, wavelength_decimals=0)


def _roi(roi_id: int) -> AreaRoi:
    return AreaRoi(area_roi_id=roi_id, center_x=10.0 * roi_id, center_y=5.0, shape=Circle(8.0))


class _Wiring(unittest.TestCase):
    """The real modules and session wiring of `app_rewrite`, for one dataset folder (like `test_lspri_rewrite_session_autosave`)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name) / "A"
        self.root.mkdir()
        self.dataset_model = _write_dataset(self.root)
        self.loading: list[bool] = []
        self.notes: list[tuple] = []
        self.locked_choice = LOCKED_READ_ONLY
        self.asked: list[object] = []
        self._build()

    def tearDown(self) -> None:
        self.autosave.close()
        undo_manager.clear()
        self._tmp.cleanup()

    def _build(self) -> None:
        self.dataset = DatasetModule()
        self.roi_toolbox = RoiToolbox()
        self.selection = SelectionModule()
        self.plan = ExperimentPlanModule(self.dataset)
        self.coordinator = SessionCoordinator()
        self.session_load = SessionLoadTask()
        self.failures: list[str] = []
        self.notices: list[str] = []
        self.coordinator.failed.connect(self.failures.append)
        self.coordinator.notice.connect(self.notices.append)
        parts = SessionParts(
            geometry=GeometryModule(), mask=MaskModule(), chromatic=ChromaticModule(), background=BackgroundModule(), roi_toolbox=self.roi_toolbox,
            selection=self.selection, analysis_settings=AnalysisSettingsModule(), experiment_plan=self.plan,
        )
        self.autosave = build_session_autosave(self.dataset, parts)

        def ask(holder):
            self.asked.append(holder)
            return self.locked_choice

        self.wiring = wire_session_coordinator(
            self.coordinator, self.autosave, parts, session_load=self.session_load,
            ask_when_locked=ask, on_loading=self.loading.append, on_load_notes=lambda *args: self.notes.append(args),
        )
        self.dataset.dataset_loaded.connect(lambda ds: self.coordinator.bind_dataset(ds.home))
        self.dataset.dataset_cleared.connect(self.coordinator.unbind)

    def _settle(self, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s
        while self.session_load.is_running() and time.monotonic() < deadline:
            _APP.processEvents()
            time.sleep(0.005)
        _APP.processEvents()

    def _open(self, model=None) -> None:
        self.dataset.load_dataset(model or self.dataset_model)
        self._settle()

    def _active_root(self, home: Path | None = None) -> Path:
        home = home or self.root
        return session_index.session_dir_for(home, session_index.load_session_index(home).active_session_id)

    def _saved_one_roi(self) -> Path:
        self._open()
        self.roi_toolbox.add_roi(8.0, 6.0, sample_diameter_px=4.0)
        self.autosave.flush()
        return self._active_root()


class CorruptIndexTest(_Wiring):
    """B1."""

    def test_a_dataset_with_an_unreadable_index_opens_blank_and_saves_nothing_into_the_previous_dataset(self) -> None:
        a_root = self._saved_one_roi()
        other = Path(self._tmp.name) / "B"
        other.mkdir()
        (other / "sessions").mkdir()
        (other / "sessions" / "index.json").write_text('{"schema_name": "lspri_rewrite_ses', encoding="utf-8")
        reasons: list[str] = []
        self.coordinator.no_session_reason_changed.connect(reasons.append)

        self._open(_write_dataset(other))

        self.assertEqual(self.roi_toolbox.rois(), ())  # dataset A's ROI is not left in place
        self.assertIsNone(self.autosave.root())
        self.assertTrue(self.failures and "could not be read" in self.failures[-1])
        self.assertTrue(reasons and reasons[-1].startswith("No session is open"))
        self.roi_toolbox.add_roi(3.0, 3.0, sample_diameter_px=4.0)  # an edit "in B"
        self.autosave.flush()
        self.assertEqual(len(load_session(a_root).rois), 1)  # A's session is untouched
        self.assertEqual((other / "sessions" / "index.json").read_text(encoding="utf-8"), '{"schema_name": "lspri_rewrite_ses')

    def test_closing_the_dataset_blanks_the_modules(self) -> None:
        self._saved_one_roi()
        self.dataset.clear_dataset()
        _APP.processEvents()
        self.assertEqual(self.roi_toolbox.rois(), ())


class MetadataIsNotANewDatasetTest(_Wiring):
    """B2."""

    def test_importing_metadata_keeps_the_session_and_undo(self) -> None:
        self._saved_one_roi()
        self.roi_toolbox.add_roi(2.0, 2.0, sample_diameter_px=4.0)
        self.assertTrue(undo_manager.can_undo)
        restored: list[object] = []
        self.coordinator.active_session_changed.connect(restored.append)
        timing = ImagingCubeTiming(spectral_cube_index=0, wavelength_nm=500.0, acquired_at_unix_ms=1000)
        self.dataset.set_acquisition_metadata(ImagingAcquisitionMetadata(source_format="legacy_measuring_times_csv", image_timings=[timing]))
        self._settle()
        self.assertEqual(restored, [])  # the session was not opened again
        self.assertTrue(undo_manager.can_undo)
        self.assertEqual(len(self.roi_toolbox.rois()), 2)


class PartsLeftOutTest(_Wiring):
    """B3."""

    def test_a_damaged_roi_is_reported_and_the_file_as_read_is_kept(self) -> None:
        self._open()
        root = self._active_root()
        save_session(root, SessionState(rois=(_roi(1), _roi(2), _roi(3))), NAMING)
        payload = json.loads(session_path(root).read_text(encoding="utf-8"))
        payload["roi"]["rois"][1]["center_x"] = "garbage"
        session_path(root).write_text(json.dumps(payload), encoding="utf-8")
        damaged = session_path(root).read_bytes()

        self._build()
        self._open()

        self.assertEqual([r.area_roi_id for r in self.roi_toolbox.rois()], [1, 3])
        self.assertEqual(len(self.notes), 1)
        notes_root, notes, copy = self.notes[0]
        self.assertEqual(notes_root, root)
        self.assertTrue(any("ROI" in note for note in notes))
        self.assertIsNotNone(copy)
        self.assertTrue(copy.name.startswith(AS_READ_PREFIX))
        self.assertEqual(copy.read_bytes(), damaged)  # the file exactly as it was read, before any save

    def test_a_missing_mask_file_is_a_load_note(self) -> None:
        root = Path(self._tmp.name) / "plain"
        mask = np.zeros((8, 8), dtype=bool)
        mask[2, 2] = True
        save_session(root, SessionState(mask_changes=(MaskChange(frame=(0, 500.0), scope="individual", mask=mask),)), NAMING)
        for png in (root / "session" / "masks").iterdir():
            png.unlink()
        state = load_session(root)
        self.assertEqual(state.mask_changes, ())
        self.assertEqual(len(state.load_notes), 1)
        self.assertIn("mask file missing", state.load_notes[0])

    def test_a_clean_load_has_no_notes_and_makes_no_copy(self) -> None:
        root = Path(self._tmp.name) / "clean"
        save_session(root, SessionState(rois=(_roi(1),)), NAMING)
        self.assertEqual(load_session(root).load_notes, ())
        self.assertEqual([p.name for p in (root / "session").iterdir() if p.name.startswith(AS_READ_PREFIX)], [])

    def test_only_the_loading_threads_warnings_count(self) -> None:
        import logging

        root = Path(self._tmp.name) / "threads"
        save_session(root, SessionState(rois=(_roi(1),)), NAMING)
        other = threading.Thread(target=lambda: logging.getLogger("lspr_imaging_app.analysis").warning("a scan elsewhere"))
        real = session_module._decode_payload

        def decode_while_another_thread_warns(*args, **kwargs):
            other.start()
            other.join()
            return real(*args, **kwargs)

        with mock.patch.object(session_module, "_decode_payload", decode_while_another_thread_warns):
            self.assertEqual(load_session(root).load_notes, ())


class EditingPausedWhileLoadingTest(_Wiring):
    """B4: the wiring says when a load runs; `SessionPrompts` disables the panels and the session menus meanwhile."""

    def test_on_loading_brackets_the_load(self) -> None:
        self._saved_one_roi()
        self._build()
        self.loading.clear()
        release = threading.Event()
        real = load_session

        def slow(root, progress=None, cancelled=None):
            release.wait(10.0)
            return real(root, progress=progress, cancelled=cancelled)

        with mock.patch.object(session_load_module, "load_session", slow):
            self.dataset.load_dataset(self.dataset_model)
            self.assertEqual(self.loading, [True])
            release.set()
            self._settle()
        self.assertEqual(self.loading, [True, False])
        self.assertEqual(len(self.roi_toolbox.rois()), 1)

    def test_the_panels_and_session_menus_are_disabled_while_loading(self) -> None:
        window = QtWidgets.QMainWindow()
        self.addCleanup(window.deleteLater)
        docks = {}
        for name in ("ImagePanel", "LogConsolePanel"):
            dock = QtWidgets.QDockWidget(name, window)
            dock.setObjectName(name)
            dock.setWidget(QtWidgets.QWidget())
            window.addDockWidget(QtCore_Qt.DockWidgetArea.LeftDockWidgetArea, dock)
            docks[name] = dock
        edit_menu = window.menuBar().addMenu("Edit")
        prompts = SessionPrompts(self.autosave)
        prompts.attach(window, window.statusBar(), (edit_menu,))

        prompts.set_loading(True)
        self.assertFalse(docks["ImagePanel"].widget().isEnabled())
        self.assertTrue(docks["LogConsolePanel"].widget().isEnabled())
        self.assertIn("LogConsolePanel", NOT_GATED_DOCKS)
        self.assertFalse(edit_menu.isEnabled())
        prompts.set_loading(False)
        self.assertTrue(docks["ImagePanel"].widget().isEnabled())
        self.assertTrue(edit_menu.isEnabled())

    def test_a_shortcut_of_a_disabled_panel_does_not_fire(self) -> None:
        """What the pause relies on for the Image panel's window-wide ROI shortcuts (Ctrl+C / Ctrl+V / Delete ...)."""
        from PyQt6.QtGui import QAction, QKeySequence
        from PyQt6.QtTest import QTest

        window = QtWidgets.QMainWindow()
        self.addCleanup(window.deleteLater)
        window.setCentralWidget(QtWidgets.QWidget())
        panel = QtWidgets.QWidget()
        dock = QtWidgets.QDockWidget("p", window)
        dock.setWidget(panel)
        window.addDockWidget(QtCore_Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        hits: list[bool] = []
        action = QAction("x", panel)
        action.setShortcut(QKeySequence("Ctrl+K"))
        action.setShortcutContext(QtCore_Qt.ShortcutContext.ApplicationShortcut)
        action.triggered.connect(lambda *_: hits.append(True))
        panel.addAction(action)
        window.show()
        window.activateWindow()
        _APP.processEvents()
        panel.setEnabled(False)
        QTest.keyClick(window, QtCore_Qt.Key.Key_K, QtCore_Qt.KeyboardModifier.ControlModifier)
        _APP.processEvents()
        self.assertEqual(hits, [])
        panel.setEnabled(True)
        QTest.keyClick(window, QtCore_Qt.Key.Key_K, QtCore_Qt.KeyboardModifier.ControlModifier)
        _APP.processEvents()
        self.assertEqual(hits, [True])  # the check itself works


class SessionLockTest(_Wiring):
    """S2 / D3."""

    def _hold_by_other_process(self, root: Path) -> subprocess.Popen:
        """A real second process holds `root`'s lock (its own pid and start time)."""
        code = (
            "import sys, time; sys.path.insert(0, sys.argv[1]);"
            "from pathlib import Path; from lspr_imaging_app.storage import session_lock;"
            "import os; assert session_lock.acquire(Path(sys.argv[2])).acquired; print(os.getpid(), flush=True); time.sleep(60)"
        )
        process = subprocess.Popen([sys.executable, "-c", code, str(APP_SRC), str(root)], stdout=subprocess.PIPE, text=True)
        self.addCleanup(process.kill)
        process.holder_pid = int(process.stdout.readline().strip())  # the interpreter's own id (on Windows a venv python.exe is a launcher)
        return process

    def test_acquire_release_and_this_processs_own_lock(self) -> None:
        root = Path(self._tmp.name) / "s"
        self.assertTrue(session_lock.acquire(root).acquired)
        self.assertTrue(session_lock.acquire(root).acquired)  # this process again: its own
        session_lock.release(root)
        self.assertFalse(session_lock.lock_path(root).exists())

    def test_a_lock_of_a_running_process_is_held_and_of_an_ended_one_is_taken(self) -> None:
        root = Path(self._tmp.name) / "s"
        process = self._hold_by_other_process(root)
        result = session_lock.acquire(root)
        self.assertFalse(result.acquired)
        self.assertEqual(result.holder.pid, process.holder_pid)
        session_lock.release(root)  # never another's
        self.assertTrue(session_lock.lock_path(root).exists())
        process.kill()
        process.wait()
        deadline = time.monotonic() + 10.0
        while process_started_s(process.holder_pid) is not None and time.monotonic() < deadline:
            time.sleep(0.05)  # the launcher's child ends just after the launcher
        self.assertTrue(session_lock.acquire(root).acquired)  # stale: taken

    def test_a_lock_of_another_computer_counts_as_held(self) -> None:
        root = Path(self._tmp.name) / "s"
        root.mkdir()
        session_lock.lock_path(root).write_text(json.dumps({"pid": os.getpid(), "process_started_s": 1.0, "host": "another-pc"}), encoding="utf-8")
        result = session_lock.acquire(root)
        self.assertFalse(result.acquired)
        self.assertTrue(result.holder.other_computer)

    def test_an_unreadable_lock_is_taken(self) -> None:
        root = Path(self._tmp.name) / "s"
        root.mkdir()
        session_lock.lock_path(root).write_text("{", encoding="utf-8")
        self.assertTrue(session_lock.acquire(root).acquired)

    def test_a_held_session_opens_read_only_and_is_not_saved(self) -> None:
        root = self._saved_one_roi()
        self.wiring.release_lock()
        self._build()
        self._hold_by_other_process(root)
        before = session_path(root).read_bytes()
        self.locked_choice = LOCKED_READ_ONLY
        self._open()
        self.assertEqual(len(self.asked), 1)
        self.assertEqual(len(self.roi_toolbox.rois()), 1)  # it is shown
        self.assertIn("open in another copy", self.autosave.not_saving_reason())
        self.roi_toolbox.add_roi(1.0, 1.0, sample_diameter_px=4.0)
        self.assertFalse(self.autosave.flush())  # not saved, and the close check will ask
        self.assertTrue(self.autosave.has_unsaved_changes())
        self.assertEqual(session_path(root).read_bytes(), before)

    def test_a_held_session_can_be_left_for_a_new_one(self) -> None:
        root = self._saved_one_roi()
        self.wiring.release_lock()
        self._build()
        self._hold_by_other_process(root)
        self.locked_choice = LOCKED_NEW
        self._open()
        _APP.processEvents()  # the new session is created after the signal
        self._settle()
        self.assertNotEqual(self._active_root(), root)
        self.assertEqual(len(session_index.load_session_index(self.root).sessions), 2)
        self.assertEqual(self.roi_toolbox.rois(), ())
        self.assertEqual(self.autosave.root(), self._active_root())
        self.assertEqual(self.autosave.not_saving_reason(), "")

    def test_the_lock_never_travels_in_a_package(self) -> None:
        from lspr_imaging_app.storage.package_files import is_skipped

        self.assertTrue(is_skipped(Path("x") / session_lock.LOCK_NAME))


class ProvenanceKeysTest(unittest.TestCase):
    """S3 / D4: schema 1.23."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.home = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_the_file_says_which_build_wrote_it_and_when(self) -> None:
        record = session_index.create_session(self.home)
        root = session_index.session_dir_for(self.home, record.session_id)
        first = json.loads(save_session(root, SessionState(), NAMING).read_text(encoding="utf-8"))
        self.assertEqual(list(first)[:6], ["schema_name", "schema_version", "app_name", "app_version", "created_at_utc", "saved_at_utc"])
        self.assertEqual((first["app_name"], first["app_version"]), (APP_NAME, APP_VERSION))
        self.assertEqual(first["created_at_utc"], record.created_at_utc)  # the session's creation, from its record
        time.sleep(1.1)
        second = json.loads(save_session(root, SessionState(), NAMING).read_text(encoding="utf-8"))
        self.assertEqual(second["created_at_utc"], first["created_at_utc"])  # kept
        self.assertGreater(second["saved_at_utc"], first["saved_at_utc"])

    def test_an_older_file_gets_its_creation_time_from_the_index_or_none(self) -> None:
        record = session_index.create_session(self.home)
        root = session_index.session_dir_for(self.home, record.session_id)
        path = save_session(root, SessionState(), NAMING)
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key in ("app_name", "app_version", "created_at_utc", "saved_at_utc"):
            payload.pop(key)
        payload["schema_version"] = "1.22"
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(json.loads(save_session(root, SessionState(), NAMING).read_text(encoding="utf-8"))["created_at_utc"], record.created_at_utc)
        loose = Path(self._tmp.name) / "not_a_listed_session"
        path = save_session(loose, SessionState(), NAMING)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.pop("created_at_utc")
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertIsNone(json.loads(save_session(loose, SessionState(), NAMING).read_text(encoding="utf-8"))["created_at_utc"])


class SessionIndexTest(unittest.TestCase):
    """S4, S5, S6."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.home = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _edit_index(self, change) -> None:
        payload = json.loads(session_index.index_path(self.home).read_text(encoding="utf-8"))
        change(payload)
        session_index.index_path(self.home).write_text(json.dumps(payload), encoding="utf-8")

    def test_no_usable_active_session_opens_the_newest(self) -> None:
        session_index.create_session(self.home)
        newest = session_index.create_session(self.home)
        for active in (None, "2099-01-01_000000"):
            self._edit_index(lambda payload: payload.update(active_session_id=active))
            coordinator = SessionCoordinator()
            opened, notices = [], []
            coordinator.active_session_changed.connect(opened.append)
            coordinator.notice.connect(notices.append)
            coordinator.bind_dataset(self.home)
            self.assertEqual(opened, [session_index.session_dir_for(self.home, newest.session_id)])
            self.assertTrue(notices)
            self.assertEqual(session_index.load_session_index(self.home).active_session_id, newest.session_id)

    def test_an_id_that_is_not_a_session_id_is_never_a_folder(self) -> None:
        session_index.create_session(self.home)
        self._edit_index(lambda payload: payload["sessions"].append({"session_id": "../../escaped"}))
        self.assertEqual(len(session_index.load_session_index(self.home).sessions), 1)
        with self.assertRaises(ValueError):
            session_index.session_dir_for(self.home, "../../escaped")

    def test_an_index_of_a_newer_build_is_not_saved_over(self) -> None:
        session_index.create_session(self.home)
        self._edit_index(lambda payload: payload.update(schema_version="1.1", future=1))
        before = session_index.index_path(self.home).read_bytes()
        with self.assertRaises(session_index.NewerIndexError):
            session_index.create_session(self.home)
        coordinator = SessionCoordinator()
        failures: list[str] = []
        coordinator.failed.connect(failures.append)
        coordinator.bind_dataset(self.home)  # opens: reading a newer minor is fine
        self.assertIsNone(coordinator.create_new())
        self.assertTrue(failures and "newer version" in failures[-1])
        self.assertEqual(session_index.index_path(self.home).read_bytes(), before)


class NotSavingReasonTest(_Wiring):
    """S8: why a session is not saved stays known (and shown) for as long as it is true."""

    def test_a_failed_load_says_so_until_another_session_opens(self) -> None:
        root = self._saved_one_roi()
        self.wiring.release_lock()
        self._build()
        session_path(root).write_text("{ broken", encoding="utf-8")
        reasons: list[str] = []
        self.autosave.not_saving_changed.connect(reasons.append)
        self._open()
        self.assertIn("could not be read", self.autosave.not_saving_reason())
        self.roi_toolbox.add_roi(1.0, 1.0, sample_diameter_px=4.0)
        self.assertTrue(self.autosave.has_unsaved_changes())
        self.coordinator.create_new()
        self._settle()
        self.assertEqual(self.autosave.not_saving_reason(), "")
        self.assertEqual(reasons[-1], "")
        self.assertFalse(self.autosave.has_unsaved_changes())

    def test_a_newer_builds_file_opens_read_only(self) -> None:
        root = self._saved_one_roi()
        self.wiring.release_lock()
        self._build()
        payload = json.loads(session_path(root).read_text(encoding="utf-8"))
        payload["schema_version"] = "1.999"
        session_path(root).write_text(json.dumps(payload), encoding="utf-8")
        self._open()
        self.assertIn("newer version", self.autosave.not_saving_reason())
        self.assertEqual(len(self.roi_toolbox.rois()), 1)


class EveryFieldRoundTripsTest(unittest.TestCase):
    """T1: a field added to `SessionState` must be saved and loaded (or be listed as load-only). Fails for a new field until it has a value
    below, so nobody can add one and forget `prepare_session` / `load_session`."""

    LOAD_ONLY = {"mask_versions", "file_version", "load_notes"}

    def test_every_field_set_to_something_else_than_its_default_comes_back(self) -> None:
        from lspr_imaging_app.analysis.settings import MetricSettings, StatisticsSettings
        from lspr_imaging_app.domain.roi_model import AreaRoiDetectionSettings, AreaRoiGroup, RoiArrayGroup
        from lspr_imaging_app.frame_roles_state import FrameRolesState
        from lspr_imaging_app.image_tools.background.model import BackgroundSettings
        from lspr_imaging_app.image_tools.chromatic.model import ChromaticLandmarkObservation, ChromaticSettings, ChromaticTransformModel
        from lspr_imaging_app.image_tools.geometry.model import GeometrySettings
        from lspr_imaging_app.image_tools.mask.mask_pointers_state import MaskPointersState
        from lspr_imaging_app.image_tools.mask.model import MaskSettings
        from lspr_imaging_app.plan.state import PlanEdit, PlanEditsState

        mask = np.zeros((8, 8), dtype=bool)
        mask[1, 1] = True
        values = {
            "geometry": _changed(GeometrySettings()),
            "background": _changed(BackgroundSettings()),
            "mask_settings": _changed(MaskSettings(), skip=("histogram_mask", "figure_mask")),
            "mask_changes": (MaskChange(frame=(0, 500.0), scope="individual", mask=mask),),
            "chromatic_settings": _changed(ChromaticSettings()),
            "chromatic_models": (ChromaticTransformModel(spectral_cube_index=0, wavelength_nm=500.0, affine_matrix=[[1.0, 0.0, 0.5], [0.0, 1.0, 0.0]], rmse_px=0.1),),
            "chromatic_landmarks": (ChromaticLandmarkObservation(landmark_id=1, spectral_cube_index=0, wavelength_nm=500.0, x_px=3.0, y_px=4.0),),
            "detection_settings": _changed(AreaRoiDetectionSettings()),
            "metric_settings": _changed(MetricSettings()),
            "statistics_settings": _changed(StatisticsSettings()),
            "rois": (_roi(1),),
            "groups": (AreaRoiGroup(group_id=1, name="g", area_roi_ids=[1]),),
            "arrays": (RoiArrayGroup(array_id=1, label="a", rows=1, cols=1, spacing_x_px=5.0, spacing_y_px=5.0, anchor_x_px=10.0, anchor_y_px=5.0, member_area_roi_ids=[1]),),
            "selected_cube": 3,
            "selected_wavelength": 550.0,
            "selected_roi_ids": (1,),
            "selection_locked": True,
            "hidden_roi_types": ("circle", "reference"),  # schema 1.25 (sorted on save)
            "frame_roles": FrameRolesState(dark_wavelength_nm=400.0, ignored_cubes=(2,)),
            "mask_pointers": MaskPointersState(),  # its own round trip with events: test_lspri_mask_pointers.py
            "plan_edits": PlanEditsState(edits=(PlanEdit(step=1, measured_start_unix_ms=10_000, measured_label="a", label="Water"),)),
            "refractive_index": None,  # its own round trip: test_lspri_refractive_index_session.py
            "spectral_correction": {"file": "x.h5", "mode": "centroid"},
            "plot_line_order": {"lbl": ["a", "b"]},
            "plot_axes": {"lbl": {"grid_alpha": 0.3}},
            "position_correction": {"enabled": True, "table": None},
            "pixel_grid": PixelGrid(3, 2, 20, 10, 30, 15),  # schema 1.26
            "lbl_fit": {"options": {"start_cycle": 4, "a_max": None}},  # schema 1.27 (the module checks the fields: test_lspri_lbl_fit_module.py)
        }
        missing = {f.name for f in fields(SessionState)} - self.LOAD_ONLY - values.keys()
        self.assertEqual(missing, set(), "give the new SessionState field a non-default value here, and save + load it")
        state = SessionState(**values)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            back = load_session(save_session(Path(tmp), state, NAMING).parent.parent)
        for name in values:
            with self.subTest(field=name):
                self.assertEqual(getattr(back, name), getattr(state, name))
        self.assertEqual(back.load_notes, ())


def _changed(obj, skip: tuple[str, ...] = ()):
    """``obj`` with its first plain-number / bool / str field changed, so a save that drops the block is noticed."""
    from dataclasses import replace

    for f in fields(obj):
        if f.name in skip:
            continue
        value = getattr(obj, f.name)
        if isinstance(value, bool):
            return replace(obj, **{f.name: not value})
        if isinstance(value, (int, float)) and value is not None:
            return replace(obj, **{f.name: type(value)(value + 1)})
        if isinstance(value, str):
            return replace(obj, **{f.name: value + "x"})
    raise AssertionError(f"{type(obj).__name__} has no plain field to change")


if __name__ == "__main__":
    unittest.main()

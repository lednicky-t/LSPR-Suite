"""The session-parts import end to end with the real modules (`app_wiring/session_parts_import.py`).

What is worth pinning (data integrity first): a preview writes nothing (the session file is byte-identical during it and after Revert),
undo is held while it is open, Keep writes the backup of the file as it was and the record, then saves and pushes one undo step that
restores the session; a new-session import leaves the open session's file untouched and opens the new one with only the imported parts.
Design: apps/LSPRi/eva/docs/session_parts_import_design_2026-12-22.md.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

from PyQt6 import QtWidgets

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import AnalysisSettingsModule
    from lspr_imaging_app.app_wiring.session import SessionParts, build_session_autosave, wire_session_coordinator
    from lspr_imaging_app.app_wiring.session_parts_import import SessionPartsImport
    from lspr_imaging_app.dataset import DatasetModule
    from lspr_imaging_app.dataset.model import ImageDataset, ImageKey, ImageRecord
    from lspr_imaging_app.dataset.session_parts_source import RECORD_FILE
    from lspr_imaging_app.image_tools import BackgroundModule, ChromaticModule, GeometryModule, MaskModule
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.selection import SelectionModule
    from lspr_imaging_app.storage import session_index
    from lspr_imaging_app.storage.session import BEFORE_IMPORT_PREFIX, session_path
    from lspr_imaging_app.storage.session_coordinator import SessionCoordinator
    from lspr_imaging_app.storage.session_load_task import SessionLoadTask
    from lspr_imaging_app.storage.session_parts import ADD, ImportChoices, Part
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402
import tifffile  # noqa: E402


class SessionPartsFixture(unittest.TestCase):
    """Sessions A (open, one ROI) and B (two ROIs) of one small dataset; also the base of the dialog tests."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        path = self.root / "cube0_wl500.tif"
        tifffile.imwrite(str(path), np.full((40, 60), 1000.0, dtype=np.float32))
        self.dataset_model = ImageDataset(folder=self.root, records=[ImageRecord(key=ImageKey(500.0, 0), path=path)], source_format="image_stack")
        self.dataset = DatasetModule()
        self.roi_toolbox = RoiToolbox()
        self.coordinator = SessionCoordinator()
        self.session_load = SessionLoadTask()
        self.parts = SessionParts(
            geometry=GeometryModule(), mask=MaskModule(), chromatic=ChromaticModule(), background=BackgroundModule(),
            roi_toolbox=self.roi_toolbox, selection=SelectionModule(), analysis_settings=AnalysisSettingsModule(),
        )
        self.autosave = build_session_autosave(self.dataset, self.parts)
        wire_session_coordinator(self.coordinator, self.autosave, self.parts, session_load=self.session_load)
        self.dataset.dataset_loaded.connect(lambda ds: self.coordinator.bind_dataset(ds.home))
        self.paused: list[str] = []
        self.importer = SessionPartsImport(self.parts, self.autosave, self.coordinator, self.dataset, pause_editing=self.paused.append)
        self.dataset.load_dataset(self.dataset_model)
        self._settle()
        # session A (open, one ROI) and session B (the source, two ROIs elsewhere)
        self.session_a = self.coordinator.active_session_id()
        self.roi_toolbox.add_roi(10.0, 10.0, sample_diameter_px=4.0)
        self.autosave.flush()
        self.coordinator.create_new("B")
        self._settle()
        self.session_b = self.coordinator.active_session_id()
        self.roi_toolbox.add_roi(40.0, 20.0, sample_diameter_px=4.0)
        self.roi_toolbox.add_roi(50.0, 30.0, sample_diameter_px=4.0)
        self.autosave.flush()
        self.coordinator.switch_to(self.session_a)
        self._settle()
        undo_manager.clear()

    def tearDown(self) -> None:
        self.autosave.close()
        undo_manager.clear()
        self._tmp.cleanup()

    def _settle(self, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s
        while (self.session_load.is_running() or self.importer.task.is_running()) and time.monotonic() < deadline:
            _APP.processEvents()
            time.sleep(0.005)
        _APP.processEvents()

    def _dir(self, session_id: str) -> Path:
        return session_index.session_dir_for(self.root, session_id)

    def _source(self):
        read = []
        self.importer.source_read.connect(read.append)
        self.importer.read_source(self._dir(self.session_b))
        self._settle()
        self.assertEqual(len(read), 1)
        return read[0]

    def _centres(self) -> list[tuple[float, float]]:
        return sorted((roi.center_x, roi.center_y) for roi in self.roi_toolbox.rois())


class SessionPartsImportTest(SessionPartsFixture):
    def test_a_session_of_the_same_dataset_is_read_as_the_same_dataset(self) -> None:
        source = self._source()
        self.assertTrue(source.same_dataset)
        self.assertEqual(len(source.state.rois), 2)

    def test_a_preview_writes_nothing_and_revert_puts_everything_back(self) -> None:
        file_a = session_path(self._dir(self.session_a))
        before = file_a.read_bytes()
        self.importer.start(self._source(), ImportChoices(parts=frozenset({Part.ROIS})))
        self._settle()
        self.assertTrue(self.importer.is_previewing())
        self.assertEqual(self._centres(), [(40.0, 20.0), (50.0, 30.0)])
        self.assertFalse(undo_manager.can_undo)
        self.assertTrue(self.paused[-1])
        self.roi_toolbox.add_roi(30.0, 30.0, sample_diameter_px=4.0)  # an edit that slipped through is not saved either
        self.autosave.flush()
        self.assertEqual(file_a.read_bytes(), before)

        self.importer.revert()
        self.assertFalse(self.importer.is_previewing())
        self.assertEqual(self._centres(), [(10.0, 10.0)])
        self.assertEqual(self.paused[-1], "")
        self.autosave.flush()
        self.assertEqual(file_a.read_bytes(), before)
        self.assertEqual(self.autosave.not_saving_reason(), "")

    def test_keep_writes_the_backup_and_the_record_then_saves_and_undo_restores(self) -> None:
        session_dir = self._dir(self.session_a)
        before = session_path(session_dir).read_bytes()
        self.importer.start(self._source(), ImportChoices(parts=frozenset({Part.ROIS}), rois_mode=ADD))
        self._settle()
        self.importer.keep()
        self._settle()
        self.assertFalse(self.importer.is_previewing())
        backups = [p for p in session_path(session_dir).parent.iterdir() if p.name.startswith(BEFORE_IMPORT_PREFIX)]
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), before)
        record = json.loads((session_dir / RECORD_FILE).read_text(encoding="utf-8"))
        self.assertEqual(record["schema_name"], "lspri_imported_parts")
        (entry,) = record["imports"]
        self.assertEqual((entry["parts"], entry["rois_mode"], entry["into"]), (["rois"], "add", "open_session"))
        self.assertEqual(entry["backup"], backups[0].name)
        self.autosave.flush()
        saved = json.loads(session_path(session_dir).read_text(encoding="utf-8"))
        self.assertEqual(len(saved["roi"]["rois"]), 3)
        self.assertEqual(self._centres(), [(10.0, 10.0), (40.0, 20.0), (50.0, 30.0)])

        self.assertEqual(undo_manager.undo_label, "Import session parts")
        undo_manager.undo()
        self.assertEqual(self._centres(), [(10.0, 10.0)])

    def test_into_a_new_session_leaves_the_open_one_untouched(self) -> None:
        file_a = session_path(self._dir(self.session_a))
        before = file_a.read_bytes()
        sessions_before = {r.session_id for r in self.coordinator.sessions()}
        self.importer.start(self._source(), ImportChoices(parts=frozenset({Part.ROIS})), new_session_label="From B")
        self._settle()
        self.importer.keep()
        self._settle()
        self.assertEqual(file_a.read_bytes(), before)
        (new_id,) = {r.session_id for r in self.coordinator.sessions()} - sessions_before
        self.assertEqual(self.coordinator.active_session_id(), new_id)
        self.assertEqual(self._centres(), [(40.0, 20.0), (50.0, 30.0)])
        self.assertTrue((self._dir(new_id) / RECORD_FILE).is_file())

    def test_opening_another_session_drops_a_preview_and_writes_nothing(self) -> None:
        file_a = session_path(self._dir(self.session_a))
        before = file_a.read_bytes()
        self.importer.start(self._source(), ImportChoices(parts=frozenset({Part.ROIS})))
        self._settle()
        self.coordinator.switch_to(self.session_b)
        self._settle()
        self.assertFalse(self.importer.is_previewing())
        self.assertEqual(file_a.read_bytes(), before)
        self.assertEqual(undo_manager.held_reason, "")


if __name__ == "__main__":
    unittest.main()

"""Where an OME-Zarr export goes, and what an interrupted one leaves (2026-12-17, `docs/ome_zarr_tab_audit_2026-12-17.md` B1, B2).

- B1: exporting onto a used name is never silent. The writer refuses unless told to replace; the tab asks Keep both (a free `_2` name) /
  Replace / Cancel. Before, a same-settings re-export deleted the earlier export and every session saved in it.
- B2: every export is written to a temporary folder and renamed at the end; Cancel deletes it. A folder left by a killed app is found
  (`export_destination.find_interrupted`) and the tab offers to delete it; an old export moved aside whose replacement never arrived is the
  only copy and is never offered for deletion.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from PyQt6.QtWidgets import QApplication, QFileDialog

    from lspr_imaging_app.dataset import DatasetModule
    from lspr_imaging_app.dataset import export_destination as ed
    from lspr_imaging_app.dataset.io import load_ome_zarr_dataset
    from lspr_imaging_app.dataset.ome_zarr_export import export_ome_zarr_dataset
    from lspr_imaging_app.dataset.model import ImageDataset, ImageKey, ImageRecord
    from lspr_imaging_app.panels.image import export_destination_dialogs as dd
    from lspr_imaging_app.panels.image.export_tab import ExportTab
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

_APP = QApplication.instance() or QApplication([])


def _pump(until=lambda: False, timeout: float = 30.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        _APP.processEvents()
        if until():
            return True
        time.sleep(0.01)
    return until()


def _write_source(folder: Path) -> ImageDataset:
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for cube in range(2):
        for wavelength in (500.0, 600.0):
            path = folder / f"c{cube}_w{wavelength:.0f}.tif"
            tifffile.imwrite(str(path), np.random.default_rng(cube).integers(1, 4096, (64, 96), dtype=np.uint16))
            records.append(ImageRecord(key=ImageKey(wavelength_nm=wavelength, spectral_cube_index=cube), path=path))
    return ImageDataset(folder=folder, records=records)


def _dead_pid() -> int:
    """The id of a process that has already ended."""
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True, check=True)
    return int(done.stdout.strip())


def _add_session(export: Path, name: str = "2026-12-17_120000") -> Path:
    path = export / "sessions" / name / "session" / "session.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    return path


class WriterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.source = _write_source(self.root / "src")

    def _names(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.name != "src")

    def test_a_used_name_is_refused_and_the_earlier_export_keeps_its_sessions(self) -> None:
        first = export_ome_zarr_dataset(self.source, self.root / "out.ome.zarr", chunk_size_px=32)
        session = _add_session(first)
        with self.assertRaises(FileExistsError):
            export_ome_zarr_dataset(self.source, self.root / "out.ome.zarr", chunk_size_px=32)
        self.assertTrue(session.exists())
        self.assertEqual(self._names(), ["out.ome.zarr"], "no temporary folder is left either")

    def test_replace_only_when_asked_and_nothing_is_left_beside_it(self) -> None:
        first = export_ome_zarr_dataset(self.source, self.root / "out.ome.zarr", chunk_size_px=32)
        _add_session(first)
        again = export_ome_zarr_dataset(self.source, self.root / "out.ome.zarr", chunk_size_px=16, replace_existing=True)
        self.assertEqual(again, first)
        self.assertEqual(ed.session_count(again), 0, "Replace deletes the old export with its sessions (the dialog says so)")
        self.assertEqual(load_ome_zarr_dataset(again).records[0].key.spectral_cube_index, 0)
        self.assertEqual(self._names(), ["out.ome.zarr"])

    def test_a_cancelled_export_leaves_no_folder_at_all(self) -> None:
        cancel = threading.Event()

        def progress(percent: int, _message: str) -> None:
            if percent > 0:
                cancel.set()

        with self.assertRaises(RuntimeError):
            export_ome_zarr_dataset(self.source, self.root / "out.ome.zarr", chunk_size_px=32, progress_callback=progress, cancel_event=cancel)
        self.assertEqual(self._names(), [], "neither the real name nor the temporary folder")

    def test_while_writing_the_real_name_does_not_exist_yet(self) -> None:
        seen: list[list[str]] = []
        export_ome_zarr_dataset(
            self.source, self.root / "out.ome.zarr", chunk_size_px=32,
            progress_callback=lambda _p, _m: seen.append(self._names()),
        )
        self.assertTrue(seen)
        self.assertTrue(all("out.ome.zarr" not in names for names in seen))
        self.assertTrue(any(name.startswith(f"out.exporting-{os.getpid()}-") for names in seen for name in names))


class FindInterruptedTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _folder(self, name: str, size: int = 1000) -> Path:
        path = self.root / name
        path.mkdir()
        (path / "zarr.json").write_bytes(b"x" * size)
        return path

    def test_each_kind_is_told_apart(self) -> None:
        a_name = f"a.exporting-{_dead_pid()}-0123abcd.ome.zarr"
        self._folder(a_name)
        self._folder("b.exporting-89abcdef.ome.zarr")  # the naming before 2026-12-17 (no process id)
        self._folder(f"c.exporting-{os.getpid()}-0123abcd.ome.zarr")  # this process: may be writing it
        self._folder("d.ome.zarr")
        self._folder("d.ome.zarr.replaced-tmp-0123abcd")
        self._folder("e.ome.zarr.replaced-tmp-0123abcd", size=5000)
        self._folder("plain.ome.zarr")
        found = {item.path.name: item for item in ed.find_interrupted(self.root)}
        self.assertEqual(sorted(found), sorted([
            a_name, "b.exporting-89abcdef.ome.zarr", "d.ome.zarr.replaced-tmp-0123abcd", "e.ome.zarr.replaced-tmp-0123abcd",
        ]))
        partial = found[a_name]
        self.assertEqual((partial.kind, partial.final_name, partial.deletable), (ed.KIND_PARTIAL, "a.ome.zarr", True))
        self.assertEqual(found["b.exporting-89abcdef.ome.zarr"].kind, ed.KIND_PARTIAL)
        self.assertEqual(found["d.ome.zarr.replaced-tmp-0123abcd"].kind, ed.KIND_REPLACED)
        only = found["e.ome.zarr.replaced-tmp-0123abcd"]
        self.assertEqual((only.kind, only.final_name, only.deletable, only.size_bytes), (ed.KIND_ONLY_COPY, "e.ome.zarr", False, 5000))

    def test_a_running_writer_in_another_process_is_left_alone(self) -> None:
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        time.sleep(0.2)
        self._folder(f"x.exporting-{child.pid}-0123abcd.ome.zarr")  # made after the process started
        self.assertEqual(ed.find_interrupted(self.root), [])

    def test_free_name_counts_up(self) -> None:
        self.assertEqual(ed.free_name(self.root, "n.ome.zarr"), "n.ome.zarr")
        self._folder("n.ome.zarr")
        self.assertEqual(ed.free_name(self.root, "n.ome.zarr"), "n_2.ome.zarr")
        self._folder("n_2.ome.zarr")
        self.assertEqual(ed.free_name(self.root, "n.ome.zarr"), "n_3.ome.zarr")


class TabTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.out = self.root / "out"
        self.out.mkdir()
        self.dataset = DatasetModule()
        self.tab = ExportTab(self.dataset, None)
        self.addCleanup(self.tab.deleteLater)
        self.reports: list[str] = []
        self.tab._status = self.reports.append
        self.dataset.load_dataset(_write_source(self.root / "src"))
        self.assertTrue(_pump(lambda: self.tab._probe_for is None, timeout=10.0))

    def _click(self, name_answer=None, leftover_answer=None):
        calls, asked_name, asked_leftovers = [], [], []
        with mock.patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.out)), \
                mock.patch.object(self.tab, "_check_layout_for_drive", return_value=True), \
                mock.patch.object(dd, "ask_name_taken", side_effect=lambda *a: asked_name.append(a) or name_answer), \
                mock.patch.object(dd, "ask_leftovers", side_effect=lambda _p, items: asked_leftovers.append(items) or leftover_answer), \
                mock.patch.object(self.dataset, "export_to_ome_zarr", side_effect=lambda d, **kw: calls.append((Path(d), kw))):
            self.tab._export_button.click()
        self.tab._set_exporting(False)  # the stand-in export never finishes; the button would stay Cancel
        return calls, asked_name, asked_leftovers

    def _name(self) -> str:
        cubes, wavelengths = self.tab.export_axes()
        return self.tab._build_export_folder_name(self.dataset.dataset_home(), cubes, wavelengths)

    def test_a_free_name_asks_nothing(self) -> None:
        calls, asked_name, asked_leftovers = self._click()
        self.assertEqual((len(calls), asked_name, asked_leftovers), (1, [], []))
        self.assertEqual(calls[0][0], self.out / self._name())
        self.assertIs(calls[0][1]["replace_existing"], False)

    def test_a_used_name_asks_and_keep_both_takes_the_next_free_name(self) -> None:
        _add_session(self.out / self._name())
        calls, asked_name, _ = self._click(name_answer=dd.KEEP_BOTH)
        self.assertEqual(len(asked_name), 1)
        self.assertEqual(asked_name[0][4], 1, "the dialog is told how many sessions Replace would delete")
        stem, ext = ed.split_name(self._name())
        self.assertEqual(calls[0][0], self.out / f"{stem}_2{ext}")
        self.assertIs(calls[0][1]["replace_existing"], False)

    def test_replace_passes_the_choice_and_cancel_exports_nothing(self) -> None:
        (self.out / self._name()).mkdir()
        calls, _, _ = self._click(name_answer=dd.REPLACE)
        self.assertEqual(calls[0][0], self.out / self._name())
        self.assertIs(calls[0][1]["replace_existing"], True)
        calls, _, _ = self._click(name_answer=None)
        self.assertEqual(calls, [])
        self.assertIn("Export cancelled: the name is already used.", self.reports)

    def test_interrupted_exports_are_offered_and_deleted_on_request(self) -> None:
        partial = self.out / f"old.exporting-{_dead_pid()}-0123abcd.ome.zarr"
        partial.mkdir()
        (partial / "zarr.json").write_text("{}")
        only_copy = self.out / "kept.ome.zarr.replaced-tmp-0123abcd"
        only_copy.mkdir()
        calls, _, asked = self._click(leftover_answer=dd.DELETE)
        self.assertEqual(len(calls), 1, "the export goes ahead")
        self.assertEqual(sorted(item.path.name for item in asked[0]), sorted([partial.name, only_copy.name]))
        self.assertTrue(_pump(lambda: not partial.exists(), timeout=10.0))
        self.assertTrue(only_copy.exists(), "the only copy of an earlier export is never deleted")
        self.assertTrue(_pump(lambda: any(r.startswith("Deleted 1 interrupted export folder") for r in self.reports), timeout=5.0))

    def test_keep_deletes_nothing_and_cancel_stops_the_export(self) -> None:
        partial = self.out / f"old.exporting-{_dead_pid()}-0123abcd.ome.zarr"
        partial.mkdir()
        calls, _, _ = self._click(leftover_answer=dd.KEEP)
        self.assertEqual(len(calls), 1)
        _pump(timeout=0.2)
        self.assertTrue(partial.exists())
        calls, _, _ = self._click(leftover_answer=None)
        self.assertEqual(calls, [])

    def test_no_images_left_is_said_before_any_folder_dialog(self) -> None:
        with mock.patch.object(self.tab, "export_axes", return_value=([], [])), \
                mock.patch.object(QFileDialog, "getExistingDirectory") as folder_dialog:
            self.tab._export_button.click()
        folder_dialog.assert_not_called()
        self.assertTrue(self.reports[-1].startswith("Export: no images are left."))


if __name__ == "__main__":
    unittest.main()

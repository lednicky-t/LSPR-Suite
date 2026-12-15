"""Session package, dataset package and session import (LSPRi Evaluation, 2026-12-15; `docs/packages_2026-12-15.md`).

What must never go wrong, and is pinned here:

- **Byte-for-byte**: every packed session file comes back identical; caches and temporary files are left out.
- **All-or-nothing**: a cancelled or failed package leaves no folder (and no `.partial`); a damaged package imports nothing
  and leaves the session index as it was; an imported session is not active until the app switches to it.
- **Only the dataset's own files** go into a dataset package (not a MATLAB folder or another run beside it), and the copy opens
  as the same dataset (same identity), metadata included.
- **Identity**: the same run is the same dataset even in a renamed folder; another run is reported with what differs.
- The File menu flow: export the session, import it back, and the app ends on the imported session.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from PyQt6 import QtWidgets

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.dataset import DatasetModule
    from lspr_imaging_app.dataset import packages as packages_module
    from lspr_imaging_app.dataset.io import load_dataset
    from lspr_imaging_app.dataset.packages import (
        build_dataset_package,
        compare_identities,
        dataset_files,
        dataset_identity,
        metadata_source_files,
    )
    from lspr_imaging_app.panels.package_actions import PackageActions
    from lspr_imaging_app.progress import Cancelled
    from lspr_imaging_app.storage import session_index
    from lspr_imaging_app.storage.package_files import MANIFEST_NAME, PackageError, read_manifest
    from lspr_imaging_app.storage.session_coordinator import SessionCoordinator
    from lspr_imaging_app.storage.session_package import (
        FORMAT_NAME,
        FORMAT_VERSION,
        IMPORT_RECORD,
        build_session_package,
        install_session_package,
        read_session_package,
    )
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

from tests.integration.test_lspri_dataset_folder_discovery import _write_legacy_metadata_files, _write_tiff_stack  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_session(session_dir: Path) -> dict[str, bytes]:
    """A session folder with every kind of file a real one holds; returns the files that must be packed (relative path -> bytes)."""
    files = {
        "session/session.json": b'{"schema_name": "x"}',
        "session/masks/mask_cube0_wl470_persi_v1.png": bytes(range(256)) * 10,
        "analysis/scan.h5": b"\x89HDF" + b"\x01" * 5000,
        "analysis/position.h5": b"\x89HDF" + b"\x02" * 300,
        "spectral_correction/spectral_correction.h5": b"\x89HDF" + b"\x03" * 200,
        "exports/sensorgram.csv": b"t,value\n0,1\n",
    }
    for relative, data in files.items():
        (session_dir / relative).parent.mkdir(parents=True, exist_ok=True)
        (session_dir / relative).write_bytes(data)
    (session_dir / "analysis" / "sensorgram_traces.npz").write_bytes(b"cache")  # rebuilt by the app: never packed
    (session_dir / "session" / ".session.json.abc.tmp").write_bytes(b"half")  # a write in progress: never packed
    return files


def _dataset(root: Path, *, cubes: int = 2, wavelengths=(470.0, 480.0)):
    """A real-layout dataset: metadata in `root`, images in `root/images`, plus things beside it that are not the dataset."""
    root.mkdir(parents=True, exist_ok=True)
    _write_legacy_metadata_files(root)
    _write_tiff_stack(root / "images", cube_count=cubes, wavelengths=wavelengths)
    (root / "RIs.txt").write_text("Sample\tRI\nwater\t1.333\n", encoding="utf-8")
    (root / "Matlab").mkdir()
    (root / "Matlab" / "analysis.m").write_text("% not part of the dataset", encoding="utf-8")
    dataset = load_dataset(root)
    assert not isinstance(dataset, list) and hasattr(dataset, "records"), dataset
    return dataset


class SessionPackageTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.source_home = self.root / "source"
        record = session_index.create_session(self.source_home, label="first")
        self.session_dir = session_index.session_dir_for(self.source_home, record.session_id)
        self.files = _write_session(self.session_dir)
        self.record = {"session_id": record.session_id, "label": "first", "created_at_utc": record.created_at_utc}
        self.out = self.root / "out"
        self.out.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self, **kwargs) -> Path:
        defaults = dict(
            package_name="pkg", session=self.record, dataset={"folder_name": "source", "image_count": 4},
            metadata_payload={"schema_name": "lspri_acquisition_metadata", "metadata": {}}, metadata_files=[],
        )
        defaults.update(kwargs)
        return build_session_package(self.session_dir, self.out, **defaults)

    def test_the_session_is_packed_byte_for_byte_without_caches(self) -> None:
        ri = self.root / "RIs.txt"
        ri.write_text("Sample\tRI\n", encoding="utf-8")
        package = self._build(metadata_files=[ri])
        self.assertEqual(package, self.out / "pkg")
        self.assertFalse((self.out / "pkg.partial").exists())
        for relative, data in self.files.items():
            self.assertEqual((package / "session" / relative).read_bytes(), data, relative)
        self.assertFalse((package / "session" / "analysis" / "sensorgram_traces.npz").exists())
        self.assertFalse(any(path.name.endswith(".tmp") for path in package.rglob("*")))
        self.assertEqual((package / "dataset_metadata" / "source_files" / "RIs.txt").read_text(encoding="utf-8"), "Sample\tRI\n")
        manifest = json.loads((package / MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual((manifest["schema_name"], manifest["schema_version"]), (FORMAT_NAME, FORMAT_VERSION))
        for key in ("app_name", "app_version", "created_at_utc"):
            self.assertIn(key, manifest)
        listed = {entry["path"]: entry for entry in manifest["files"]}
        for relative in self.files:
            entry = listed[f"session/{relative}"]
            self.assertEqual(entry["sha256"], _sha(package / entry["path"]))
            self.assertEqual(entry["role"], "session_result" if relative.split("/")[0] in ("analysis", "exports") else "session")

    def test_import_creates_an_inactive_session_with_identical_files(self) -> None:
        package = read_session_package(self._build())
        home = self.root / "target"
        existing = session_index.create_session(home)
        session_id = install_session_package(package, home, label="Imported: first", include_results=True, identity_differences=[])
        index = session_index.load_session_index(home)
        self.assertEqual(index.active_session_id, existing.session_id)  # the caller switches once it is complete
        self.assertEqual(index.get(session_id).label, "Imported: first")
        new_dir = session_index.session_dir_for(home, session_id)
        for relative, data in self.files.items():
            self.assertEqual((new_dir / relative).read_bytes(), data, relative)
        record = json.loads((new_dir / IMPORT_RECORD).read_text(encoding="utf-8"))
        self.assertTrue(record["same_dataset"])
        self.assertTrue(record["results_included"])
        self.assertEqual(record["source_session"]["session_id"], self.record["session_id"])

    def test_import_without_results_leaves_out_analysis_and_exports(self) -> None:
        package = read_session_package(self._build())
        home = self.root / "target"
        session_id = install_session_package(
            package, home, label="x", include_results=False, identity_differences=["image size (height, width): [8, 8] in the package, [9, 9] here"]
        )
        new_dir = session_index.session_dir_for(home, session_id)
        self.assertTrue((new_dir / "session" / "session.json").is_file())
        self.assertTrue((new_dir / "spectral_correction" / "spectral_correction.h5").is_file())  # a measured setting, not a result
        self.assertFalse((new_dir / "analysis").exists())
        self.assertFalse((new_dir / "exports").exists())
        record = json.loads((new_dir / IMPORT_RECORD).read_text(encoding="utf-8"))
        self.assertFalse(record["same_dataset"])
        self.assertFalse(record["results_included"])

    def test_a_damaged_package_imports_nothing(self) -> None:
        folder = self._build()
        scan = folder / "session" / "analysis" / "scan.h5"
        scan.write_bytes(scan.read_bytes()[:-1] + b"\x00")
        package = read_session_package(folder)
        home = self.root / "target"
        session_index.create_session(home)
        before = session_index.load_session_index(home)
        listing = sorted(session_index.sessions_root(home).iterdir())
        with self.assertRaises(PackageError):
            install_session_package(package, home, label="x", include_results=True, identity_differences=[])
        self.assertEqual(session_index.load_session_index(home), before)
        self.assertEqual(sorted(session_index.sessions_root(home).iterdir()), listing)  # no new session folder

    def test_a_cancelled_import_is_rolled_back(self) -> None:
        package = read_session_package(self._build())
        home = self.root / "target"
        session_index.create_session(home)
        before = session_index.load_session_index(home)
        listing = sorted(session_index.sessions_root(home).iterdir())
        calls = [0]

        def cancelled() -> bool:  # passes the checking, stops during the copy
            calls[0] += 1
            return calls[0] > len(package.session_files(True)) + 2

        with self.assertRaises(Cancelled):
            install_session_package(package, home, label="x", include_results=True, identity_differences=[], cancelled=cancelled)
        self.assertEqual(session_index.load_session_index(home), before)
        self.assertEqual(sorted(session_index.sessions_root(home).iterdir()), listing)

    def test_a_cancelled_package_leaves_no_folder(self) -> None:
        with self.assertRaises(Cancelled):
            self._build(cancelled=lambda: True)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_an_existing_folder_is_never_written_into(self) -> None:
        (self.out / "pkg").mkdir()
        (self.out / "pkg" / "keep.txt").write_text("mine", encoding="utf-8")
        with self.assertRaises(PackageError):
            self._build()
        self.assertEqual([p.name for p in (self.out / "pkg").iterdir()], ["keep.txt"])

    def test_other_formats_and_newer_versions_are_refused(self) -> None:
        folder = self._build()
        manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
        for change in ({"schema_name": "something_else"}, {"schema_version": "2.0"}):
            (folder / MANIFEST_NAME).write_text(json.dumps({**manifest, **change}), encoding="utf-8")
            with self.assertRaises(PackageError):
                read_session_package(folder)
        with self.assertRaises(PackageError):
            read_session_package(self.root)  # no package.json at all

    def test_paths_leading_outside_the_package_are_refused(self) -> None:
        """A damaged or hand-edited file list must never make an import read or write outside the package / the new session
        (audit 2026-12-15, P1: ``session/../../x`` passed ``relative_to`` and landed beside the dataset)."""
        folder = self._build()
        manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
        good = manifest["files"][0]
        bad_entries = [
            {**good, "path": "session/../../evil.txt"},
            {**good, "path": "session\\..\\..\\evil.txt"},
            {**good, "path": "C:/evil.txt"},
            {**good, "path": "/evil.txt"},
            {**good, "path": "session/scan.h5:stream"},
            {**good, "path": "dataset_metadata/evil.txt", "role": "session"},  # a session file must sit under session/
            {**good, "size_bytes": "lots"},  # P3: a readable PackageError, not a bare ValueError
        ]
        for entry in bad_entries:
            with self.subTest(entry=entry):
                (folder / MANIFEST_NAME).write_text(json.dumps({**manifest, "files": [*manifest["files"], entry]}), encoding="utf-8")
                with self.assertRaises(PackageError):
                    read_session_package(folder)
        self.assertFalse(any(self.root.rglob("evil.txt")))

    def test_a_file_written_during_the_copy_is_refused(self) -> None:
        """A scan or the autosave writing a session file while it is copied must not give a package that mixes old and new
        contents under a checksum that matches them (audit 2026-12-15, P2). The write here keeps the size, the hard case."""
        target = self.session_dir / "analysis" / "position.h5"  # the first file copied (sorted)
        writes = [0]

        def progress(_fraction: float, _message: str) -> None:
            if writes[0] == 0:  # after the first block of the first file, before its re-check
                writes[0] += 1
                data = bytearray(target.read_bytes())
                data[-1] ^= 0xFF
                target.write_bytes(bytes(data))

        with self.assertRaises(PackageError) as caught:
            self._build(progress=progress)
        self.assertIn("written to while it was copied", str(caught.exception))
        self.assertEqual(list(self.out.iterdir()), [])  # nothing left behind, no .partial


class DatasetIdentityAndPackageTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_identity_survives_a_renamed_copy_and_reports_another_run(self) -> None:
        first = _dataset(self.root / "run_a")
        identity = dataset_identity(first, (8, 8))
        shutil.copytree(self.root / "run_a", self.root / "renamed")
        self.assertEqual(compare_identities(identity, dataset_identity(load_dataset(self.root / "renamed"), (8, 8))), [])
        other = _dataset(self.root / "run_b", cubes=3)
        differences = compare_identities(identity, dataset_identity(other, (8, 8)))
        self.assertTrue(any("number of cubes" in line for line in differences), differences)
        self.assertTrue(any("image size" in line for line in compare_identities(identity, dataset_identity(first, (9, 8)))))

    def test_metadata_files_are_found_like_loading_finds_them(self) -> None:
        dataset = _dataset(self.root / "run")
        names = sorted(path.name for path in metadata_source_files(dataset))
        self.assertEqual(names, ["RIs.txt", "measureing_times.csv", "metaData.txt"])

    def test_the_package_holds_only_the_dataset_and_opens_as_the_same_dataset(self) -> None:
        source = self.root / "run"
        dataset = _dataset(source)
        record = session_index.create_session(dataset.home, label="s")
        session_dir = session_index.session_dir_for(dataset.home, record.session_id)
        _write_session(session_dir)
        (self.root / "out").mkdir()
        identity = dataset_identity(dataset, (8, 8))
        result = build_dataset_package(dataset, self.root / "out", identity=identity, sessions=[{"session_id": record.session_id}])
        copied = sorted(path.relative_to(result.folder).as_posix() for path in result.folder.rglob("*") if path.is_file())
        self.assertNotIn("Matlab/analysis.m", copied)
        self.assertNotIn(f"sessions/{record.session_id}/analysis/sensorgram_traces.npz", copied)
        for name in ("RIs.txt", "measureing_times.csv", "metaData.txt", "package.json", "README.txt", "images/imLCTFatWL470Frame1.tif",
                     f"sessions/{record.session_id}/analysis/scan.h5", "sessions/index.json"):
            self.assertIn(name, copied)
        for path, _role in dataset_files(dataset):
            self.assertEqual(_sha(path), _sha(result.folder / path.relative_to(source.resolve())))
        reopened = load_dataset(result.open_folder)
        self.assertEqual(compare_identities(identity, dataset_identity(reopened, (8, 8))), [])
        self.assertIsNotNone(reopened.acquisition_metadata)
        self.assertEqual(session_index.load_session_index(reopened.home).get(record.session_id).label, "s")
        manifest = read_manifest(result.folder, "lspri_dataset_package", "1.0")
        self.assertEqual(manifest["open_folder"], ".")
        self.assertEqual(manifest["total_bytes"], sum(entry["size_bytes"] for entry in manifest["files"]))

    def test_session_files_are_copied_first_and_rechecked(self) -> None:
        """The files the app writes (sessions, <home>/analysis) go first, while the autosave still holds off, and a write during
        their copy is refused (audit 2026-12-15, P2); the images are only read."""
        dataset = _dataset(self.root / "run")
        record = session_index.create_session(dataset.home, label="s")
        _write_session(session_index.session_dir_for(dataset.home, record.session_id))
        (self.root / "out").mkdir()
        calls: list[tuple[Path, bool]] = []
        real_copy = packages_module.copy_with_hash

        def recording_copy(source, target, cancelled=None, on_bytes=None, *, recheck=False):
            calls.append((Path(source), recheck))
            return real_copy(source, target, cancelled, on_bytes, recheck=recheck)

        with mock.patch.object(packages_module, "copy_with_hash", recording_copy):
            result = build_dataset_package(dataset, self.root / "out", identity={}, sessions=[])
        home = dataset.home.resolve()
        written_by_app = [(home / "sessions") in path.parents or (home / "analysis") in path.parents for path, _ in calls]
        self.assertEqual([recheck for _path, recheck in calls], written_by_app)  # re-checked exactly the files the app writes
        self.assertEqual(written_by_app, sorted(written_by_app, reverse=True))  # and those first
        self.assertTrue(any(written_by_app) and not all(written_by_app))
        paths = [entry["path"] for entry in read_manifest(result.folder, "lspri_dataset_package", "1.0")["files"]]
        self.assertEqual(paths, sorted(paths))  # package.json still lists the files by path

    def test_a_destination_inside_the_dataset_is_refused(self) -> None:
        dataset = _dataset(self.root / "run")
        with self.assertRaises(PackageError):
            build_dataset_package(dataset, self.root / "run" / "images", identity={}, sessions=[])
        self.assertFalse(any(path.name.endswith("_package_") for path in (self.root / "run").rglob("*_package_*")))


class PackageActionsTest(unittest.TestCase):
    """The File menu flow with the dialogs answered by `ask` (no window is shown)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.window = QtWidgets.QMainWindow()
        menu = QtWidgets.QMenu(self.window)
        self.dataset_module = DatasetModule()
        self.sessions = SessionCoordinator()
        self.dataset_module.dataset_loaded.connect(lambda ds: self.sessions.bind_dataset(ds.home))
        self.answers: dict[str, object] = {}
        self.messages: list[dict] = []
        self.flushes = [0]

        def ask(kind: str, **details: object) -> object:
            if kind == "message":
                self.messages.append(details)
                return None
            return self.answers[kind]

        self.actions = PackageActions(
            menu.addMenu("Export"), menu.addMenu("Import"), self.window, self.dataset_module, self.sessions,
            flush=lambda: self.flushes.__setitem__(0, self.flushes[0] + 1), ask=ask,
        )
        self.dataset_module.load_dataset(_dataset(self.root / "run"))

    def tearDown(self) -> None:
        self.actions.task.shutdown()
        self.window.deleteLater()
        self._tmp.cleanup()

    def _wait(self) -> None:
        deadline = time.monotonic() + 20
        while self.actions.task.is_running() and time.monotonic() < deadline:
            _APP.processEvents()
            time.sleep(0.01)
        _APP.processEvents()
        self.assertFalse(self.actions.task.is_running())

    def test_export_then_import_ends_on_the_imported_session(self) -> None:
        first = self.sessions.active_session_id()
        _write_session(session_index.session_dir_for(self.sessions.home(), first))
        (self.root / "out").mkdir()
        self.answers["folder"] = self.root / "out"
        self.actions.export_session()
        self._wait()
        self.assertEqual(self.flushes[0], 1)  # pending edits saved before copying
        packages = list((self.root / "out").iterdir())
        self.assertEqual(len(packages), 1, self.messages)
        self.assertEqual(self.messages[-1]["title"], "Session package written")
        self.answers.update(folder=packages[0], **{"import": True})
        self.actions.import_session()
        self._wait()
        active = self.sessions.active_session_id()
        self.assertNotEqual(active, first)
        imported = session_index.session_dir_for(self.sessions.home(), active)
        self.assertEqual(
            _sha(imported / "analysis" / "scan.h5"), _sha(session_index.session_dir_for(self.sessions.home(), first) / "analysis" / "scan.h5")
        )
        self.assertTrue(json.loads((imported / IMPORT_RECORD).read_text(encoding="utf-8"))["same_dataset"])

    def test_cancelled_import_dialog_changes_nothing(self) -> None:
        first = self.sessions.active_session_id()
        _write_session(session_index.session_dir_for(self.sessions.home(), first))
        (self.root / "out").mkdir()
        self.answers["folder"] = self.root / "out"
        self.actions.export_session()
        self._wait()
        self.answers.update(folder=next((self.root / "out").iterdir()), **{"import": None})
        self.actions.import_session()
        self._wait()
        self.assertEqual([r.session_id for r in self.sessions.sessions()], [first])

    def test_refused_while_another_task_runs(self) -> None:
        self.actions.set_busy_check(lambda: True)
        self.answers["folder"] = self.root
        self.actions.export_session()
        self.assertFalse(self.actions.task.is_running())
        self.assertIn("Another task is running", self.messages[-1]["text"])
        self.assertEqual(self.flushes[0], 0)


if __name__ == "__main__":
    unittest.main()

"""`panels/path_label.PathLabel` (Open folder / Copy path, used by the dataset info row and the Sensorgram header) and the scan-file path and
size in the Sensorgram's title row (`panels/sensorgram/scan_file_header.py`, `PanelContainer.set_title_widget`). Offscreen Qt; the system file browser is never opened (QDesktopServices is mocked)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PyQt6 import QtWidgets

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from lspr_imaging_app.analysis.scan_store import ScanFileFacts  # noqa: E402
from lspr_imaging_app.panels import path_label as path_label_module  # noqa: E402
from lspr_imaging_app.panels.path_label import COPY_PATH_TEXT, OPEN_FOLDER_TEXT, PathLabel  # noqa: E402
from lspr_imaging_app.panels.sensorgram.scan_file_header import NOT_MADE_TEXT, UNREADABLE_TEXT, ScanFileHeader, size_text, size_tooltip  # noqa: E402


def _entries(label: PathLabel) -> list[str] | None:
    menu = label.build_menu()
    if menu is None:
        return None
    try:
        return [a.text() for a in menu.actions()]
    finally:
        menu.deleteLater()


class PathLabelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / "session" / "analysis"
        self.folder.mkdir(parents=True)
        self.file = self.folder / "scan.h5"
        self.file.write_bytes(b"x")
        self.host = QtWidgets.QWidget()
        self.addCleanup(self.host.close)
        self.label = PathLabel(self.host)

    def test_plain_text_has_no_menu(self) -> None:
        self.label.set_full_text("No dataset loaded")
        self.assertIsNone(_entries(self.label))
        self.assertEqual(self.label.toolTip(), "")

    def test_a_file_offers_its_folder_and_its_path_and_shows_the_full_path_as_tooltip(self) -> None:
        self.label.set_path(self.file)
        self.assertEqual(_entries(self.label), [OPEN_FOLDER_TEXT, COPY_PATH_TEXT])
        self.assertEqual(self.label.folder(), self.folder)
        self.assertEqual(self.label.toolTip(), str(self.file))

    def test_a_folder_opens_itself(self) -> None:
        self.label.set_path(self.folder)
        self.assertEqual(self.label.folder(), self.folder)

    def test_a_folder_that_is_not_there_is_not_offered_but_the_path_can_still_be_copied(self) -> None:
        self.label.set_path(Path(self.tmp.name) / "gone" / "scan.h5")
        self.assertEqual(_entries(self.label), [COPY_PATH_TEXT])
        self.assertFalse(self.label.open_folder())  # and says why instead of doing nothing

    def test_copy_path_puts_the_full_path_on_the_clipboard(self) -> None:
        self.label.set_path(self.file, text="short")
        self.assertTrue(self.label.copy_path())
        self.assertEqual(QtWidgets.QApplication.clipboard().text(), str(self.file))

    def test_open_folder_asks_the_system_for_the_folder(self) -> None:
        self.label.set_path(self.file)
        with mock.patch.object(path_label_module.QDesktopServices, "openUrl", return_value=True) as open_url:
            self.assertTrue(self.label.open_folder())
        self.assertEqual(Path(open_url.call_args.args[0].toLocalFile()), self.folder)

    def test_the_text_is_shortened_in_the_middle_to_the_width(self) -> None:
        long = Path(self.tmp.name) / ("x" * 200) / "scan.h5"
        self.label.set_path(long)
        self.label.resize(120, 20)
        self.assertIn("\u2026", self.label.text())
        self.assertEqual(self.label.full_text(), str(long))


class DatasetInfoBarPathTests(unittest.TestCase):
    def test_the_dataset_path_has_the_same_menu(self) -> None:
        from lspr_imaging_app.dataset import DatasetModule
        from lspr_imaging_app.panels.dataset_info_bar import DatasetInfoBar

        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "a.tif"
            image.write_bytes(b"x")
            dataset = SimpleNamespace(
                is_ome_zarr=False, folder=Path(tmp), home=Path(tmp), records=[SimpleNamespace(path=image)],
                spectral_cube_indices=[0], wavelengths_nm=[500.0], acquisition_metadata=None,
            )
            module = DatasetModule()
            host = QtWidgets.QWidget()
            bar = DatasetInfoBar(module, host)
            self.assertIsNone(_entries(bar._path_label))  # "No dataset loaded"
            module.load_dataset(dataset)  # type: ignore[arg-type]
            self.assertEqual(_entries(bar._path_label), [OPEN_FOLDER_TEXT, COPY_PATH_TEXT])
            self.assertEqual(bar._path_label.folder(), Path(tmp))
            self.assertIn(str(Path(tmp)), bar._path_label.toolTip())
            host.close()


class DatasetInfoBarMarkTests(unittest.TestCase):
    """The Time / Plan marks are icons, never the ✓ / ✗ characters: the app's font has neither, and the first one drawn cost 0.4-0.6 s of
    font search on the GUI thread at every start-up (2026-12-27)."""

    def test_the_marks_are_icons_with_their_word_and_tooltip(self) -> None:
        from lspr_imaging_app.dataset import DatasetModule
        from lspr_imaging_app.panels.dataset_info_bar import CheckMark, DatasetInfoBar
        from lspr_ui import get_active_theme

        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "a.tif"
            image.write_bytes(b"x")
            dataset = SimpleNamespace(
                is_ome_zarr=False, folder=Path(tmp), home=Path(tmp), records=[SimpleNamespace(path=image)],
                spectral_cube_indices=[0], wavelengths_nm=[500.0], acquisition_metadata=None,
            )
            module = DatasetModule()
            host = QtWidgets.QWidget()
            bar = DatasetInfoBar(module, host)
            module.load_dataset(dataset)  # type: ignore[arg-type]
            marks = bar.findChildren(CheckMark)
            self.assertEqual([m.text.text() for m in marks], ["Time", "Plan"])
            self.assertEqual([m.state for m in marks], [None, None])  # no times, no plan: grey crosses
            self.assertIn("No acquisition times", marks[0].toolTip())
            for mark in marks:
                self.assertFalse(mark.icon.pixmap().isNull())
            marks[0].show_state("Time", "all", "all timed", get_active_theme())
            self.assertEqual((marks[0].state, marks[0].toolTip()), ("all", "all timed"))
            texts = [label.text() for label in bar.findChildren(QtWidgets.QLabel)]
            self.assertFalse([t for t in texts if any(c in t for c in "\u2713\u2714\u2717\u2718")], texts)
            host.close()


class ScanFileHeaderTests(unittest.TestCase):
    PATH = Path("E:/data/run/sessions/2026-11-20_174644/analysis/scan.h5")

    def test_only_the_size_is_shown_the_rest_is_in_its_tooltip(self) -> None:
        facts = ScanFileFacts(self.PATH, 201_000_000, 2655, 2655, 160, 26, "1.2")
        self.assertIn("MB", size_text(facts))
        self.assertNotIn("ROIs", size_text(facts))
        tip = size_tooltip(facts)
        for part in ("2,655 of 2,655 cubes saved", "160 ROIs", "26 wavelengths", "format 1.2"):
            self.assertIn(part, tip)
        self.assertNotIn("older format", tip)

    def test_an_older_file_says_in_the_tooltip_that_the_next_update_converts_it(self) -> None:
        facts = ScanFileFacts(self.PATH, 626_000_000, 2655, 2655, 160, 26, "1.1")
        self.assertIn("older format", size_tooltip(facts))

    def test_no_file_and_an_unreadable_file(self) -> None:
        self.assertEqual(size_text(None), NOT_MADE_TEXT)
        self.assertIn(UNREADABLE_TEXT, size_text(ScanFileFacts(self.PATH, 10, error="truncated file")))

    def test_the_header_shows_path_and_size_and_nothing_without_a_session(self) -> None:
        host = QtWidgets.QWidget()
        header = ScanFileHeader(host)
        header.show_facts(self.PATH, ScanFileFacts(self.PATH, 201_000_000, 2655, 2655, 160, 26, "1.2"))
        self.assertEqual(header.path_label().path(), self.PATH)
        self.assertEqual(header.path_label().full_text(), str(self.PATH))
        self.assertIn("MB", header.size_label_text())
        self.assertEqual(_entries(header.path_label()), [COPY_PATH_TEXT])  # E:/data/... is not on this machine: copy only
        header.show_facts(None, None)
        self.assertEqual(header.size_label_text(), "")
        self.assertIsNone(header.path_label().build_menu())
        self.assertEqual(header.minimumSizeHint().width(), 0)  # never sets the panel's width
        host.close()

    def test_the_path_keeps_its_end_when_cut(self) -> None:
        host = QtWidgets.QWidget()
        header = ScanFileHeader(host)
        header.show_facts(self.PATH, None)
        label = header.path_label()
        label.resize(120, 20)
        self.assertTrue(label.text().startswith("\u2026"))
        self.assertTrue(label.text().endswith("scan.h5"))
        host.close()


class SensorgramTitleRowTests(unittest.TestCase):
    def test_the_header_sits_in_the_dock_title_row_and_survives_a_rebuilt_title_bar(self) -> None:
        from lspr_imaging_app.panels.dock_container import PanelContainer

        window = QtWidgets.QMainWindow()
        dock = PanelContainer("Sensorgram", QtWidgets.QWidget(), window)
        header = ScanFileHeader(dock)
        dock.set_title_widget(header)
        self.assertIs(dock.title_widget(), header)
        self.assertTrue(dock.titleBarWidget().isAncestorOf(header))
        dock.refresh_theme()  # a theme change builds the title bar again
        self.assertTrue(dock.titleBarWidget().isAncestorOf(header))
        window.close()


if __name__ == "__main__":
    unittest.main()

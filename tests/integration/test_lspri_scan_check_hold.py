"""The out-of-date check of the scan file waits while nothing shows its answer (2026-11-23), and runs alongside the building of a new file's view.

Two separate reasons hold it: the user's Live / Paused choice (`set_paused`) and "the Spectra and Sensorgram docks are both hidden"
(`set_displays_hidden`). They must not overwrite each other: the user's choice is what it was when the displays come back. Reason: the check's
snapshot of the app's inputs runs on the GUI thread and froze the window for seconds after every mask edit while both panels were hidden.

After a load the check starts from the file's header at once (it needs only the cell hashes) instead of after the view (~45 s each on the LbL
session); its answer is held until the view is shown, and asked again when the view's cell hashes are not the header's.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app import app_rewrite
    from lspr_imaging_app.analysis.display_scan import DisplayScan
    from lspr_imaging_app.analysis.scan_results import ScanResultsModule
    from lspr_imaging_app.analysis.scan_store import ScanHeader
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402
from PyQt6.QtCore import QObject, pyqtSignal  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

_app = QApplication.instance() or QApplication([])


def _module() -> ScanResultsModule:
    module = ScanResultsModule(lambda: None, scan_running=lambda: False)
    module._file = object()  # a scan file is loaded: a request for a check is not ignored
    module._path = Path("scan.h5")
    return module


class CheckHoldTests(unittest.TestCase):
    def test_a_request_while_displays_are_hidden_waits_and_runs_when_one_is_shown(self) -> None:
        module = _module()
        module.set_displays_hidden(True)
        module.request_check()
        self.assertFalse(module._timer.isActive())
        self.assertTrue(module.check_is_waiting())
        module.set_displays_hidden(False)
        self.assertTrue(module._timer.isActive())
        self.assertFalse(module.check_is_waiting())

    def test_nothing_requested_means_nothing_runs_when_the_displays_come_back(self) -> None:
        module = _module()
        module.set_displays_hidden(True)
        module.set_displays_hidden(False)
        self.assertFalse(module._timer.isActive())

    def test_a_check_already_waiting_on_its_timer_is_held_back_by_hiding(self) -> None:
        module = _module()
        module.request_check()
        self.assertTrue(module._timer.isActive())
        module.set_displays_hidden(True)
        self.assertFalse(module._timer.isActive())
        self.assertTrue(module.check_is_waiting())

    def test_the_users_pause_survives_the_displays_hiding_and_coming_back(self) -> None:
        module = _module()
        module.set_paused(True)
        module.set_displays_hidden(True)
        module.request_check()
        module.set_displays_hidden(False)  # the displays are back, but the user still has it paused
        self.assertFalse(module._timer.isActive())
        self.assertTrue(module.check_is_waiting())
        module.set_paused(False)
        self.assertTrue(module._timer.isActive())

    def test_going_live_while_the_displays_are_hidden_does_not_start_a_check(self) -> None:
        module = _module()
        module.set_paused(True)
        module.set_displays_hidden(True)
        module.request_check()
        module.set_paused(False)
        self.assertFalse(module._timer.isActive())
        self.assertTrue(module.check_is_waiting())
        module.set_displays_hidden(False)
        self.assertTrue(module._timer.isActive())

    def test_a_forced_start_while_held_waits_instead_of_running(self) -> None:
        module = _module()
        module.set_displays_hidden(True)
        module._start_check()  # e.g. the check right after the file was paired
        self.assertFalse(module.is_checking())
        self.assertTrue(module.check_is_waiting())


def _header(hashes) -> ScanHeader:
    cell_hash = np.asarray(hashes, dtype=np.uint64).reshape(-1, 1)
    n = cell_hash.shape[0]
    return ScanHeader(
        path=Path("scan.h5"), attrs={}, cube_indices=tuple(range(n)), roi_ids=(1,), wavelength_nm=(500.0,), methods=("mean",), cell_hash=cell_hash,
        recipe_id=np.zeros((n, 1), dtype=np.int32), layout_id=np.zeros(n, dtype=np.int32),
    )


def _view(header: ScanHeader) -> DisplayScan:
    n = len(header.cube_indices)
    return DisplayScan(
        file=header, cube_indices=header.cube_indices, roi_ids=(1,), wavelength_nm=header.wavelength_nm, method="mean",
        mean=np.ones((n, 1, 1, 2)), has_pixels=np.ones((n, 1, 1), dtype=bool), sample_pixels=np.ones((n, 1, 1), dtype=np.uint32),
        mask_touched=np.zeros((n, 1, 1), dtype=bool), cell_hash=header.cell_hash, content_key="k", details=None,
    )


class CheckAlongsideTheViewTests(unittest.TestCase):
    STALE = (frozenset({1}), "", None)

    def setUp(self) -> None:
        self.module = _module()
        self.header = _header([5, 6])

    def load(self) -> None:
        """A new file's header arrives; its view is being built."""
        with mock.patch.object(self.module, "_pair"), mock.patch.object(self.module, "_start_check") as start:
            self.module._on_loaded(self.module._generation, self.header, None)
        self.assertEqual(start.call_count, 1, "the check did not start with the header")
        self.assertTrue(self.module._publish_after_pairing)

    def test_the_answer_waits_for_the_view_and_is_shown_with_it(self) -> None:
        self.load()
        self.module._on_checked(self.module._generation, self.STALE, None)
        self.assertIsNone(self.module.stale_cubes(), "out-of-date marks shown before the numbers they describe")
        changes: list[int] = []
        self.module.staleness_changed.connect(lambda: changes.append(1))
        self.module._on_paired(self.module._pair_generation, _view(_header([5, 6])), None)
        self.assertEqual(self.module.stale_cubes(), frozenset({1}))
        self.assertEqual(len(changes), 1)

    def test_a_view_that_arrives_first_waits_for_the_answer(self) -> None:
        self.load()
        self.module._on_paired(self.module._pair_generation, _view(_header([5, 6])), None)
        self.assertIsNone(self.module.stale_cubes())
        self.module._on_checked(self.module._generation, self.STALE, None)
        self.assertEqual(self.module.stale_cubes(), frozenset({1}))

    def test_other_cell_hashes_in_the_view_throw_the_answer_away_and_check_again(self) -> None:
        self.load()
        self.module._on_checked(self.module._generation, self.STALE, None)
        with mock.patch.object(self.module, "_start_check") as start:
            self.module._on_paired(self.module._pair_generation, _view(_header([5, 7])), None)  # a scan wrote cube 1 between the two reads
            _app.processEvents()
        self.assertIsNone(self.module.stale_cubes())
        self.assertEqual(start.call_count, 1)
        np.testing.assert_array_equal(self.module._file.cell_hash.ravel(), [5, 7])  # the next check compares the view's hashes

    def test_a_reload_drops_an_answer_kept_for_the_old_file(self) -> None:
        self.load()
        self.module._on_checked(self.module._generation, self.STALE, None)
        with mock.patch.object(Path, "exists", return_value=True), mock.patch.object(self.module, "_start_thread"):  # (no file is read)
            self.module.reload()
        self.assertIsNone(self.module._pending_check)


class _FakeDock(QObject):
    visibilityChanged = pyqtSignal(bool)


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[bool] = []

    def set_displays_hidden(self, hidden: bool) -> None:
        self.calls.append(hidden)


class DockWiringTests(unittest.TestCase):
    def test_the_check_is_held_only_while_both_docks_are_hidden(self) -> None:
        recorder, spectra, sensorgram = _Recorder(), _FakeDock(), _FakeDock()
        app_rewrite._wire_check_follows_displays(recorder, {"Spectra": spectra, "Sensorgram": sensorgram})
        spectra.visibilityChanged.emit(False)
        self.assertEqual(recorder.calls[-1], False)  # the Sensorgram is still shown
        sensorgram.visibilityChanged.emit(False)
        self.assertEqual(recorder.calls[-1], True)
        spectra.visibilityChanged.emit(True)
        self.assertEqual(recorder.calls[-1], False)


if __name__ == "__main__":
    unittest.main()

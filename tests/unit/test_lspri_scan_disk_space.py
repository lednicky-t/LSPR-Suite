"""`analysis/scan_disk_space.py`: the room check before a scan and the "drive is full" explanation after a failed write (2026-12-23: a scan
failed after 30 minutes with HDF5's "Can't decrement id ref count (unable to extend file properly)" on a full drive and left scan.h5 unreadable).

The exact growth count (`unwritten_chunk_bytes` via `ScanStore.bytes_to_add`) is tested on a real scan file in
`tests/unit/test_lspri_scan_local_staleness.py`; the task wiring in `tests/integration/test_lspri_analysis_scan_task.py`. No Qt.
"""

from __future__ import annotations

import errno
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import scan_disk_space
    from lspr_imaging_app.analysis.scan_disk_space import SPARE_BYTES, ScanDiskFull, disk_full_error, free_bytes, room_shortfall
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

GB = 10**9


class RoomBeforeTheRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = Path("E:/data/session/analysis/scan.h5")

    def _free(self, n_bytes: int):
        return mock.patch.object(scan_disk_space, "free_bytes", return_value=n_bytes)

    def test_a_run_that_fits_with_the_spare_room_goes_ahead(self) -> None:
        with self._free(11 * GB + SPARE_BYTES):
            self.assertIsNone(room_shortfall(self.path, 11 * GB))

    def test_a_run_that_would_eat_the_spare_room_is_refused_with_the_drive_and_the_sizes(self) -> None:
        with self._free(11 * GB):
            message = room_shortfall(self.path, int(10.9 * GB))
        self.assertIsNotNone(message)
        for part in ("E:\\", "adds 10.9 GB", "11.0 GB is free", "Nothing was scanned"):
            self.assertIn(part, message)

    def test_a_run_that_adds_nothing_is_never_refused(self) -> None:
        """A rerun of cubes already on disk rewrites them in place: no check, even on a full drive."""
        with self._free(0):
            self.assertIsNone(room_shortfall(self.path, 0))

    def test_free_bytes_asks_the_nearest_folder_that_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertGreater(free_bytes(Path(tmp) / "not" / "made" / "yet" / "scan.h5"), 0)


class FullDriveAfterAFailureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = Path("E:/data/session/analysis/scan.h5")

    def _free(self, n_bytes: int):
        return mock.patch.object(scan_disk_space, "free_bytes", return_value=n_bytes)

    def test_the_hdf5_error_of_2026_12_23_on_a_full_drive_is_named_as_a_full_drive(self) -> None:
        """HDF5 gave only this text; the operating system's "No space left" went to a log line of its own. The free space decides."""
        error = RuntimeError("Can't decrement id ref count (unable to extend file properly)")
        with self._free(0):
            full = disk_full_error(self.path, error)
        self.assertIsInstance(full, ScanDiskFull)
        self.assertIn("Drive E:\\ is full (0 MB free)", str(full))
        self.assertIn("Update again", str(full))

    def test_an_error_that_says_no_space_left_is_named_even_after_space_came_back(self) -> None:
        cause = OSError(errno.ENOSPC, "No space left on device")
        try:
            try:
                raise cause
            except OSError as exc:
                raise RuntimeError("Unable to synchronously flush file") from exc
        except RuntimeError as error:
            with self._free(50 * GB):
                self.assertIsInstance(disk_full_error(self.path, error), ScanDiskFull)

    def test_another_error_with_room_on_the_drive_is_left_as_it_is(self) -> None:
        with self._free(50 * GB):
            self.assertIsNone(disk_full_error(self.path, RuntimeError("unable to extend file properly")))
            self.assertIsNone(disk_full_error(self.path, PermissionError("access denied")))

    def test_a_drive_that_is_gone_is_not_called_full(self) -> None:
        with mock.patch.object(scan_disk_space, "free_bytes", side_effect=FileNotFoundError("no drive")):
            self.assertIsNone(disk_full_error(self.path, OSError("write failed")))

    def test_a_full_drive_error_is_an_os_error(self) -> None:
        """So every caller that already handles a failed save (`except OSError`) handles this one too."""
        self.assertTrue(issubclass(ScanDiskFull, OSError))


if __name__ == "__main__":
    unittest.main()

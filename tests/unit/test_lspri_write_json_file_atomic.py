"""Regression test: the app's one file writer (`atomic_files.py`, which backs the session autosave, the session index, mask PNGs,
app settings and metadata sidecars) must write atomically and durably. Before it existed the JSON was written directly via
Path.write_text() (a crash mid-write left a truncated file), and until 2026-12-17 there were two copies of the writer and no fsync
(`docs/session_save_load_audit_2026-12-17.md` S1, S9): a power cut could leave the renamed file full of zeros.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from tests._paths import REPO_ROOT, ensure_repo_paths

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from lspr_imaging_app.atomic_files import write_bytes_atomic, write_json_atomic as write_json_file  # noqa: E402


class TestWriteJsonFileAtomic(unittest.TestCase):
    def test_round_trips_normally(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.json"
            write_json_file(path, {"a": 1, "b": [1, 2, 3]})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"a": 1, "b": [1, 2, 3]})

    def test_creates_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "dir" / "session.json"
            write_json_file(path, {"ok": True})
            self.assertTrue(path.exists())

    def test_no_leftover_temp_file_after_a_successful_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.json"
            write_json_file(path, {"a": 1})
            leftovers = [p for p in Path(tmp).iterdir() if p != path]
            self.assertEqual(leftovers, [])

    def test_a_failed_write_leaves_the_previous_file_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.json"
            write_json_file(path, {"version": 1})
            original_bytes = path.read_bytes()

            # A payload that can't be JSON-serialized fails inside
            # json.dumps(), before any file I/O happens - the simplest way
            # to prove the previous file survives a failed write attempt
            # untouched (an atomic writer never touches the real path until
            # the new content is fully written).
            with self.assertRaises(TypeError):
                write_json_file(path, {"version": 2, "bad": object()})

            self.assertEqual(path.read_bytes(), original_bytes, "the previous file must survive a failed write")
            leftovers = [p for p in Path(tmp).iterdir() if p != path]
            self.assertEqual(leftovers, [], "a failed write must not leave a stray temp file behind")

    def test_temp_file_is_cleaned_up_if_the_replace_step_itself_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.json"
            write_json_file(path, {"version": 1})
            original_bytes = path.read_bytes()

            import os
            import lspr_imaging_app.atomic_files as workspace_module

            real_replace = os.replace

            def _failing_replace(*args, **kwargs):
                raise OSError("simulated crash during rename")

            workspace_module.os.replace = _failing_replace
            try:
                with self.assertRaises(OSError):
                    write_json_file(path, {"version": 2})
            finally:
                workspace_module.os.replace = real_replace

            self.assertEqual(path.read_bytes(), original_bytes, "the previous file must survive a failed replace")
            leftovers = [p for p in Path(tmp).iterdir() if p != path]
            self.assertEqual(leftovers, [], "a failed replace must not leave a stray temp file behind")

    def test_the_data_is_flushed_to_the_disk_before_the_rename(self) -> None:
        """Without the fsync, a power cut after the rename can leave the target full of zeros (S1)."""
        import os
        from unittest import mock

        import lspr_imaging_app.atomic_files as module

        calls: list[str] = []
        real_fsync, real_replace = os.fsync, os.replace
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(module.os, "fsync", side_effect=lambda fd: (calls.append("fsync"), real_fsync(fd))[1]), \
                mock.patch.object(module.os, "replace", side_effect=lambda a, b: (calls.append("replace"), real_replace(a, b))[1]):
            write_json_file(Path(tmp) / "session.json", {"a": 1})
        self.assertEqual(calls, ["fsync", "replace"])

    def test_bytes_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.png"
            self.assertEqual(write_bytes_atomic(path, b"\x89PNG data"), 9)
            self.assertEqual(path.read_bytes(), b"\x89PNG data")


if __name__ == "__main__":
    unittest.main()

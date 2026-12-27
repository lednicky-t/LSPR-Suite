"""App-level settings round trip for the LSPRimaging Evaluation rewrite.

**Only runs on the `apps/LSPRi/eva` submodule's `rewrite` branch** - see
`tests/unit/test_lspri_rewrite_analysis_core.py`'s docstring for why.

`storage/app_settings.py` (2026-09-26) is the rewrite's first app-level
persistence layer - before it, nothing survived a restart at all (not even
theme or window size), which is the bug this file exists to prevent
regressing. Deliberately lenient on read failures (unlike
`storage/session.py`'s `load_session`, which raises): losing a session file
looks identical to "this dataset was never analyzed", which matters; losing
convenience settings (last folder, theme, window size) does not, so this
falls back to defaults silently rather than blocking startup.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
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
    from lspr_imaging_app.atomic_files import write_bytes_atomic
    from lspr_imaging_app.storage.app_settings import (
        APP_SETTINGS_SCHEMA_NAME,
        AppSettings,
        BackgroundSettingsFile,
        load_app_settings,
        save_app_settings,
    )
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class AppSettingsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self._tmp.name) / "settings.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_a_missing_file_loads_as_defaults(self) -> None:
        self.assertEqual(load_app_settings(self.path), AppSettings())

    def test_every_field_round_trips(self) -> None:
        state = AppSettings(
            last_dataset_folder=r"C:\datasets\run7",
            auto_reopen_last_dataset=False,
            theme="bright",
            main_window_geometry="Z2VvbWV0cnk=",
            main_window_state="c3RhdGU=",
            active_layout_preset="Analysis",
            layout_presets={"Analysis": "YmxvYg=="},
        )
        save_app_settings(state, self.path)
        self.assertEqual(load_app_settings(self.path), state)

    def test_a_file_with_the_retired_workflow_fields_still_loads(self) -> None:
        """The Workflow panel's three fields were removed 2026-11-11; a settings file written before must keep its other
        values (an unknown key is ignored), not fall back to defaults."""
        import json

        save_app_settings(AppSettings(theme="bright", last_dataset_folder=r"C:\datasets\run7"), self.path)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        payload.update(
            auto_apply_preset_on_stage_change=True,
            active_workflow_stage="ANALYSIS",
            expanded_subsections={"DATASET:Summary": True},
        )
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        loaded = load_app_settings(self.path)
        self.assertEqual(loaded.theme, "bright")
        self.assertEqual(loaded.last_dataset_folder, r"C:\datasets\run7")

    def test_defaults_favor_auto_reopen_and_dark_theme(self) -> None:
        """The maintainer's explicit choice (2026-09-26): auto-reopen is on
        by default, changeable in Edit -> Preferences - not an opt-in."""
        defaults = AppSettings()
        self.assertTrue(defaults.auto_reopen_last_dataset)
        self.assertEqual(defaults.theme, "dark")
        self.assertIsNone(defaults.last_dataset_folder)

    def test_an_unrecognised_schema_falls_back_to_defaults(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"schema_name": "something_else"}), encoding="utf-8")
        self.assertEqual(load_app_settings(self.path), AppSettings())

    def test_a_future_major_version_falls_back_to_defaults(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"schema_name": APP_SETTINGS_SCHEMA_NAME, "schema_version": "99.0"}), encoding="utf-8"
        )
        self.assertEqual(load_app_settings(self.path), AppSettings())

    def test_corrupt_json_falls_back_to_defaults_rather_than_raising(self) -> None:
        """Unlike `load_session`, a broken app-settings file must never
        block startup - see module docstring."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("{not valid json", encoding="utf-8")
        self.assertEqual(load_app_settings(self.path), AppSettings())

    def test_unknown_extra_keys_are_ignored(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({
                "schema_name": APP_SETTINGS_SCHEMA_NAME,
                "schema_version": "1.0",
                "theme": "bright",
                "a_future_field_this_build_does_not_know": 123,
            }),
            encoding="utf-8",
        )
        self.assertEqual(load_app_settings(self.path).theme, "bright")


class BackgroundSettingsFileTest(unittest.TestCase):
    """The running app writes the settings file on a thread of its own (a busy disk froze the window 0.4-1.0 s at launch)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self._tmp.name) / "settings.json"
        self.threads: list[str] = []
        self.written: list[bytes] = []
        self.gate = threading.Event()  # a write waits here: a slow disk the test controls
        self.gate.set()

    def tearDown(self) -> None:
        self.gate.set()
        self._tmp.cleanup()

    def _write(self, path: Path, data: bytes) -> None:
        self.threads.append(threading.current_thread().name)
        self.assertTrue(self.gate.wait(10.0))
        self.written.append(data)
        write_bytes_atomic(path, data)

    def _file(self) -> BackgroundSettingsFile:
        return BackgroundSettingsFile(self.path, write=self._write)

    def test_the_file_is_written_off_the_calling_thread_with_the_same_contents(self) -> None:
        state = AppSettings(theme="bright", ui_state={"a/b": [1, 2]})
        settings_file = self._file()
        settings_file.save(state)
        self.assertTrue(settings_file.close())
        self.assertEqual(self.threads, ["app-settings-writer"])
        self.assertEqual(load_app_settings(self.path), state)
        reference = Path(self._tmp.name) / "reference.json"
        save_app_settings(state, reference)
        self.assertEqual(self.path.read_bytes(), reference.read_bytes())

    def test_the_newest_save_wins_and_replaces_the_waiting_one(self) -> None:
        settings_file = self._file()
        self.gate.clear()
        settings_file.save(AppSettings(theme="first"))
        self._wait_for(lambda: len(self.threads) == 1)  # the first write has started and waits on the disk
        settings_file.save(AppSettings(theme="second"))
        settings_file.save(AppSettings(theme="third"))
        self.gate.set()
        self.assertTrue(settings_file.close())
        self.assertEqual([json.loads(data)["theme"] for data in self.written], ["first", "third"])
        self.assertEqual(load_app_settings(self.path).theme, "third")

    def test_the_settings_are_copied_when_saved_not_when_written(self) -> None:
        state = AppSettings(ui_state={"a/b": 1})
        settings_file = self._file()
        self.gate.clear()
        settings_file.save(state)
        state.ui_state["a/b"] = 2  # changed on the GUI thread while the write waits
        self.gate.set()
        self.assertTrue(settings_file.close())
        self.assertEqual(load_app_settings(self.path).ui_state, {"a/b": 1})

    def test_close_waits_for_the_last_write(self) -> None:
        settings_file = self._file()
        self.gate.clear()
        settings_file.save(AppSettings(theme="at quit"))
        threading.Timer(0.2, self.gate.set).start()
        self.assertTrue(settings_file.close(timeout_s=10.0))
        self.assertEqual(load_app_settings(self.path).theme, "at quit")

    def test_close_gives_up_on_a_stuck_disk_with_a_warning(self) -> None:
        settings_file = self._file()
        self.gate.clear()
        settings_file.save(AppSettings(theme="stuck"))
        with self.assertLogs("lspr_imaging_app.storage.app_settings", "WARNING") as logs:
            self.assertFalse(settings_file.close(timeout_s=0.1))
        self.assertIn("may not be saved", logs.output[0])
        self.gate.set()  # let the stuck write end before the folder is removed
        self.assertTrue(settings_file.wait_idle(10.0))

    def test_a_failed_write_is_logged_and_the_next_save_writes_again(self) -> None:
        calls: list[bytes] = []

        def write(path: Path, data: bytes) -> None:
            calls.append(data)
            if len(calls) == 1:
                raise OSError("disk full")
            write_bytes_atomic(path, data)

        settings_file = BackgroundSettingsFile(self.path, write=write)
        with self.assertLogs("lspr_imaging_app.storage.app_settings", "WARNING") as logs:
            settings_file.save(AppSettings(theme="lost"))
            self.assertTrue(settings_file.wait_idle(10.0))
        self.assertIn("disk full", "\n".join(logs.output))
        settings_file.save(AppSettings(theme="kept"))
        self.assertTrue(settings_file.close())
        self.assertEqual(load_app_settings(self.path).theme, "kept")

    def test_a_save_after_close_is_written_at_once(self) -> None:
        settings_file = self._file()
        self.assertTrue(settings_file.close())  # nothing was saved: no thread to wait for
        settings_file.save(AppSettings(theme="late"))
        self.assertEqual(self.threads, [threading.current_thread().name])
        self.assertEqual(load_app_settings(self.path).theme, "late")

    def _wait_for(self, condition) -> None:
        deadline = time.monotonic() + 10.0
        while not condition():
            self.assertLess(time.monotonic(), deadline, "the writer thread did not start")
            time.sleep(0.005)


if __name__ == "__main__":
    unittest.main()

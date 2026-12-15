from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from PyQt6 import QtWidgets
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QMessageBox

from tests._paths import ensure_repo_paths


ensure_repo_paths()

from lspr_core import (
    LAUNCH_PROFILE_ENV_VAR,
    LAUNCH_PROFILE_CONTROL_EDITOR,
    LAUNCH_PROFILE_SIMULATION,
    launch_profile_spec,
    normalize_launch_profile,
)
from suite_launcher import updater
from suite_launcher.app import LaunchCard, MainWindow
from suite_launcher.app import _LAUNCH_CREATIONFLAGS, _settings_bool
from suite_launcher.targets import TARGETS, _candidate_paths
from suite_launcher.targets import AppTarget
from suite_launcher.version import APP_VERSION


class LauncherRegistryTests(unittest.TestCase):
    def test_candidate_paths_filters_none_values(self) -> None:
        path = Path("sample")
        self.assertEqual(_candidate_paths(None, path, None), (path,))

    def test_target_registry_contains_expected_apps(self) -> None:
        self.assertEqual(
            {target.key for target in TARGETS},
            {"slspr_acq", "slspr_eva", "lspri_acq", "lspri_eva"},
        )
        self.assertTrue(all(target.title for target in TARGETS))
        self.assertFalse(next(target for target in TARGETS if target.key == "lspri_acq").enabled)

    def test_acq_targets_put_lspr_acq_shell_on_pythonpath(self) -> None:
        # Both acquisition apps import lspr_acq_shell (the shared
        # experiment-control code). Without an explicit extra_paths entry
        # pointing at the *copied* files inside the portable bundle, they'd
        # fall back to however pip's editable install resolves the package -
        # which bakes in the absolute path of whichever machine ran
        # build_portable.ps1, and breaks on every other machine. See
        # targets.py's SUITE_ROOT-relative extra_paths for the pattern this
        # protects: lspr_ui/lspr_core/lspr_io and each app's own src get the
        # same treatment.
        for key in ("slspr_acq", "lspri_acq"):
            target = next(target for target in TARGETS if target.key == key)
            self.assertTrue(
                any(path.parts[-3:] == ("packages", "lspr_acq_shell", "src") for path in target.extra_paths),
                f"{key} extra_paths is missing packages/lspr_acq_shell/src: {target.extra_paths}",
            )

    def test_lspri_eva_runs_on_the_suite_python_with_the_shared_packages(self) -> None:
        # Found 2026-12-15 (apps/suite_launcher/docs/update_audit_2026-12-15.md): LSPRi eva only looked for
        # apps/LSPRi/eva/.venv, which the portable bundle never has, so resolve_python() fell back to
        # sys.executable - "LSPR Suite Launcher.exe" itself in the portable build - and it had no
        # PYTHONPATH for lspr_ui / lspr_core / lspr_io.
        from suite_launcher.targets import SUITE_ROOT

        target = next(target for target in TARGETS if target.key == "lspri_eva")
        self.assertIn(SUITE_ROOT / ".venv" / "python.exe", target.python_candidates)
        for package in ("lspr_ui", "lspr_core", "lspr_io"):
            self.assertIn(SUITE_ROOT / "packages" / package / "src", target.extra_paths)

    def test_launch_profile_helpers(self) -> None:
        self.assertEqual(normalize_launch_profile(" control_editor "), LAUNCH_PROFILE_CONTROL_EDITOR)
        self.assertEqual(normalize_launch_profile("unknown"), "full")
        self.assertFalse(launch_profile_spec(LAUNCH_PROFILE_CONTROL_EDITOR).show_runtime_controls)
        self.assertEqual(launch_profile_spec(LAUNCH_PROFILE_SIMULATION).source_mode, "simulation")
        self.assertFalse(launch_profile_spec(LAUNCH_PROFILE_CONTROL_EDITOR).show_recording_context)
        self.assertFalse(launch_profile_spec(LAUNCH_PROFILE_CONTROL_EDITOR).show_device_statuses)
        self.assertFalse(launch_profile_spec(LAUNCH_PROFILE_CONTROL_EDITOR).show_source_icon)
        self.assertFalse(launch_profile_spec(LAUNCH_PROFILE_CONTROL_EDITOR).show_experiment_status)
        self.assertEqual(launch_profile_spec(LAUNCH_PROFILE_CONTROL_EDITOR).window_mode_label_text, "Control Plan Editor Mode")
        self.assertTrue(launch_profile_spec(LAUNCH_PROFILE_SIMULATION).show_recording_context)
        self.assertFalse(launch_profile_spec(LAUNCH_PROFILE_SIMULATION).show_device_statuses)

    def test_target_build_command_merges_extra_env(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            script = root / "launch.py"
            script.write_text("print('ok')\n", encoding="utf-8")
            target = AppTarget(
                key="demo",
                title="Demo",
                subtitle="Demo",
                address="demo.py",
                root_candidates=(root,),
                script="launch.py",
            )
            command, cwd, env = target.build_command(extra_env={LAUNCH_PROFILE_ENV_VAR: "simulation"})
        self.assertEqual(command[-1], "launch.py")
        self.assertEqual(cwd, root)
        self.assertEqual(env[LAUNCH_PROFILE_ENV_VAR], "simulation")

    def test_target_build_command_can_pass_quiet_diagnostics_env(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            script = root / "launch.py"
            script.write_text("print('ok')\n", encoding="utf-8")
            target = AppTarget(
                key="demo",
                title="Demo",
                subtitle="Demo",
                address="demo.py",
                root_candidates=(root,),
                script="launch.py",
            )
            _, _, env = target.build_command(extra_env={"LSPR_QUIET_DIAGNOSTICS": "1"})
        self.assertEqual(env["LSPR_QUIET_DIAGNOSTICS"], "1")

    def test_target_build_command_can_pass_suppressed_info_logs_env(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            script = root / "launch.py"
            script.write_text("print('ok')\n", encoding="utf-8")
            target = AppTarget(
                key="demo",
                title="Demo",
                subtitle="Demo",
                address="demo.py",
                root_candidates=(root,),
                script="launch.py",
            )
            _, _, env = target.build_command(extra_env={"LSPR_SUPPRESS_DIAGNOSTIC_INFO_LOGS": "1"})
        self.assertEqual(env["LSPR_SUPPRESS_DIAGNOSTIC_INFO_LOGS"], "1")

    def test_settings_bool_parses_common_string_values(self) -> None:
        settings = QSettings("LSPR Suite", "Launcher Test")
        settings.setValue("flag_true", "false")
        settings.setValue("flag_one", "1")
        settings.setValue("flag_zero", "0")

        self.assertFalse(_settings_bool(settings, "flag_true", True))
        self.assertTrue(_settings_bool(settings, "flag_one", False))
        self.assertFalse(_settings_bool(settings, "flag_zero", True))

    def test_launch_card_states_and_inline_mode_chip(self) -> None:
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.assertIsNotNone(app)
        target = next(target for target in TARGETS if target.key == "slspr_acq")
        diagnostics_profile = "normal"
        cycle_calls = 0

        def _cycle_diagnostics_profile() -> None:
            nonlocal diagnostics_profile, cycle_calls
            cycle_calls += 1
            diagnostics_profile = "debug"

        def _diagnostics_profile_text() -> str:
            return diagnostics_profile.capitalize()

        card = LaunchCard(
            target,
            theme=type("Theme", (), {"accent": "#4C8BF5", "accent_soft": "#183563"})(),
            launch_callback=lambda _target: None,
            profile_key_callback=lambda: "full",
            profile_cycle_callback=lambda: None,
            profile_text_callback=lambda: "Full",
            profile_tooltip_callback=lambda: "Full mode",
            diagnostics_profile_cycle_callback=_cycle_diagnostics_profile,
            diagnostics_profile_text_callback=_diagnostics_profile_text,
            diagnostics_profile_tooltip_callback=lambda: "Normal diagnostics.",
        )
        self.assertTrue(hasattr(card, "mode_label"))
        self.assertIn("Mode:", card.mode_label.text())
        self.assertIn("Full", card.mode_label.text())
        self.assertTrue(hasattr(card, "diagnostics_button"))
        self.assertEqual(card.diagnostics_button.text(), "Diagnostics: Normal")
        self.assertEqual(card.button.text(), "Launch")
        card.set_auto_launch_pending(True, 3)
        self.assertIn("Stop launch", card.button.text())
        card.diagnostics_button.click()
        self.assertEqual(cycle_calls, 1)
        card._update_diagnostics_button()
        self.assertEqual(card.diagnostics_button.text(), "Diagnostics: Debug")
        card.set_running(True)
        self.assertEqual(card.button.text(), "Kill")
        card.set_running(False)
        self.assertEqual(card.button.text(), "Launch")


class MainWindowLaunchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.window = MainWindow()

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()

    def test_launch_target_suppresses_the_console_window(self) -> None:
        # Launched apps run on python.exe, a console-subsystem binary that
        # otherwise pops up an empty console window on Windows - see
        # _LAUNCH_CREATIONFLAGS. stdout/stderr piping is handle-based, not
        # window-based, so this must not affect output capture.
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            script = root / "launch.py"
            script.write_text("print('ok')\n", encoding="utf-8")
            target = AppTarget(
                key="demo",
                title="Demo",
                subtitle="Demo",
                address="demo.py",
                root_candidates=(root,),
                script="launch.py",
            )

            mock_process = mock.Mock()
            mock_process.stdout = mock.Mock()
            mock_process.stdout.readline = mock.Mock(return_value="")
            mock_process.poll.return_value = None

            with mock.patch("suite_launcher.app.subprocess.Popen", return_value=mock_process) as popen_mock:
                self.window._launch_target(target)

        popen_mock.assert_called_once()
        self.assertEqual(popen_mock.call_args.kwargs["creationflags"], _LAUNCH_CREATIONFLAGS)
        self.assertEqual(popen_mock.call_args.kwargs["stdout"], subprocess.PIPE)

    def test_launch_target_enables_console_logging_for_every_app(self) -> None:
        # LSPR_CONSOLE_LOG makes an app (currently LSPRi eva - see its
        # _configure_logging) stream its full DEBUG+ log to stdout instead
        # of only its own log file, so the Console dialog and the "App exited
        # unexpectedly" crash tail have something in them - must be set
        # regardless of which app is launched, not just slspr_acq (which has
        # its own, unrelated extra env vars).
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "launch.py").write_text("print('ok')\n", encoding="utf-8")
            target = AppTarget(
                key="demo",
                title="Demo",
                subtitle="Demo",
                address="demo.py",
                root_candidates=(root,),
                script="launch.py",
            )

            mock_process = mock.Mock()
            mock_process.stdout = mock.Mock()
            mock_process.stdout.readline = mock.Mock(return_value="")
            mock_process.poll.return_value = None

            with mock.patch("suite_launcher.app.subprocess.Popen", return_value=mock_process) as popen_mock:
                self.window._launch_target(target)

        self.assertEqual(popen_mock.call_args.kwargs["env"]["LSPR_CONSOLE_LOG"], "1")

    def test_card_shows_not_running_before_the_crash_dialog_blocks(self) -> None:
        # _handle_process_exit's "App exited unexpectedly" QMessageBox is
        # modal - it blocks _refresh_running_app_statuses's loop until
        # dismissed. The card must already read "not running" by the time
        # that dialog appears, not only after the user clicks OK.
        target = TARGETS[0]
        card = self.window.cards[target.key]
        card.set_running(True)

        dead_process = mock.Mock()
        dead_process.poll.return_value = -1073741819
        dead_process.returncode = -1073741819
        self.window._processes_by_key[target.key] = [dead_process]
        self.window._process_launch_started_at[target.key] = 0.0
        self.window._process_output_tail[target.key] = []

        seen_running_state_at_dialog_time = []

        def _fake_critical(*_args, **_kwargs):
            seen_running_state_at_dialog_time.append(card._running)

        with mock.patch.object(QMessageBox, "critical", side_effect=_fake_critical) as critical_mock:
            self.window._refresh_running_app_statuses()

        critical_mock.assert_called_once()
        self.assertEqual(seen_running_state_at_dialog_time, [False])
        self.assertFalse(card._running)


class ConsoleOutputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.window = MainWindow()

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()

    def test_console_line_received_buffers_with_app_title_prefix(self) -> None:
        target = TARGETS[0]
        self.window._handle_console_line_received(target.key, "hello from the app")
        self.assertEqual(list(self.window._console_lines), [f"[{target.title}] hello from the app"])

    def test_console_line_received_uses_raw_key_for_unknown_target(self) -> None:
        self.window._handle_console_line_received("not_a_real_target", "line")
        self.assertEqual(list(self.window._console_lines), ["[not_a_real_target] line"])

    def test_show_console_dialog_prepopulates_buffered_history(self) -> None:
        target = TARGETS[0]
        self.window._handle_console_line_received(target.key, "earlier line")

        self.window._show_console_dialog()

        self.assertIsNotNone(self.window._console_dialog)
        self.assertIn("earlier line", self.window._console_dialog.text_view.toPlainText())

    def test_console_dialog_updates_live_while_open(self) -> None:
        self.window._show_console_dialog()
        self.window._handle_console_line_received(TARGETS[0].key, "a live line")
        self.assertIn("a live line", self.window._console_dialog.text_view.toPlainText())


class MainWindowUpdateCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        # Keep a strong reference - an unassigned QApplication() gets garbage
        # collected immediately, which then crashes on the next widget access.
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.window = MainWindow()

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()

    def test_update_button_exists_with_default_text(self) -> None:
        self.assertTrue(hasattr(self.window, "update_button"))
        self.assertEqual(self.window.update_button.text(), "Check for Updates")

    def test_check_for_updates_error_shows_warning_and_resets_button(self) -> None:
        with mock.patch.object(QMessageBox, "warning") as warning_mock:
            self.window._handle_update_check_finished(None, "no internet")
        warning_mock.assert_called_once()
        self.assertIn("no internet", warning_mock.call_args.args[2])
        self.assertTrue(self.window.update_button.isEnabled())
        self.assertEqual(self.window.update_button.text(), "Check for Updates")

    def test_check_for_updates_up_to_date_shows_information(self) -> None:
        release = updater.ReleaseInfo(
            tag=f"v{APP_VERSION}",
            version=updater.parse_version(APP_VERSION),
            notes="",
            download_url="https://example.invalid/bundle.zip",
            asset_name="bundle.zip",
        )
        with mock.patch.object(QMessageBox, "information") as info_mock:
            self.window._handle_update_check_finished(release, None)
        info_mock.assert_called_once()
        self.assertIn("Up to date", info_mock.call_args.args[1])

    def test_check_for_updates_newer_version_in_dev_checkout_informs_only(self) -> None:
        release = updater.ReleaseInfo(
            tag="v999.0.0",
            version=(999, 0, 0),
            notes="Adds auto-update.",
            download_url="https://example.invalid/bundle.zip",
            asset_name="bundle.zip",
        )
        with mock.patch.object(QMessageBox, "information") as info_mock, mock.patch.object(
            QMessageBox, "question"
        ) as question_mock:
            self.window._handle_update_check_finished(release, None)
        info_mock.assert_called_once()
        question_mock.assert_not_called()
        self.assertIn("v999.0.0", info_mock.call_args.args[2])
        self.assertIn("git pull", info_mock.call_args.args[2])

    def test_check_for_updates_blocks_while_a_launched_app_is_running(self) -> None:
        # Every app launched from the portable build runs on the Python
        # interpreter bundled inside this exact "LSPR Suite Launcher" folder,
        # so Windows can't rename that folder aside to apply an update while
        # one is still open - see updater/updater_main.py's swap_in_place().
        release = updater.ReleaseInfo(
            tag="v999.0.0",
            version=(999, 0, 0),
            notes="",
            download_url="https://example.invalid/bundle.zip",
            asset_name="bundle.zip",
        )
        fake_process = mock.Mock()
        fake_process.poll.return_value = None  # still running
        self.window._processes_by_key["slspr_acq"] = [fake_process]

        with mock.patch("suite_launcher.app.sys.frozen", True, create=True), mock.patch.object(
            QMessageBox, "warning"
        ) as warning_mock, mock.patch.object(QMessageBox, "question") as question_mock:
            self.window._handle_update_check_finished(release, None)

        warning_mock.assert_called_once()
        self.assertIn("Apps still running", warning_mock.call_args.args[1])
        self.assertIn("singleLSPR Acquisition", warning_mock.call_args.args[2])
        question_mock.assert_not_called()

    def test_app_release_check_up_to_date_updates_card_label(self) -> None:
        card = self.window.cards["slspr_acq"]
        card._local_version = "0.4.0"
        release = updater.AppReleaseInfo(
            repo="lednicky-t/SingleSpotLSPR-Acquisition",
            tag="v0.4.0",
            version=(0, 4, 0),
            notes="",
            published_at="2026-07-01T12:00:00Z",
        )
        self.window._handle_app_release_check_finished("slspr_acq", release, None)
        self.assertIn("up to date", card.version_label.text())

    def test_app_release_check_newer_version_updates_card_label_with_date(self) -> None:
        card = self.window.cards["slspr_acq"]
        card._local_version = "0.4.0"
        release = updater.AppReleaseInfo(
            repo="lednicky-t/SingleSpotLSPR-Acquisition",
            tag="v0.5.0",
            version=(0, 5, 0),
            notes="Adds pump calibration.",
            published_at="2026-07-01T12:00:00Z",
        )
        self.window._handle_app_release_check_finished("slspr_acq", release, None)
        self.assertIn("v0.5.0 available", card.version_label.text())
        self.assertIn("2026-07-01", card.version_label.text())
        self.assertEqual(card.version_label.toolTip(), "Adds pump calibration.")

    def test_app_release_check_error_keeps_local_version_only(self) -> None:
        card = self.window.cards["slspr_acq"]
        card._local_version = "0.4.0"
        self.window._handle_app_release_check_finished("slspr_acq", None, "no internet")
        self.assertEqual(card.version_label.text(), "v0.4.0")

    def test_check_for_updates_starts_a_worker_thread_per_app_with_a_github_repo(self) -> None:
        apps_with_repos = [target for target in TARGETS if target.github_repo]
        self.assertTrue(apps_with_repos, "expected at least one app target to declare a github_repo")
        with mock.patch("suite_launcher.app.threading.Thread") as thread_mock:
            self.window._check_app_updates()
        self.assertEqual(thread_mock.call_count, len(apps_with_repos))

"""The Suite Launcher's developer-tool card (`targets.dev_targets`): there in a source checkout, never in a released / portable Suite."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from tests._paths import REPO_ROOT, ensure_repo_paths

ensure_repo_paths()
LAUNCHER_SRC = REPO_ROOT / "apps" / "suite_launcher" / "src"
if str(LAUNCHER_SRC) not in sys.path:
    sys.path.insert(0, str(LAUNCHER_SRC))

from suite_launcher.targets import TARGETS, dev_targets  # noqa: E402


class DevTargetsTests(unittest.TestCase):
    def test_a_source_checkout_gets_the_test_monitor_card(self) -> None:
        targets = dev_targets(REPO_ROOT)
        self.assertEqual([target.key for target in targets], ["test_monitor"])
        target = targets[0]
        self.assertTrue((REPO_ROOT / target.script).is_file())  # the card launches a file that exists
        self.assertEqual(target.resolve_root(), REPO_ROOT)
        self.assertEqual((target.github_repo, target.version_file), ("", ""))  # no update check, no version label

    def test_a_folder_without_tests_or_tool_gets_no_card(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(dev_targets(Path(folder)), [])  # what a portable build looks like
            (Path(folder) / "tools").mkdir()
            (Path(folder) / "tools" / "test_monitor.py").write_text("", encoding="utf-8")
            self.assertEqual(dev_targets(Path(folder)), [])  # the tool alone is not enough: there must be tests to run

    def test_the_released_registry_is_untouched(self) -> None:
        self.assertNotIn("test_monitor", {target.key for target in TARGETS})


if __name__ == "__main__":
    unittest.main()

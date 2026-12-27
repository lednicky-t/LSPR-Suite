"""`apps/run_bootstrap.py`: an app's ``run.py`` must load that app's own ``main.py``.

Every app has a top-level ``main.py`` and the project's environment installs every app in editable mode, so all their ``src`` folders are
on ``sys.path`` already. The bootstrap used to skip a folder that was present, and LSPRi Evaluation's ``run.py`` then imported singleLSPR
Acquisition's ``main.py`` (``ImportError: cannot import name 'run'``)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

from tests._paths import REPO_ROOT

_spec = importlib.util.spec_from_file_location("run_bootstrap_under_test", REPO_ROOT / "apps" / "run_bootstrap.py")
assert _spec is not None and _spec.loader is not None
run_bootstrap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_bootstrap)

APPS_WITH_MAIN = ("apps/LSPRi/eva/src", "apps/LSPRi/acq/src", "apps/sLSPR/acq/src", "apps/sLSPR/eva/src")


class OrderTest(unittest.TestCase):
    def setUp(self) -> None:
        saved = list(sys.path)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), saved))

    def test_the_apps_folder_comes_first_even_when_already_present_later(self) -> None:
        other = str(REPO_ROOT / "apps" / "sLSPR" / "acq" / "src")
        own = str(REPO_ROOT / "apps" / "LSPRi" / "eva" / "src")
        sys.path[:] = ["somewhere", other, own.lower(), *map(str, run_bootstrap.SHARED_SRC_DIRS)]  # (another spelling of the same folder)
        run_bootstrap.bootstrap_app_environment("apps/LSPRi/eva/src")
        expected_front = [own, *map(str, run_bootstrap.SHARED_SRC_DIRS)]
        self.assertEqual(sys.path[: len(expected_front)], expected_front)
        normalised = [run_bootstrap._same_folder(entry) for entry in sys.path]
        self.assertEqual(normalised.count(run_bootstrap._same_folder(own)), 1)  # moved, not added twice
        self.assertIn("somewhere", sys.path)
        self.assertIn(other, sys.path)  # other folders stay, behind

    def test_extra_folders_come_between_the_app_and_the_shared_packages(self) -> None:
        run_bootstrap.bootstrap_app_environment("apps/LSPRi/acq/src", ["packages/lspr_acq_shell/src"])
        self.assertEqual(sys.path[:2], [str(REPO_ROOT / "apps" / "LSPRi" / "acq" / "src"), str(REPO_ROOT / "packages" / "lspr_acq_shell" / "src")])


class RealEnvironmentTest(unittest.TestCase):
    def test_each_apps_bootstrap_finds_its_own_main(self) -> None:
        """In a fresh interpreter of this environment (with whatever editable installs it has), as `run.py` does it."""
        for app_src in APPS_WITH_MAIN:
            with self.subTest(app=app_src):
                code = (
                    "import importlib.util, sys; sys.path.insert(0, sys.argv[1]); "
                    "from run_bootstrap import bootstrap_app_environment; bootstrap_app_environment(sys.argv[2]); "
                    "print(importlib.util.find_spec('main').origin)"
                )
                result = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT / "apps"), app_src], capture_output=True, text=True,
                                        timeout=60, check=True)
                self.assertEqual(Path(result.stdout.strip()), REPO_ROOT / app_src / "main.py")


if __name__ == "__main__":
    unittest.main()

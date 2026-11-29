"""No code in LSPRi Evaluation uses `QThreadPool` or `QRunnable` (the zarr rule), checked by reading the source.

**Why this test exists.** CLAUDE.md: *LSPRi dataset/zarr work runs on `threading.Thread`, never `QThreadPool`.* A `QThreadPool` worker that ends up in a
wait/read chain with an OME-Zarr read corrupts the native heap and the app dies without a Python traceback
(`apps/LSPRi/eva/docs/qthreadpool_zarr_crash_investigation.md`). The rule is written in about thirty docstrings, which does not stop someone (or an agent)
from writing `QThreadPool.globalInstance().start(...)` for a "quick" background job and finding out weeks later, on real data, as a crash on close.

The test parses every source file of the app (code only, so the docstrings that *explain* the rule are fine) and fails on any import of, or reference to,
`QThreadPool` or `QRunnable`.

**If this test fails for your new code**: use `threaded_task.ThreadedTask` (a plain `threading.Thread` with progress and cancel) or `analysis/worker.py`.
Only if the job can never touch the dataset, the scan or any OME-Zarr plane, and the maintainer agrees, add the file to `ALLOWED` with the reason.
"""

from __future__ import annotations

import ast
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src" / "lspr_imaging_app"
FORBIDDEN = {"QThreadPool", "QRunnable"}

# file (relative to the repo root, with "/") -> why a Qt pool is acceptable there. Empty on purpose: today nothing needs one.
ALLOWED: dict[str, str] = {}


def _uses(tree: ast.AST) -> list[tuple[int, str]]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            found += [(node.lineno, alias.name) for alias in node.names if alias.name in FORBIDDEN]
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN:
            found.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN:
            found.append((node.lineno, node.attr))
    return found


class NeverQThreadPoolTests(unittest.TestCase):
    def test_app_source_is_found(self):
        self.assertTrue(APP_SRC.is_dir(), f"{APP_SRC} is missing, so this test would check nothing")
        self.assertGreater(len(list(APP_SRC.rglob("*.py"))), 50)

    def test_no_qthreadpool_or_qrunnable_in_code(self):
        offenders = []
        for path in sorted(APP_SRC.rglob("*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel in ALLOWED:
                continue
            for line, name in _uses(ast.parse(path.read_text(encoding="utf-8"), filename=rel)):
                offenders.append(f"{rel}:{line}: {name}")
        self.assertEqual(offenders, [], "QThreadPool / QRunnable near the dataset (see this file's docstring for what to use instead):\n" + "\n".join(offenders))

    def test_the_check_would_notice(self):
        """A guard that cannot fail is worth nothing: feed it code that breaks the rule."""
        bad = ast.parse("from PyQt6.QtCore import QThreadPool\npool = QThreadPool.globalInstance()\nclass J(QtCore.QRunnable): pass\n")
        self.assertEqual(len(_uses(bad)), 3)
        self.assertEqual(_uses(ast.parse('"""never QThreadPool"""\n# QRunnable\nx = 1\n')), [])


if __name__ == "__main__":
    unittest.main()

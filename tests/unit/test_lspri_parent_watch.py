"""Helper processes end themselves when the app that started them is gone (`analysis/parent_watch.py`, 2026-12-01).

Found 2026-12-01: 18 Sensorgram helpers (~0.5 GB each) left over from one day's launches, because the Sensorgram helper pool was the only pool
without the parent watch the scan workers have. Pinned: the watch really ends a process whose parent is gone; the Sensorgram helper and the scan
workers both get it."""

from __future__ import annotations

import subprocess
import sys
import time
import unittest
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import parent_watch, scan, trace_pool
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class ParentWatchTests(unittest.TestCase):
    def test_a_process_whose_parent_is_gone_ends_itself(self) -> None:
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        # The child would sleep for a minute; the watch (every 0.1 s here) must end it long before that, with exit code 0.
        code = (
            f"import sys, time; sys.path.insert(0, {str(APP_SRC)!r}); "
            "from lspr_imaging_app.analysis.parent_watch import start_parent_watch; "
            f"start_parent_watch({gone.pid}, 0.0, 0.1); time.sleep(60); sys.exit(3)"
        )
        started = time.perf_counter()
        child = subprocess.run([sys.executable, "-c", code], timeout=30)
        self.assertEqual(child.returncode, 0)
        self.assertLess(time.perf_counter() - started, 20.0)

    def test_a_live_parent_keeps_the_process(self) -> None:
        info = parent_watch.parent_info()
        self.assertIsNotNone(info, "psutil is a dependency of the app: the watch must be available")
        code = (
            f"import sys, time; sys.path.insert(0, {str(APP_SRC)!r}); "
            "from lspr_imaging_app.analysis.parent_watch import start_parent_watch; "
            f"start_parent_watch({info[0]}, {info[1]!r}, 0.1); time.sleep(1.0); sys.exit(3)"
        )
        child = subprocess.run([sys.executable, "-c", code], timeout=30)
        self.assertEqual(child.returncode, 3)  # ran to its own end: the watch left it alone

    def test_the_sensorgram_helper_gets_the_watch(self) -> None:
        pool = trace_pool.TracePool()
        with mock.patch.object(trace_pool, "ProcessPoolExecutor") as executor:
            pool._get()
        initargs = executor.call_args.kwargs["initargs"]
        self.assertIs(executor.call_args.kwargs["initializer"], trace_pool._init_worker)
        self.assertEqual(initargs[2], parent_watch.parent_info())
        with mock.patch.object(trace_pool, "start_parent_watch") as start:
            trace_pool._init_worker(False, None, (123, 4.5))
        start.assert_called_once_with(123, 4.5)

    def test_the_scan_workers_keep_the_watch(self) -> None:
        self.assertIs(scan._parent_info, parent_watch.parent_info)
        with mock.patch.object(scan, "_start_parent_watch") as start:
            scan._init_process(False, (123, 4.5), 0.25)
        start.assert_called_once_with(123, 4.5, 0.25)


if __name__ == "__main__":
    unittest.main()

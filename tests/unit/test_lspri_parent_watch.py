"""Helper processes end themselves when the app that started them is gone (`parent_watch.py`, 2026-12-01; moved from `analysis/` and given to the feature-map and export pools on 2026-12-02).

Found 2026-12-01: 18 Sensorgram helpers (~0.5 GB each) left over from one day's launches, because the Sensorgram helper pool was the only pool
without the parent watch the scan workers have. Pinned: the watch really ends a process whose parent is gone; the Sensorgram helper and the scan
workers, the feature map and the export both get it."""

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
    from lspr_imaging_app import parent_watch
    from lspr_imaging_app.analysis import scan, trace_pool
    import lspr_imaging_app.dataset.ome_zarr_export as ome_zarr_export
    from lspr_imaging_app.image_tools.mask import feature_map_run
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
            "from lspr_imaging_app.parent_watch import start_parent_watch; "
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
            "from lspr_imaging_app.parent_watch import start_parent_watch; "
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

    def test_the_feature_map_pool_gets_the_watch(self) -> None:
        with mock.patch.object(feature_map_run, "ProcessPoolExecutor") as executor:
            executor.return_value.submit.side_effect = RuntimeError("stop after the pool is made")  # the mocked pool never runs a job
            with self.assertRaises(RuntimeError):
                feature_map_run.ProcessMapper(processes=2)(lambda job: job, [1, 2], "prepare")
        self.assertIs(executor.call_args.kwargs["initializer"], feature_map_run._init_process)
        self.assertEqual(executor.call_args.kwargs["initargs"][1], parent_watch.parent_info())
        with mock.patch.object(feature_map_run, "start_parent_watch") as start, mock.patch.object(feature_map_run, "lower_process_priority") as lower:
            feature_map_run._init_process(True, (123, 4.5))
            feature_map_run._init_process(False)  # no parent known (psutil missing): no watch, as in the scan pools
        start.assert_called_once_with(123, 4.5)
        lower.assert_called_once_with()

    def test_the_export_pool_gets_the_watch(self) -> None:
        run = mock.Mock(maximum=3, low_priority=True)
        with mock.patch.object(ome_zarr_export, "ProcessPoolExecutor") as executor:
            ome_zarr_export._export_executor(run)
        self.assertEqual(executor.call_args.kwargs["max_workers"], 3)
        self.assertIs(executor.call_args.kwargs["initializer"], ome_zarr_export._export_worker_init)
        self.assertEqual(executor.call_args.kwargs["initargs"], (True, parent_watch.parent_info()))
        with mock.patch.object(ome_zarr_export, "start_parent_watch") as start, mock.patch.object(ome_zarr_export, "lower_process_priority") as lower:
            ome_zarr_export._export_worker_init(False, (123, 4.5))
        start.assert_called_once_with(123, 4.5)
        lower.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Let a test's scans run in the test's own process instead of starting worker processes.

Why: a scan started from the app's own wiring (the Workflow's Run button, `m.analysis_scan.start(...)` without `processes`) starts a
pool of worker processes, and starting them costs 5 to 6 s every time (each worker imports about 1,000 modules, `scan_pool.py`), more
when several test files run at once. Fourteen test files click Run in every `setUp`, so most of their time was process start-up, and
`test_lspri_step_table.py` timed out at 600 s in the full run of 2026-12-02. `ScanTask.start(processes=1)` runs the same scan in the
task thread (its docstring: "tests: 1 = in the task thread"); the numbers are identical at any worker count, which
`test_lspri_analysis_scan_task.py` pins.

Use: `scan_in_process(self)` in `setUp`, after the modules exist. Only a call that passes no `processes` is changed; a test that asks for a
pool (the warm pool tests) keeps asking for it. The pool itself stays covered by `test_lspri_analysis_scan_task.py` and `..._warm_pool.py`.
"""

from __future__ import annotations

import unittest
from unittest import mock


def scan_in_process(case: unittest.TestCase) -> None:
    """For the rest of *case*'s test: `ScanTask.start` without `processes` runs the scan in the task thread (undone by a cleanup)."""
    from lspr_imaging_app.analysis.scan_task import ScanTask

    original = ScanTask.start

    def start(self, source, **options):
        if options.get("processes") is None:
            options["processes"] = 1
        return original(self, source, **options)

    patcher = mock.patch.object(ScanTask, "start", start)
    patcher.start()
    case.addCleanup(patcher.stop)

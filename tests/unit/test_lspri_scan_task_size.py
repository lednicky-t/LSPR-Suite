"""How many cubes a scan worker is handed at once when tasks are sized by time (`scan.next_task_cubes`, 2026-12-02).

A speed knob only (the numbers are the same at any task size; `test_lspri_rewrite_scan.py` runs the worker processes with it). The rule: a task should
last about a fixed time, so cheap cubes (one ROI, chunk reads) go out many at a time and expensive ones (all ROIs, whole planes) few at a time. Design
record with the sweep: `apps/LSPRi/eva/docs/roi_subset_scan_task_size_2026-12-02.md`. No Qt, no files.
"""

from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis.scan import TASK_CUBES_MAX, next_task_cubes
except ImportError as exc:
    skip_if_lspri_rewrite_absent(exc)
    raise


def _size(seconds_per_cube, remaining=10_000, workers=4, target=4.0, start=4) -> int:
    return next_task_cubes(seconds_per_cube, target, remaining, workers, start)


class NextTaskCubesTests(unittest.TestCase):
    def test_before_a_measurement_the_start_size(self) -> None:
        self.assertEqual(_size(None), 4)

    def test_a_task_lasts_about_the_target_time(self) -> None:
        self.assertEqual(_size(0.5), 8)
        self.assertEqual(_size(0.125), 32)

    def test_cheap_cubes_are_capped(self) -> None:
        self.assertEqual(_size(0.001), TASK_CUBES_MAX)
        self.assertEqual(_size(0.0), TASK_CUBES_MAX)

    def test_expensive_cubes_go_out_one_at_a_time(self) -> None:
        # a whole plane read and prepared per frame can cost many seconds per cube: a task must not hold several, or progress and Cancel stall
        self.assertEqual(_size(10.0), 1)

    def test_more_cost_never_means_a_bigger_task(self) -> None:
        sizes = [_size(s) for s in (0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 3.0, 20.0)]
        self.assertEqual(sizes, sorted(sizes, reverse=True))

    def test_tasks_shrink_at_the_end(self) -> None:
        self.assertEqual(_size(0.01, remaining=320), 40)  # half a fair share of 4 workers
        self.assertEqual(_size(0.01, remaining=3), 3)
        self.assertEqual(_size(None, remaining=1), 1)

    def test_the_end_never_shrinks_tasks_below_a_quarter(self) -> None:
        # shrinking all the way down brought the starved workers back
        self.assertEqual(_size(0.01, remaining=80), TASK_CUBES_MAX // 4)
        self.assertEqual(_size(0.5, remaining=20), 3)  # timed size 8, half a fair share 3
        self.assertEqual(_size(0.5, remaining=8), 2)

    def test_every_cube_is_handed_out_exactly_once(self) -> None:
        for total in (1, 5, 63, 768, 2655):
            handed, left = 0, total
            while left:
                size = _size(0.08, remaining=left)
                self.assertTrue(1 <= size <= min(left, TASK_CUBES_MAX))
                handed, left = handed + size, left - size
            self.assertEqual(handed, total)


if __name__ == "__main__":
    unittest.main()

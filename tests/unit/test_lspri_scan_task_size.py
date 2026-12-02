"""How many cubes a scan worker is handed at once (`scan_task.cubes_per_task`, 2026-12-02).

A speed knob only (the numbers are the same at any task size; `scan_cubes` is pinned for that elsewhere). The rule: a run that computes one ROI per
cube hands out big tasks (the workers were starved by small ones), a run that computes every ROI keeps the old 4. Design record:
`apps/LSPRi/eva/docs/roi_subset_scan_task_size_2026-12-02.md`. No Qt application, no files.
"""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis.scan_task import CUBES_PER_TASK_MAX, CUBES_PER_TASK_MIN, cubes_per_task
except ImportError as exc:
    skip_if_lspri_rewrite_absent(exc)
    raise


def _job(n_rois: int, subset: int | None):
    """A stand-in for a CubeJob: only the two things the rule reads."""
    return SimpleNamespace(rois=SimpleNamespace(n=n_rois), roi_subset=None if subset is None else tuple(range(subset)))


class CubesPerTaskTests(unittest.TestCase):
    def test_one_roi_per_cube_gets_the_biggest_tasks(self) -> None:
        self.assertEqual(cubes_per_task([_job(160, 1)] * 10), CUBES_PER_TASK_MAX)
        self.assertEqual(CUBES_PER_TASK_MAX, 64)

    def test_every_roi_keeps_the_old_task_size(self) -> None:
        self.assertEqual(cubes_per_task([_job(160, None)] * 10), CUBES_PER_TASK_MIN)
        self.assertEqual(CUBES_PER_TASK_MIN, 4)
        self.assertEqual(cubes_per_task([_job(160, 160)] * 10), CUBES_PER_TASK_MIN)  # a subset that is every ROI is a whole cube

    def test_size_shrinks_as_more_rois_are_computed(self) -> None:
        sizes = [cubes_per_task([_job(160, k)] * 5) for k in (1, 4, 8, 16, 32, 64, 100, 160)]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        self.assertEqual(cubes_per_task([_job(160, 16)] * 5), 16)

    def test_mixed_run_uses_the_average_roi_count(self) -> None:
        # 4 cubes computed whole + 4 with one ROI: 80.5 ROIs per cube on average -> 3 -> raised to the minimum, not the maximum
        self.assertEqual(cubes_per_task([_job(160, None)] * 4 + [_job(160, 1)] * 4), CUBES_PER_TASK_MIN)

    def test_no_jobs_and_never_outside_the_limits(self) -> None:
        self.assertEqual(cubes_per_task([]), CUBES_PER_TASK_MIN)
        for rois in (1, 2, 7, 50, 160, 1000):
            for subset in (None, 1, min(rois, 3)):
                size = cubes_per_task([_job(rois, subset)] * 3)
                self.assertTrue(CUBES_PER_TASK_MIN <= size <= CUBES_PER_TASK_MAX)


if __name__ == "__main__":
    unittest.main()

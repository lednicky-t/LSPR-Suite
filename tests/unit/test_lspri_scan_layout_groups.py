"""The scan hands workers the cubes that need the same pixel layouts next to each other (`scan.group_by_layouts`, 2026-12-07).

Why: with the position correction on, neighbouring cubes flip between snapped positions, and a worker rebuilt the 26 layouts of a position each
time it met it again (LbL: layout work 475 -> 193 s, scan 120 -> 75 s; `docs/corrections_unification_plan_2026-12-06.md` section 16). The order
must stay exactly as given when every cube has the same layouts (the usual run), and grouping only changes when a cube is computed, never
its numbers (the real-data check was bit-identical; here: the results of `scan_cubes` do not depend on the order). No Qt, no files.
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
    from lspr_imaging_app.analysis import frame_reduce as fr
    from lspr_imaging_app.analysis import scan
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

from tests.unit import test_lspri_frame_reduce_mean_fast_path as base  # noqa: E402


def _affine(dx: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0]])


class LayoutGroupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rs = fr.build_roi_set(base._roi_grid(14.0), base.BORDER)

    def _job(self, pos: int, dx: float, subset=None) -> scan.CubeJob:
        frames = tuple(scan.FrameJob(f"plane{pos}_{k}", _affine(dx + 0.01 * k)) for k in range(3))
        return scan.CubeJob(pos, self.rs, frames, subset)

    def test_same_layouts_keep_their_order(self) -> None:
        jobs = [self._job(p, 0.0) for p in (3, 1, 2, 0)]
        self.assertEqual([j.cube_pos for j in scan.group_by_layouts(jobs)], [3, 1, 2, 0])
        self.assertEqual(len(scan.layout_groups(jobs)), 1)

    def test_positions_that_flip_back_and_forth_are_grouped_in_order_of_first_appearance(self) -> None:
        shifts = [0.0, 0.05, 0.0, 0.05, 0.10, 0.05, 0.0]
        jobs = [self._job(p, dx) for p, dx in enumerate(shifts)]
        self.assertEqual([j.cube_pos for j in scan.group_by_layouts(jobs)], [0, 2, 6, 1, 3, 5, 4])
        self.assertEqual(len(scan.layout_groups(jobs)), 3)

    def test_a_roi_subset_is_its_own_group(self) -> None:
        jobs = [self._job(0, 0.0), self._job(1, 0.0, (0, 1)), self._job(2, 0.0)]
        self.assertEqual([j.cube_pos for j in scan.group_by_layouts(jobs)], [0, 2, 1])

    def test_other_jobs_keep_their_order(self) -> None:
        jobs = ["b", "a"]
        self.assertEqual(scan.group_by_layouts(jobs), ["b", "a"])


if __name__ == "__main__":
    unittest.main()

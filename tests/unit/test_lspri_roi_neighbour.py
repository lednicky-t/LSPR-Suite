"""Arrow-key ROI selection (2026-12-19): which ROI is "nearest in that direction". Pure; `roi/neighbour.py`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._paths import REPO_ROOT, ensure_repo_paths  # noqa: E402

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from lspr_imaging_app.roi.neighbour import DIRECTIONS, nearest_in_direction  # noqa: E402

# a 3 x 3 array, 10 px apart: ids 1 2 3 / 4 5 6 / 7 8 9, row 0 at the top
GRID = {3 * row + col + 1: (10.0 * col, 10.0 * row) for row in range(3) for col in range(3)}


class NearestInDirectionTests(unittest.TestCase):
    def test_in_an_array_the_arrow_goes_to_the_neighbour_in_that_row_or_column(self) -> None:
        self.assertEqual(nearest_in_direction(GRID, {5}, DIRECTIONS["right"]), 6)
        self.assertEqual(nearest_in_direction(GRID, {5}, DIRECTIONS["left"]), 4)
        self.assertEqual(nearest_in_direction(GRID, {5}, DIRECTIONS["up"]), 2)  # row 0 is the top row: up = smaller y
        self.assertEqual(nearest_in_direction(GRID, {5}, DIRECTIONS["down"]), 8)

    def test_nothing_that_way_gives_none_and_nothing_selected_gives_none(self) -> None:
        self.assertIsNone(nearest_in_direction(GRID, {3}, DIRECTIONS["right"]))
        self.assertIsNone(nearest_in_direction(GRID, {1}, DIRECTIONS["up"]))
        self.assertIsNone(nearest_in_direction(GRID, set(), DIRECTIONS["right"]))
        self.assertIsNone(nearest_in_direction(GRID, {99}, DIRECTIONS["right"]))  # an id with no centre

    def test_a_row_neighbour_wins_over_a_closer_one_in_the_next_row(self) -> None:
        centers = {1: (0.0, 0.0), 2: (30.0, 1.0), 3: (6.0, 8.0)}  # 3 is nearer but lies mostly below, outside the cone
        self.assertEqual(nearest_in_direction(centers, {1}, DIRECTIONS["right"]), 2)

    def test_outside_the_cone_the_nearest_ahead_is_taken(self) -> None:
        centers = {1: (0.0, 0.0), 2: (3.0, 20.0), 3: (4.0, 40.0)}  # both are mostly below; "right" has no ROI in its cone
        self.assertEqual(nearest_in_direction(centers, {1}, DIRECTIONS["right"]), 2)

    def test_several_selected_start_from_their_middle_and_are_never_the_answer(self) -> None:
        self.assertEqual(nearest_in_direction(GRID, {4, 5}, DIRECTIONS["right"]), 6)  # middle (5, 10): 6 is the ROI ahead on that line
        self.assertEqual(nearest_in_direction(GRID, {4, 5, 6}, DIRECTIONS["down"]), 8)

    def test_a_tie_goes_to_the_lower_id(self) -> None:
        centers = {1: (0.0, 0.0), 7: (10.0, 5.0), 3: (10.0, -5.0)}
        self.assertEqual(nearest_in_direction(centers, {1}, DIRECTIONS["right"]), 3)


if __name__ == "__main__":
    unittest.main()

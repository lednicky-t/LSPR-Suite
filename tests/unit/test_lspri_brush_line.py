"""The selection brush's Straight lines: the 15-degree snap (`brush_stroke.snap_to_angle`) and the line being placed (`brush_line.BrushLine`)."""

from __future__ import annotations

import math
import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.image_tools.brush_stroke import snap_to_angle
    from lspr_imaging_app.panels.image.brush_line import BrushLine
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class SnapToAngleTest(unittest.TestCase):
    def test_every_result_lies_on_a_whole_15_degree_direction_from_the_start(self) -> None:
        start = (3.0, -2.0)
        for degrees in range(0, 360, 7):
            angle = math.radians(degrees + 0.3)
            point = (start[0] + 20.0 * math.cos(angle), start[1] + 20.0 * math.sin(angle))
            x, y = snap_to_angle(start, point)
            snapped = math.degrees(math.atan2(y - start[1], x - start[0]))
            self.assertAlmostEqual((snapped / 15.0) - round(snapped / 15.0), 0.0, places=9, msg=degrees)
            self.assertLessEqual(abs(((snapped - (degrees + 0.3)) + 180.0) % 360.0 - 180.0), 7.5 + 1e-9, "the nearest direction")

    def test_the_point_is_projected_onto_the_ray(self) -> None:
        self.assertEqual(snap_to_angle((0.0, 0.0), (10.0, 1.0)), (10.0, 0.0))
        x, y = snap_to_angle((0.0, 0.0), (10.0, 9.0))
        self.assertAlmostEqual(x, 9.5)
        self.assertAlmostEqual(y, 9.5)

    def test_a_point_on_the_start_is_left_alone(self) -> None:
        self.assertEqual(snap_to_angle((4.0, 5.0), (4.0, 5.0)), (4.0, 5.0))


class BrushLineTest(unittest.TestCase):
    def test_corners_preview_and_backspace(self) -> None:
        line = BrushLine((1.0, 1.0), "add")
        self.assertEqual(line.how, "add")
        line.follow(5.0, 1.0)
        self.assertEqual(line.preview_points(), [(1.0, 1.0), (5.0, 1.0)])
        line.add_corner(5.0, 1.0)
        line.add_corner(5.0, 1.0)  # a click on the last corner adds nothing
        line.add_corner(5.0, 8.0)
        self.assertEqual(line.corners(), [(1.0, 1.0), (5.0, 1.0), (5.0, 8.0)])
        self.assertTrue(line.remove_last())
        self.assertTrue(line.remove_last())
        self.assertEqual(line.corners(), [(1.0, 1.0)])
        self.assertFalse(line.remove_last(), "only the start is left")

    def test_snap_is_relative_to_the_last_corner(self) -> None:
        line = BrushLine((0.0, 0.0), "replace")
        line.add_corner(10.0, 0.0)
        line.add_corner(20.0, 1.0, snap=True)
        self.assertEqual(line.corners()[-1], (20.0, 0.0))
        end = line.follow(29.0, 9.5, snap=True)  # about 46.5 degrees from (20, 0): onto 45
        self.assertAlmostEqual(end[0] - 20.0, end[1])
        self.assertGreater(end[1], 0.0)


if __name__ == "__main__":
    unittest.main()

"""`pixel_grid.PixelGrid` and `measured_region`: the window of a dataset's stored planes the app reads
(`apps/LSPRi/eva/docs/measured_area_reader_crop_2026-12-25.md`). Pure, no Qt."""

from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.pixel_grid import PixelGrid, measured_region
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class PixelGridTests(unittest.TestCase):
    def test_whole_is_the_plane_itself(self) -> None:
        grid = PixelGrid.whole((865, 1144))
        self.assertEqual(grid, PixelGrid(0, 0, 1144, 865, 1144, 865))
        self.assertEqual((grid.shape, grid.plane_shape), ((865, 1144), (865, 1144)))

    def test_a_window_must_have_pixels_and_lie_inside_its_plane(self) -> None:
        for args in ((0, 0, 0, 10, 10, 10), (0, 0, 10, -1, 10, 10), (-1, 0, 5, 5, 10, 10), (6, 0, 5, 5, 10, 10), (0, 6, 5, 5, 10, 10)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                PixelGrid(*args)

    def test_the_session_payload_round_trips_and_is_strict(self) -> None:
        grid = PixelGrid(53, 58, 1091, 807, 1144, 865)
        self.assertEqual(grid.to_payload(), {"x": 53, "y": 58, "width": 1091, "height": 807, "plane_width": 1144, "plane_height": 865})
        self.assertEqual(PixelGrid.from_payload(grid.to_payload()), grid)
        bad = (None, [], {**grid.to_payload(), "x": 53.0}, {**grid.to_payload(), "y": True}, {"x": 0, "y": 0, "width": 1, "height": 1})
        for payload in bad:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                PixelGrid.from_payload(payload)

    def test_the_exports_window_record_needs_the_plane_size(self) -> None:
        grid = PixelGrid.from_window_payload({"x": 53, "y": 58, "width": 1091, "height": 807}, (865, 1144))
        self.assertEqual(grid, PixelGrid(53, 58, 1091, 807, 1144, 865))
        self.assertEqual(grid.window_payload(), {"x": 53, "y": 58, "width": 1091, "height": 807})


class MeasuredRegionTests(unittest.TestCase):
    def test_padding_before_the_image_is_left_out(self) -> None:
        # the real LbL export: 53 / 58 px of padding before a 1091 x 807 image, stored 1144 x 865
        self.assertEqual(measured_region((-53, -58, 1144, 865), (807, 1091)), PixelGrid(53, 58, 1091, 807, 1144, 865))

    def test_a_trimming_frame_starts_at_stored_zero(self) -> None:
        self.assertEqual(measured_region((8, 4, 24, 32), (40, 40)), PixelGrid(0, 0, 24, 32, 24, 32))

    def test_padding_on_one_side_and_trimming_on_the_other(self) -> None:
        # pads 5 px on the left and 20 px on the right of a 400 px wide image; trims 3 px at the top of a 300 px tall one
        self.assertEqual(measured_region((-5, 3, 425, 290), (300, 400)), PixelGrid(5, 0, 400, 290, 425, 290))


if __name__ == "__main__":
    unittest.main()

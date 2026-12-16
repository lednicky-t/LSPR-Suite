"""`roi/shape_guess.guess_shape`: circle, rectangle or pixel map for a blob."""

from __future__ import annotations

import dataclasses
import unittest

import numpy as np

from lspr_imaging_app.domain.roi_shapes import MaskShape
from lspr_imaging_app.roi.mask_regions import mask_regions
from lspr_imaging_app.roi.shape_guess import guess_region_shape, guess_shape


def _blob(kind: str) -> np.ndarray:
    yy, xx = np.mgrid[0:80, 0:80]
    if kind == "disk":
        return (xx - 40) ** 2 + (yy - 38) ** 2 <= 14**2
    if kind == "rectangle":
        return (abs(xx - 40) <= 18) & (abs(yy - 38) <= 9)
    if kind == "turned":
        u = (xx - 40) * np.cos(0.4) + (yy - 38) * np.sin(0.4)
        v = -(xx - 40) * np.sin(0.4) + (yy - 38) * np.cos(0.4)
        return (abs(u) <= 20) & (abs(v) <= 8)
    star = ((xx - 40) ** 2 + (yy - 40) ** 2 <= 16**2) & ~((xx > 40) & (yy > 40))  # a disk with a quarter missing
    return star


class GuessShapeTest(unittest.TestCase):
    def test_a_disk_is_a_circle(self) -> None:
        guess = guess_shape(_blob("disk"))
        self.assertEqual(guess.kind, "circle")
        self.assertAlmostEqual(guess.shape.diameter_px, 28.0, delta=0.5)
        self.assertGreater(guess.overlap, 0.95)

    def test_a_box_is_a_rectangle_and_a_turned_one_keeps_its_angle(self) -> None:
        self.assertEqual(guess_shape(_blob("rectangle")).kind, "rectangle")
        turned = guess_shape(_blob("turned"))
        self.assertEqual(turned.kind, "rectangle")
        self.assertAlmostEqual(abs(turned.shape.angle_deg), np.degrees(0.4), delta=2.0)

    def test_a_shape_that_is_neither_stays_a_pixel_map(self) -> None:
        guess = guess_shape(_blob("pacman"))
        self.assertEqual(guess.kind, "mask")

    def test_the_threshold_decides(self) -> None:
        self.assertEqual(guess_shape(_blob("pacman"), min_overlap=0.5).kind, "circle")


class GuessRegionShapeTest(unittest.TestCase):
    """`guess_region_shape` fits a blob in its own box (ROIs tab audit P1, 2026-12-16) and gives the full-plane answer, in plane coordinates."""

    def test_same_answer_as_on_the_whole_plane_for_every_kind(self) -> None:
        for kind in ("disk", "rectangle", "turned", "pacman"):
            with self.subTest(kind=kind):
                plane = np.zeros((300, 400), dtype=bool)
                plane[150:230, 210:290] = _blob(kind)  # far from the corner, so the box offset matters
                ((region, _cx, _cy),) = mask_regions(plane, together=False)
                whole, boxed = guess_shape(plane), guess_region_shape(region)
                self.assertEqual(boxed.kind, whole.kind)
                self.assertAlmostEqual(boxed.center_x, whole.center_x, places=9)
                self.assertAlmostEqual(boxed.center_y, whole.center_y, places=9)
                self.assertAlmostEqual(boxed.overlap, whole.overlap, places=12)
                if isinstance(whole.shape, MaskShape):
                    self.assertEqual(boxed.shape, whole.shape)  # same corner, same pixels
                else:
                    self.assertIs(type(boxed.shape), type(whole.shape))
                    for a, b in zip(dataclasses.astuple(boxed.shape), dataclasses.astuple(whole.shape)):
                        self.assertAlmostEqual(a, b, places=9)


if __name__ == "__main__":
    unittest.main()

"""The Image canvas's hit tests ask the exact region test only of the ROIs whose reach can hold the pointer (`RoiQueries.roi_at`, `region_at`,
`roi_gestures.hit_test` with `SelectedApertures.reach`). These tests pin that skipping the others never changes an answer: rectangles (turned, with
rims), pixel maps (with and without a rim) and circles, under the identity, a small chromatic-like affine and a strongly stretched, sheared one.
Measured on 3,754 ROIs (2026-12-27): `roi_at` 519 -> 8 ms per click, `hit_test` with all selected 209 -> 1.8 ms per pointer move."""

from __future__ import annotations

import dataclasses
import math
import unittest

import numpy as np

from lspr_imaging_app.domain.roi_model import AreaRoi
from lspr_imaging_app.domain.roi_shapes import NO_BORDER, Border, Circle, MaskShape, Rectangle, RoiMask, border_reach_radius, effective_border, reach_radius
from lspr_imaging_app.panels.image.roi_gestures import hit_test
from lspr_imaging_app.panels.image.roi_queries import RoiQueries
from lspr_imaging_app.roi.shape_hits import FrameMap, display_point_in_region

DEFAULT_BORDER = Border(1.0, 3.0)

AFFINES = {
    "identity": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    "chromatic": np.array([[1.003 * math.cos(0.007), -1.003 * math.sin(0.007), 0.7], [1.003 * math.sin(0.007), 1.003 * math.cos(0.007), -0.4]]),
    "stretched": np.array([[1.25, 0.18, 3.2], [-0.12, 0.8, -2.1]]),
}


def _rois(rng: np.random.Generator) -> list[AreaRoi]:
    rois: list[AreaRoi] = []
    for index in range(36):
        cx, cy = 40.0 + (index % 6) * 45.0 + rng.uniform(-2, 2), 40.0 + (index // 6) * 45.0 + rng.uniform(-2, 2)
        kind = index % 4
        if kind == 0:
            shape, border = Rectangle(float(rng.uniform(4, 20)), float(rng.uniform(4, 30)), float(rng.uniform(0, 90))), Border(float(rng.uniform(0, 3)), float(rng.uniform(1, 5)))
        elif kind == 1:
            x0, y0 = int(cx) - 5, int(cy) - 4
            blob = rng.random((9, 11)) > 0.35
            blob[4, 5] = True
            shape, border = MaskShape(RoiMask(x0, y0, blob)), Border(1.0, 2.0)
        elif kind == 2:
            x0, y0 = int(cx) - 3, int(cy) - 3
            blob = rng.random((7, 6)) > 0.3
            blob[3, 3] = True
            rois.append(AreaRoi(index + 1, cx, cy, shape=MaskShape(RoiMask(x0, y0, blob)), border=NO_BORDER, role="reference"))
            continue
        else:
            shape, border = Circle(float(rng.uniform(6, 16))), None
        rois.append(AreaRoi(index + 1, cx, cy, shape=shape, border=border))
    return rois


class _Toolbox:
    def __init__(self, rois):
        self._rois = tuple(rois)
        self._xy = np.array([[r.center_x, r.center_y] for r in rois], dtype=np.float64)

    def rois_at(self, cube):
        return self._rois

    def rois(self):
        return self._rois

    def display_positions(self, frame, affine):
        matrix = np.asarray(affine, dtype=np.float64)
        return self._xy @ matrix[:2, :2].T + matrix[:2, 2]

    def detection_settings(self):
        return type("Settings", (), {"default_border": staticmethod(lambda: DEFAULT_BORDER)})()


class _Corrections:
    def __init__(self, affine):
        self._affine = affine

    def affine_for(self, frame):
        return self._affine


class _Selection:
    def __init__(self, ids):
        self._ids = set(ids)

    def selected_roi_ids(self):
        return self._ids

    def roi_selection_locked(self):
        return False


def _queries(rois, affine) -> RoiQueries:
    return RoiQueries(
        _Selection([r.area_roi_id for r in rois]), _Toolbox(rois), _Corrections(affine),
        current_cube=lambda: 0, current_wavelength=lambda: 540.0, reference_visible=lambda: True,
    )


def _points_around(centers: np.ndarray, rng: np.random.Generator, radius: float, per_roi: int) -> np.ndarray:
    """Points spread over a disk of ``radius`` around every ROI's display centre (hits, edges and misses)."""
    angles = rng.uniform(0, 2 * math.pi, (len(centers), per_roi))
    radii = radius * np.sqrt(rng.uniform(0, 1, (len(centers), per_roi)))
    return (centers[:, None, :] + np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=-1)).reshape(-1, 2)


class ReachPrefilterTest(unittest.TestCase):
    def test_every_region_hit_lies_inside_the_reach_the_prefilter_uses(self) -> None:
        for name in sorted(AFFINES):
            with self.subTest(affine=name):
                self._region_hits_inside_reach(name)

    def test_hit_test_answers_as_if_every_selected_roi_were_asked(self) -> None:
        for name in sorted(AFFINES):
            for pixel in (1.0, 3.0):
                with self.subTest(affine=name, pixel=pixel):
                    self._hit_test_same(name, pixel)

    def test_roi_at_answers_as_if_every_roi_were_tested(self) -> None:
        for name in sorted(AFFINES):
            with self.subTest(affine=name):
                self._roi_at_same(name)

    def test_the_selected_apertures_are_kept_until_what_they_are_made_from_changes(self) -> None:
        rng = np.random.default_rng(2)
        rois = _rois(rng)
        queries = _queries(rois, AFFINES["chromatic"])
        first = queries.selected_apertures()
        self.assertIs(queries.selected_apertures(), first)  # nothing changed: the same object (hovering asks on every pointer move)
        moved = list(rois)
        moved[0] = dataclasses.replace(rois[0], center_x=rois[0].center_x + 3.0)
        queries._roi_toolbox = _Toolbox(moved)
        after_move = queries.selected_apertures()
        self.assertIsNot(after_move, first)
        self.assertAlmostEqual(float(after_move.centers[0, 0] - first.centers[0, 0]), 3.0 * AFFINES["chromatic"][0, 0], places=9)
        queries._chromatic = _Corrections(AFFINES["stretched"])
        after_affine = queries.selected_apertures()
        self.assertIsNot(after_affine, after_move)
        queries._selection = _Selection([r.area_roi_id for r in moved[:5]])
        self.assertEqual(len(queries.selected_apertures().ids), 5)
        queries._reference_visible = lambda: False
        self.assertIsNone(queries.selected_apertures().borders)  # the rim bands cannot be grabbed while hidden

    def _region_hits_inside_reach(self, name: str) -> None:
        """The bound `roi_at` (sample region) and `region_at` (rim band) skip by: an exact hit is never farther than reach x stretch + 2 from the display centre."""
        rng = np.random.default_rng(11)
        affine = AFFINES[name]
        rois = _rois(rng)
        queries = _queries(rois, affine)
        centers = queries.view_centers((0, 540.0), affine)
        frame = FrameMap.of(affine)
        stretch = max(float(np.max(np.linalg.svd(frame.linear, compute_uv=False))), 1.0)
        for roi, centre in zip(rois, centers, strict=True):
            if isinstance(roi.shape, Circle):
                continue
            border = effective_border(roi.border, DEFAULT_BORDER)
            sample_bound = reach_radius(roi.shape, roi.center_x, roi.center_y) * stretch + 2.0
            border_bound = border_reach_radius(roi.shape, roi.center_x, roi.center_y, border) * stretch + 2.0 if border.enabled else 0.0
            for x, y in _points_around(centre[None, :], rng, max(sample_bound, border_bound) + 6.0, 300):
                distance = math.hypot(x - centre[0], y - centre[1])
                if display_point_in_region(roi, "sample", NO_BORDER, centre, frame, float(x), float(y)):
                    assert distance <= sample_bound, (roi.area_roi_id, distance, sample_bound)
                if border.enabled and display_point_in_region(roi, "border", border, centre, frame, float(x), float(y)):
                    assert distance <= border_bound, (roi.area_roi_id, distance, border_bound)

    def _hit_test_same(self, name: str, pixel: float) -> None:
        """With every ROI selected, `hit_test` with the reach gives the same ROI and zone as with no reach (every ROI asked), for points over the
        ROIs, their edges, rim bands and rotation knobs; ``pixel`` is the view's zoom (the grab tolerance and the knob grow with it)."""
        rng = np.random.default_rng(5)
        affine = AFFINES[name]
        rois = _rois(rng)
        queries = _queries(rois, affine)
        selected = queries.selected_apertures()
        assert selected is not None and selected.reach is not None
        every = dataclasses.replace(selected, reach=None)
        linear = affine[:2, :2]
        tolerance, knob = 6.0 * pixel, 22.0 * pixel
        found = 0
        for x, y in _points_around(selected.centers, rng, 30.0 + knob, 25):
            fast = hit_test(float(x), float(y), selected, linear, tolerance, knob)
            slow = hit_test(float(x), float(y), every, linear, tolerance, knob)
            assert fast == slow, (x, y)
            found += slow is not None
        assert found > 100  # the points do land on ROIs, edges and knobs

    def _roi_at_same(self, name: str) -> None:
        """`roi_at` (nearest centre among the ROIs whose region holds the point) gives the answer of the exact test run on every ROI."""
        rng = np.random.default_rng(3)
        affine = AFFINES[name]
        rois = _rois(rng)
        queries = _queries(rois, affine)
        centers = queries.view_centers((0, 540.0), affine)
        frame = FrameMap.of(affine)
        hits = 0
        for x, y in _points_around(centers, rng, 12.0, 16):
            distances = np.hypot(x - centers[:, 0], y - centers[:, 1])
            within = np.array([
                distances[i] <= roi.shape.diameter_px / 2.0 if isinstance(roi.shape, Circle)
                else display_point_in_region(roi, "sample", NO_BORDER, centers[i], frame, float(x), float(y))
                for i, roi in enumerate(rois)
            ])
            expected = None
            if within.any():
                nearest = int(np.argmin(np.where(within, distances, np.inf)))
                expected = rois[nearest].area_roi_id
            assert queries.roi_at(float(x), float(y)) == expected, (x, y)
            hits += expected is not None
        assert hits > 100  # the points do land on ROIs


if __name__ == "__main__":
    unittest.main()

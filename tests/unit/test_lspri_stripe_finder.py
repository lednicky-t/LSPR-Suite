"""Stripes (`roi/stripe_finder.py`, `roi/stripe_plan.py`, `RoiToolbox.place_stripe_array`) on synthetic striped images: bands, odd bands, columns, edges that
follow a tilt, whole-pixel rectangles, shared reference ROIs and links, numbering, vertical stripes, one stripe."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))
from tests._paths import ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

try:
    import numpy as np

    from lspr_imaging_app.domain.roi_links import ROLE_REFERENCE, ROLE_SAMPLE
    from lspr_imaging_app.domain.roi_shapes import NO_BORDER, Rectangle
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.roi.array_layout import ArraySpec
    from lspr_imaging_app.roi.stripe_finder import CUT, EDGE, ODD, REFERENCE, StripeError, StripeSettings, find_stripes
    from lspr_imaging_app.roi.stripe_plan import plan_stripes
    from lspr_imaging_app.undo import undo_manager
    from _stripe_synth import striped
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


def gaps_of(result, stripe: int, column: int = 0) -> tuple[int, ...]:
    """The reference gaps a sample stripe is linked to in ``column`` (neighbour modes: always its own column)."""
    cells = result.links[stripe][column]
    assert all(c == column for _g, c in cells)
    return tuple(g for g, _c in cells)


class BandsTest(unittest.TestCase):
    def test_bands_columns_and_whole_pixel_rectangles(self) -> None:
        result = find_stripes(striped(), StripeSettings(column_width_px=50, column_gap_px=10, edge_margin_px=3.0, skip_edge_stripes=False))
        self.assertEqual(result.orientation, "horizontal")
        self.assertEqual(result.stripe_count, 9)
        self.assertAlmostEqual(result.period_px, 40.0, delta=0.2)
        self.assertEqual(result.column_count, 5)  # (300 + 10) // 60
        self.assertEqual(result.columns[0], (5, 54))  # 5 x 50 + 4 x 10 = 290 px, centred in 300: (300 - 290) // 2 = 5
        box = result.sample_boxes[0, 0]
        self.assertEqual(box[2], 50.0)
        # stripe 0 has its edges at 19.5 and 40.5 (half-level crossings of the soft edges); a 3 px margin leaves rows 23 .. 37
        self.assertEqual((box[1], box[3]), (30.0, 15.0))
        for value in (box[1], box[3]):
            self.assertEqual(value * 2, round(value * 2))  # whole or half pixels: a rectangle never ends on a pixel centre
        self.assertEqual(result.reference_boxes.shape[:2], (8, 5))  # the 8 gaps between 9 stripes; the outer ones are cut by the image
        self.assertEqual(gaps_of(result, 0), (0,))
        self.assertEqual(gaps_of(result, 4), (3, 4))
        self.assertEqual(result.counts()[CUT], 2)

    def test_skip_edge_stripes_leaves_out_the_first_and_last(self) -> None:
        result = find_stripes(striped(), StripeSettings())
        self.assertEqual(result.stripe_count, 7)
        self.assertEqual(result.counts()[EDGE], 2)
        self.assertEqual(gaps_of(result, 0), (0, 1))  # the gap above the first used stripe (beside the skipped one) is still its reference

    def test_a_stripe_touching_the_image_border_is_left_out_unless_cut_bands_are_used(self) -> None:
        image = striped(first=-6.0, count=10)  # the first stripe shows rows 0 .. 14 only; the last one ends 26 px above the bottom
        off = find_stripes(image, StripeSettings(skip_edge_stripes=False))
        self.assertEqual(off.stripe_count, 9)
        self.assertEqual(off.counts()[CUT], 2)
        self.assertEqual(off.cut_stripe_count, 0)
        on = find_stripes(image, StripeSettings(skip_edge_stripes=False, use_cut_bands=True))
        self.assertEqual(on.stripe_count, 10)
        self.assertEqual(on.cut_stripe_count, 1)
        self.assertTrue(on.bands[on.sample_bands[0]].is_cut)
        self.assertTrue(any("cut by the region's edge" in text for text in on.warnings))
        # rows 0 .. 10: from the image border (no margin there) to the 4 px margin inside the stripe's real edge (14.5)
        top = on.sample_boxes[0, 2]
        self.assertEqual((top[1], top[3]), (5.0, 11.0))
        self.assertTrue(np.all(on.sample_boxes[1:, :, 3] == 13.0))  # the complete stripes are unchanged
        self.assertAlmostEqual(on.period_px, 40.0, delta=0.2)  # a cut stripe has no centre: the period comes from the complete ones

    def test_skip_edge_stripes_takes_a_cut_stripe_as_the_outermost_one(self) -> None:
        image = striped(first=-6.0, count=10)
        result = find_stripes(image, StripeSettings(use_cut_bands=True))
        self.assertEqual(result.counts()[EDGE], 2)  # the cut stripe at the top and the last stripe, not the complete stripe beside the cut one
        self.assertEqual(result.stripe_count, 8)
        self.assertEqual(find_stripes(image, StripeSettings()).stripe_count, 7)  # without cut bands the stripe beside the cut one is the first usable: skipped too

    def test_a_cut_band_must_be_a_fair_share_and_not_a_wide_band(self) -> None:
        image = striped(first=-6.0, count=10)
        small = find_stripes(image, StripeSettings(skip_edge_stripes=False, use_cut_bands=True, cut_min_share=0.9))
        self.assertEqual(small.stripe_count, 9)  # 15 of 20 px visible is under 90 %
        self.assertIn("visible", small.bands[0].reason)
        seal = striped(first=60.0, count=8, height=400)
        seal[:50] = 300.0  # a dark band 50 px high touching the border (a seal): longer than any stripe
        result = find_stripes(seal, StripeSettings(skip_edge_stripes=False, use_cut_bands=True))
        self.assertEqual(result.bands[0].status, CUT)
        self.assertIn("wide band", result.bands[0].reason)
        with self.assertRaisesRegex(StripeError, "share"):
            find_stripes(image, StripeSettings(use_cut_bands=True, cut_min_share=0.0))

    def test_a_cut_gap_is_a_reference_from_its_visible_part(self) -> None:
        image = striped(first=20.0, count=9, height=400)  # the gap above the first stripe is rows 0 .. 19: as high as the others
        result = find_stripes(image, StripeSettings(skip_edge_stripes=False, use_cut_bands=True))
        self.assertEqual(result.reference_boxes.shape[0], 9)
        self.assertEqual(gaps_of(result, 0), (0, 1))
        top = result.reference_boxes[0, 0]
        self.assertEqual((top[1], top[3]), (7.5, 16.0))  # rows 0 .. 15: from the image border (no margin) to 4 px inside the real edge at 19.5

    def test_a_darker_gap_is_odd_and_its_neighbours_keep_one_reference(self) -> None:
        result = find_stripes(striped(ruler_gap=4), StripeSettings(skip_edge_stripes=False))
        odd = [b for b in result.bands if b.status == ODD]
        self.assertEqual(len(odd), 1)
        self.assertIn("contrast", odd[0].reason)
        self.assertEqual([len(gaps_of(result, s)) for s in range(result.stripe_count)], [1, 2, 2, 2, 1, 1, 2, 2, 1])

    def test_each_column_follows_a_tilt(self) -> None:
        result = find_stripes(striped(tilt_px=6.0), StripeSettings(column_width_px=20, skip_edge_stripes=False))
        first, last = result.sample_boxes[3, 0], result.sample_boxes[3, -1]
        self.assertAlmostEqual(last[1] - first[1], 6.0 * (result.columns[-1][0] - result.columns[0][0]) / 299.0, delta=1.0)
        self.assertEqual(result.unrefined_edges, 0)

    def test_fixed_height_is_centred_on_the_band(self) -> None:
        result = find_stripes(striped(), StripeSettings(height_mode="fixed", sample_height_px=10, reference_height_px=7, skip_edge_stripes=False))
        self.assertTrue(np.all(result.sample_boxes[:, :, 3] == 10.0))
        self.assertTrue(np.all(result.reference_boxes[:, :, 3] == 7.0))
        self.assertAlmostEqual(result.sample_boxes[0, 0, 1], 30.0, delta=0.5)  # stripe 0 runs 19.5 .. 40.5; 10 whole rows sit half a pixel off its centre

    def test_vertical_stripes_and_auto_orientation(self) -> None:
        image = striped().T.copy()
        result = find_stripes(image, StripeSettings(skip_edge_stripes=False, column_width_px=50))
        self.assertEqual(result.orientation, "vertical")
        self.assertEqual(result.stripe_count, 9)
        box = result.sample_boxes[0, 0]
        self.assertEqual(box[3], 50.0)  # the column runs along y now
        self.assertEqual((box[0], box[2]), (30.0, 13.0))  # default 4 px margin: columns 24 .. 36 of the image

    def test_bright_samples(self) -> None:
        result = find_stripes(-striped(), StripeSettings(sample_dark=False, skip_edge_stripes=False))
        self.assertEqual(result.stripe_count, 9)

    def test_a_region_limits_the_search(self) -> None:
        result = find_stripes(striped(), StripeSettings(skip_edge_stripes=False, column_width_px=20), region=(100, 50, 199, 250))
        self.assertEqual(result.region, (100, 50, 199, 250))
        self.assertTrue(np.all(result.sample_boxes[:, :, 0] >= 100) and np.all(result.sample_boxes[:, :, 0] <= 199))
        self.assertEqual(result.column_count, 5)

    def test_one_stripe_is_enough(self) -> None:
        result = find_stripes(striped(count=1, first=100.0, height=240), StripeSettings(skip_edge_stripes=False))
        self.assertEqual(result.stripe_count, 1)
        self.assertTrue(math.isnan(result.period_px))
        with self.assertRaisesRegex(StripeError, "Skip edge stripes leaves no stripe"):
            find_stripes(striped(count=1, first=100.0, height=240), StripeSettings())

    def test_no_pattern_and_a_too_large_margin_are_refused_with_a_reason(self) -> None:
        with self.assertRaisesRegex(StripeError, "No"):
            find_stripes(np.random.default_rng(3).normal(500.0, 5.0, (200, 200)), StripeSettings())
        with self.assertRaisesRegex(StripeError, "edge margin"):
            find_stripes(striped(), StripeSettings(edge_margin_px=10.0))
        with self.assertRaisesRegex(StripeError, "does not fit"):
            find_stripes(striped(), StripeSettings(column_width_px=400))

    def test_nan_pixels_are_ignored(self) -> None:
        image = striped()
        image[:, 150:160] = np.nan
        image[200:203, :] = np.nan
        result = find_stripes(image, StripeSettings(skip_edge_stripes=False))
        self.assertEqual(result.stripe_count, 9)


class AlignColumnsTest(unittest.TestCase):
    def test_aligned_rois_share_rows_inside_every_columns_band(self) -> None:
        settings = StripeSettings(column_width_px=20, skip_edge_stripes=False)
        own = find_stripes(striped(tilt_px=6.0), settings)
        aligned = find_stripes(striped(tilt_px=6.0), StripeSettings(column_width_px=20, skip_edge_stripes=False, align_columns=True))
        for boxes, own_boxes in ((aligned.sample_boxes, own.sample_boxes), (aligned.reference_boxes, own.reference_boxes)):
            self.assertTrue(np.all(boxes[:, :, 1] == boxes[:, :1, 1]))  # one centre and one height per band, in every column
            self.assertTrue(np.all(boxes[:, :, 3] == boxes[:, :1, 3]))
            top, bottom = boxes[:, :, 1] - boxes[:, :, 3] / 2, boxes[:, :, 1] + boxes[:, :, 3] / 2
            own_top, own_bottom = own_boxes[:, :, 1] - own_boxes[:, :, 3] / 2, own_boxes[:, :, 1] + own_boxes[:, :, 3] / 2
            self.assertTrue(np.all(top >= own_top) and np.all(bottom <= own_bottom))  # never past the rows a column finds inside its band
        self.assertTrue(np.all(aligned.sample_boxes[:, :, 3] <= own.sample_boxes[:, :, 3].min() - 4))  # the tilt (~5.6 px over the columns) is lost
        self.assertTrue(any("Align columns" in text for text in aligned.warnings))

    def test_aligned_fixed_height_keeps_the_height(self) -> None:
        result = find_stripes(striped(tilt_px=6.0), StripeSettings(column_width_px=20, skip_edge_stripes=False, align_columns=True, height_mode="fixed",
                                                                   sample_height_px=10))
        self.assertTrue(np.all(result.sample_boxes[:, :, 3] == 10.0))
        self.assertTrue(np.all(result.sample_boxes[:, :, 1] == result.sample_boxes[:, :1, 1]))

    def test_a_tilt_larger_than_the_band_is_refused(self) -> None:
        with self.assertRaisesRegex(StripeError, "Align columns: no row"):
            find_stripes(striped(tilt_px=20.0), StripeSettings(column_width_px=20, skip_edge_stripes=False, align_columns=True))


class RadiusLinksTest(unittest.TestCase):
    # 9 stripes 20 px high every 40 px, 3 columns 100 px wide (centres 100 px apart along x): a gap's centre is 20 px from each neighbouring stripe's
    def find(self, **kwargs):
        return find_stripes(striped(), StripeSettings(column_width_px=100, skip_edge_stripes=False, references="radius", **kwargs))

    def test_a_small_radius_links_the_neighbouring_gaps_like_both(self) -> None:
        both = find_stripes(striped(), StripeSettings(column_width_px=100, skip_edge_stripes=False))
        radius = self.find(link_radius_px=25.0)
        self.assertEqual(radius.links, both.links)
        self.assertEqual(radius.reference_bands, both.reference_bands)

    def test_a_larger_radius_reaches_other_gaps_and_columns(self) -> None:
        result = self.find(link_radius_px=105.0)
        # stripe 4, middle column: gaps 1 .. 6 of its own column (20, 60, 100 px) and gaps 3, 4 of both other columns (~102 px)
        expected = {(g, 1) for g in range(1, 7)} | {(g, c) for g in (3, 4) for c in (0, 2)}
        self.assertEqual(set(result.links[4][1]), expected)
        self.assertEqual(list(result.links[4][1]), sorted(expected))

    def test_max_keeps_the_nearest(self) -> None:
        result = self.find(link_radius_px=105.0, link_max=2)
        self.assertEqual(result.links[4][1], ((3, 1), (4, 1)))

    def test_gaps_no_sample_reaches_are_not_made(self) -> None:
        result = self.find(link_radius_px=5.0)
        self.assertEqual(result.reference_boxes.shape[0], 0)
        self.assertTrue(all(not cell for row in result.links for cell in row))
        self.assertNotIn(REFERENCE, result.counts())

    def test_the_toolbox_links_what_the_result_says(self) -> None:
        undo_manager.clear()
        toolbox = RoiToolbox()
        result = self.find(link_radius_px=105.0)
        toolbox.place_stripe_array(result, ArraySpec())
        samples = sorted(r.area_roi_id for r in toolbox.rois() if r.role == ROLE_SAMPLE)
        self.assertEqual(sorted(len(toolbox.references_of(i)) for i in samples), sorted(len(cell) for row in result.links for cell in row))
        undo_manager.clear()

    def test_a_radius_of_zero_is_refused(self) -> None:
        with self.assertRaisesRegex(StripeError, "radius"):
            self.find(link_radius_px=0.0)


class PlanTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()

    def tearDown(self) -> None:
        undo_manager.clear()

    def test_rois_links_numbering_and_recipe(self) -> None:
        result = find_stripes(striped(), StripeSettings(column_width_px=100))  # 7 stripes x 3 columns, 8 gaps x 3
        plan = plan_stripes(result, ArraySpec(number_by="rows"), first_id=10, array_id="array_1", label="Stripes")
        self.assertEqual(len(plan.new_rois), 7 * 3 + 8 * 3)
        rois = {roi.area_roi_id: roi for roi in plan.new_rois}
        self.assertEqual(plan.sample_ids, tuple(range(10, 31)))
        first = rois[10]
        self.assertEqual(first.role, ROLE_SAMPLE)
        self.assertIsInstance(first.shape, Rectangle)
        self.assertEqual(first.border, NO_BORDER)
        self.assertEqual(rois[11].center_y, first.center_y)  # by rows: the next id is the next column
        self.assertEqual(first.reference_roi_ids, (31, 34))  # gap 0 and gap 1 of column 0 (references numbered by rows too)
        self.assertEqual(rois[13].reference_roi_ids, (34, 37))  # stripe 1 shares gap 1 with stripe 0
        self.assertTrue(all(rois[i].role == ROLE_REFERENCE and not rois[i].reference_roi_ids for i in plan.reference_ids))
        self.assertEqual((plan.recipe.rows, plan.recipe.cols), (7, 3))
        self.assertEqual(len(plan.recipe.member_area_roi_ids), 45)
        self.assertEqual(plan.recipe.spec, {})

    def test_numbering_by_columns_and_vertical_stripes(self) -> None:
        result = find_stripes(striped().T.copy(), StripeSettings(column_width_px=100))  # stripes are the image's columns now
        plan = plan_stripes(result, ArraySpec(number_by="rows"), first_id=1, array_id="array_1", label="Stripes")
        rois = {roi.area_roi_id: roi for roi in plan.new_rois}
        self.assertEqual((plan.recipe.rows, plan.recipe.cols), (3, 7))
        self.assertEqual(rois[2].center_y, rois[1].center_y)
        self.assertGreater(rois[2].center_x, rois[1].center_x)  # by rows on the image: left to right across the stripes

    def test_toolbox_makes_it_in_one_undo_step(self) -> None:
        toolbox = RoiToolbox()
        result = find_stripes(striped(), StripeSettings(column_width_px=100))
        new = toolbox.place_stripe_array(result, ArraySpec())
        self.assertEqual(len(new), 45)
        self.assertEqual(len(toolbox.rois()), 45)
        self.assertEqual(len(toolbox.array_groups()), 1)
        sample = min(new)
        self.assertEqual(len(toolbox.references_of(sample)), 2)
        shared = toolbox.references_of(sample)[1]
        self.assertEqual(len(toolbox.samples_of(shared)), 2)  # one reference ROI, two samples
        undo_manager.undo()
        self.assertEqual(len(toolbox.rois()), 0)
        self.assertEqual(len(toolbox.array_groups()), 0)


if __name__ == "__main__":
    unittest.main()

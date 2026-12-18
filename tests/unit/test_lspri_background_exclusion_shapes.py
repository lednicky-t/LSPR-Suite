"""The background estimate's exclusion around rectangle and mask sample ROIs (2026-12-18): each ROI's own shape grown by a margin, not
the circle of 1.35 x its reach. Circles must be excluded exactly as before (pinned against the old formula)."""

from __future__ import annotations

import sys
import unittest

import numpy as np

from tests._paths import REPO_ROOT, ensure_repo_paths

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from lspr_imaging_app.analysis.provenance import background_exclusion_digest  # noqa: E402
from lspr_imaging_app.domain.roi_model import AreaRoi  # noqa: E402
from lspr_imaging_app.domain.roi_shapes import Circle, MaskShape, Rectangle, RoiMask, reach_radius  # noqa: E402
from lspr_imaging_app.image_tools.background.estimate import exclusion_margin_px, roi_exclusion_mask  # noqa: E402
from lspr_imaging_app.image_tools.background.model import BackgroundSettings  # noqa: E402

SHAPE = (200, 300)


def _old_circle_rule(shape, rois):
    """The exclusion as it was until 2026-12-18 (circle of max(1.35 r, r + 2) around every sample ROI, r = its reach)."""
    out = np.zeros(shape, dtype=bool)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    for roi in rois:
        r = reach_radius(roi.shape, roi.center_x, roi.center_y)
        er = max(r * 1.35, r + 2.0)
        out |= (xx - roi.center_x) ** 2 + (yy - roi.center_y) ** 2 <= er**2
    return out


class ExclusionShapeTests(unittest.TestCase):
    def test_circles_are_excluded_exactly_as_before(self) -> None:
        rois = [AreaRoi(1, 50.3, 60.7, Circle(16.0)), AreaRoi(2, 140.0, 100.5, Circle(5.0)), AreaRoi(3, 2.0, 3.0, Circle(30.0))]
        np.testing.assert_array_equal(roi_exclusion_mask(SHAPE, rois), _old_circle_rule(SHAPE, rois))

    def test_a_tall_narrow_rectangle_leaves_the_substrate_beside_it(self) -> None:
        sample = AreaRoi(1, 100.0, 100.0, Rectangle(16.0, 120.0))
        mask = roi_exclusion_mask(SHAPE, [sample])
        margin = exclusion_margin_px(8.0)  # 35 % of half the shorter side, at least 2 px: 2.8 px
        self.assertAlmostEqual(margin, 2.8)
        self.assertTrue(mask[100, 100 - 8 - 2], "within the margin beside the long side")
        self.assertFalse(mask[100, 100 - 8 - 4], "beyond it: readable (the old circle reached ~82 px out)")
        self.assertTrue(mask[100 - 60 - 2, 100] and not mask[100 - 60 - 4, 100], "the same margin beyond the short side")
        self.assertTrue(_old_circle_rule(SHAPE, [sample])[100, 100 - 40], "(what the old rule took away)")

    def test_a_turned_rectangle_is_excluded_along_its_own_axes(self) -> None:
        upright = roi_exclusion_mask(SHAPE, [AreaRoi(1, 150.0, 100.0, Rectangle(10.0, 100.0, 0.0))])
        turned = roi_exclusion_mask(SHAPE, [AreaRoi(1, 150.0, 100.0, Rectangle(10.0, 100.0, 90.0))])
        self.assertTrue(turned[100, 150 + 45] and not turned[100 + 45, 150])
        self.assertTrue(upright[100 + 45, 150] and not upright[100, 150 + 45])

    def test_a_mask_is_its_pixels_grown_by_its_margin(self) -> None:
        pixels = np.zeros((10, 40), dtype=bool)
        pixels[3:7, :] = True  # a 4 px thick bar: half-thickness 2 px -> margin 2 px (the floor)
        roi = AreaRoi(1, 120.0, 50.0, MaskShape(RoiMask(100, 45, pixels)))
        mask = roi_exclusion_mask(SHAPE, [roi])
        self.assertTrue(mask[45 + 3, 120])
        self.assertTrue(mask[45 + 3 - 2, 120] and not mask[45 + 3 - 3, 120], "2 px above the bar, not 3")
        self.assertFalse(mask[45 + 3, 100 - 3])
        self.assertEqual(int(mask.sum()), int(mask[40:60, 95:145].sum()), "nothing outside the grown box")

    def test_reference_rois_are_never_excluded(self) -> None:
        reference = AreaRoi(1, 100.0, 100.0, Rectangle(16.0, 120.0), role="reference")
        self.assertFalse(roi_exclusion_mask(SHAPE, [reference]).any())


class ExclusionDigestTests(unittest.TestCase):
    """The provenance snapshot records what the exclusion reads: a circle as before, a rectangle with its shape (turning it changes the
    exclusion but not its reach)."""

    def setUp(self) -> None:
        self.settings = BackgroundSettings(flatten_background_enabled=True)

    def test_circles_keep_their_record(self) -> None:
        digest = background_exclusion_digest([AreaRoi(1, 10.0, 20.0, Circle(8.0))], self.settings, None)
        self.assertEqual(digest, {"rois": [{"center_x": 10.0, "center_y": 20.0, "reach_radius_px": 4.0}]})

    def test_a_turned_rectangle_changes_the_record(self) -> None:
        def digest(angle):
            return background_exclusion_digest([AreaRoi(1, 10.0, 20.0, Rectangle(6.0, 30.0, angle))], self.settings, None)

        self.assertNotEqual(digest(0.0), digest(90.0))


if __name__ == "__main__":
    unittest.main()

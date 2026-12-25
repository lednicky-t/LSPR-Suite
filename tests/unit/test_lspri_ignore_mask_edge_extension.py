"""The ignore mask, warped to another frame by the chromatic correction, covers the strip the warp uncovers at the image border when it
touches that border in the frame it was drawn in (`warp_boolean_mask_affine(extend_edges=True)`, SCAN_ALGORITHM_VERSION 3).

A longer wavelength sees a slightly wider field than the shorter one the mask was drawn at, so the warp brings in pixels the drawn mask
never had. They copy the nearest edge pixel: masked where the mask reached the edge, unmasked where it did not.
"""

from __future__ import annotations

import unittest

import numpy as np

from lspr_imaging_app.image_tools.chromatic.warp import warp_boolean_mask_affine
from lspr_imaging_app.image_tools.geometry.transform import GeometrySettings
from lspr_imaging_app.image_tools.preprocess import resolve_external_mask

SHIFT_RIGHT_3 = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 0.0]])  # content moves 3 px to the right: columns 0-2 uncovered


def _mask_touching_left_edge_in_rows_10_to_19() -> np.ndarray:
    mask = np.zeros((40, 50), dtype=bool)
    mask[10:20, 0:8] = True  # touches the left edge
    mask[25:30, 20:26] = True  # an island away from every edge
    return mask


class EdgeExtensionTests(unittest.TestCase):
    def test_uncovered_strip_is_masked_where_the_mask_touched_the_edge(self) -> None:
        warped = warp_boolean_mask_affine(_mask_touching_left_edge_in_rows_10_to_19(), SHIFT_RIGHT_3, extend_edges=True)
        self.assertTrue(warped[10:20, 0:11].all())  # strip + the shifted mask, no gap
        self.assertFalse(warped[:10, 0:3].any())  # rows where the mask did not touch the edge stay unmasked
        self.assertFalse(warped[20:, 0:3].any())

    def test_mask_away_from_the_edge_is_only_moved(self) -> None:
        mask = _mask_touching_left_edge_in_rows_10_to_19()
        with_edges = warp_boolean_mask_affine(mask, SHIFT_RIGHT_3, extend_edges=True)
        without = warp_boolean_mask_affine(mask, SHIFT_RIGHT_3)
        np.testing.assert_array_equal(with_edges[:, 3:], without[:, 3:])  # inside the image: identical
        self.assertTrue(with_edges[25:30, 23:29].all())

    def test_default_leaves_the_strip_unmasked(self) -> None:
        warped = warp_boolean_mask_affine(_mask_touching_left_edge_in_rows_10_to_19(), SHIFT_RIGHT_3)
        self.assertFalse(warped[:, 0:3].any())

    def test_float_route_matches_the_boolean_route(self) -> None:
        mask = _mask_touching_left_edge_in_rows_10_to_19()
        np.testing.assert_array_equal(
            warp_boolean_mask_affine(mask.astype(np.float64), SHIFT_RIGHT_3, extend_edges=True),
            warp_boolean_mask_affine(mask, SHIFT_RIGHT_3, extend_edges=True),
        )

    def test_the_mask_the_scan_and_display_use_extends_to_the_edge(self) -> None:
        resolved = resolve_external_mask(_mask_touching_left_edge_in_rows_10_to_19(), GeometrySettings(), SHIFT_RIGHT_3)
        self.assertTrue(resolved[10:20, 0:3].all())
        self.assertFalse(resolved[:10, 0:3].any())


if __name__ == "__main__":
    unittest.main()

"""`area_selection_to_raw`: the selection is copied into the mask as it is (2026-11-21).

Found on an OME-Zarr session where the bottom row could be selected but never masked: a 3x3 binary closing at the end of the function
counted everything outside the image as empty and so stripped the 1-pixel border of any selection touching the image edge. The closing
is gone (a mask is closed by the user's Close tool); without a rotation, flip or crop the result must be exactly the selection.
No Qt, no files.
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace

import numpy as np

from tests._paths import REPO_ROOT, ensure_repo_paths

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from lspr_imaging_app.image_tools.geometry.model import CropDefinition, GeometrySettings  # noqa: E402
from lspr_imaging_app.image_tools.geometry.transform import spatial_output_shape  # noqa: E402
from lspr_imaging_app.image_tools.preprocess import area_selection_to_raw  # noqa: E402

SHAPE = (60, 90)


class AreaSelectionToRawIdentityTests(unittest.TestCase):
    """No rotation, flip or crop: processed pixel (y, x) is raw pixel (y, x), so nothing may change."""

    def test_full_image_selection_keeps_every_pixel_including_the_border(self) -> None:
        full = np.ones(SHAPE, dtype=bool)
        raw = area_selection_to_raw(full, SHAPE, GeometrySettings())
        self.assertTrue(np.array_equal(raw, full), f"{int((~raw).sum())} pixels were lost")

    def test_bottom_row_selection_reaches_the_bottom_row(self) -> None:
        region = np.zeros(SHAPE, dtype=bool)
        region[-8:, 10:70] = True
        raw = area_selection_to_raw(region, SHAPE, GeometrySettings())
        self.assertEqual(int(raw[-1].sum()), 60)
        self.assertTrue(np.array_equal(raw, region))

    def test_every_edge_and_corner_survives(self) -> None:
        for name, (rows, cols) in {
            "top": (slice(0, 5), slice(20, 40)), "bottom": (slice(-5, None), slice(20, 40)),
            "left": (slice(20, 40), slice(0, 5)), "right": (slice(20, 40), slice(-5, None)),
            "top-left corner": (slice(0, 1), slice(0, 1)), "bottom-right corner": (slice(-1, None), slice(-1, None)),
        }.items():
            with self.subTest(name):
                region = np.zeros(SHAPE, dtype=bool)
                region[rows, cols] = True
                self.assertTrue(np.array_equal(area_selection_to_raw(region, SHAPE, GeometrySettings()), region))

    def test_no_morphology_is_applied(self) -> None:
        """A one-pixel hole and a lone pixel stay exactly as drawn (a closing would have filled the hole, an opening removed the pixel)."""
        region = np.zeros(SHAPE, dtype=bool)
        region[10:30, 10:30] = True
        region[20, 20] = False
        region[50, 70] = True
        self.assertTrue(np.array_equal(area_selection_to_raw(region, SHAPE, GeometrySettings()), region))

    def test_empty_selection_gives_an_empty_mask(self) -> None:
        self.assertFalse(area_selection_to_raw(np.zeros(SHAPE, dtype=bool), SHAPE, GeometrySettings()).any())


class AreaSelectionToRawRotationTests(unittest.TestCase):
    """With a rotation the raw grid is resampled: the mask stays where the selection is, to about a pixel (see the docstring)."""

    def test_rotated_selection_lands_on_the_same_area(self) -> None:
        raw_shape = (200, 300)
        geometry = replace(GeometrySettings(), rotation_angle_deg=1.5, crop=CropDefinition())
        out = spatial_output_shape(raw_shape, geometry)
        region = np.zeros(out, dtype=bool)
        region[int(out[0] * 0.3):int(out[0] * 0.7), int(out[1] * 0.3):int(out[1] * 0.7)] = True
        raw = area_selection_to_raw(region, raw_shape, geometry)
        self.assertEqual(raw.shape, raw_shape)
        # Same area to within the one-pixel edge accuracy and the scatter's isolated gaps (0.1 % at this angle, a few % allowed here).
        self.assertLess(abs(int(raw.sum()) - int(region.sum())) / region.sum(), 0.03)


def _holes(mask: np.ndarray) -> int:
    from scipy import ndimage

    return int((ndimage.binary_fill_holes(mask) & ~mask).sum())


class AreaSelectionToRawNoHolesTests(unittest.TestCase):
    """2026-12-16 (`docs/mask_tab_audit_2026-12-16.md` B2): under a rotation a filled selection becomes a filled mask. The old push left
    1-pixel holes (unmasked pixels inside a masked particle), bunched on the seams where the canvas grows by a pixel."""

    RAW = (300, 410)

    def _filled_selection(self, geometry: GeometrySettings) -> np.ndarray:
        from lspr_imaging_app.image_tools.preprocess import resolve_external_mask

        shown = resolve_external_mask(np.ones(self.RAW, dtype=bool), geometry, None)  # the displayed pixels that show raw data
        region = np.zeros(shown.shape, dtype=bool)
        region[10:-10, 10:-10] = True
        return region & shown

    def test_no_holes_at_any_angle_flip_or_crop(self) -> None:
        for angle in (0.045, 0.3, 1.91, -5.0, 33.0):
            for flip in (False, True):
                for crop in (CropDefinition(), CropDefinition(20, 15, 250, 180, enabled=True)):
                    geometry = GeometrySettings(rotation_angle_deg=angle, flip_horizontal=flip, crop=crop)
                    with self.subTest(angle=angle, flip=flip, crop=crop.enabled):
                        raw = area_selection_to_raw(self._filled_selection(geometry), self.RAW, geometry)
                        self.assertTrue(raw.any())
                        self.assertEqual(_holes(raw), 0)

    def test_a_small_particle_on_a_seam_has_no_hole(self) -> None:
        """The audit's example: 0.05 deg on 900 x 1300, a 12 px disc where the canvas seam runs (22 holes before)."""
        raw_shape = (900, 1300)
        geometry = GeometrySettings(rotation_angle_deg=0.05)
        out = spatial_output_shape(raw_shape, geometry)
        yy, xx = np.mgrid[: out[0], : out[1]]
        disc = (yy - 450) ** 2 + (xx - 650) ** 2 <= 12 * 12
        self.assertEqual(_holes(area_selection_to_raw(disc, raw_shape, geometry)), 0)

    def test_selection_from_mask_and_back_keeps_every_drawn_pixel(self) -> None:
        """"Selection from mask" then Replace: every raw pixel the display draws comes back as it was (only raw pixels no displayed pixel
        draws may differ, and those take the value around them)."""
        from scipy import ndimage

        from lspr_imaging_app.image_tools.geometry.transform import raw_pixels_drawn
        from lspr_imaging_app.image_tools.preprocess import resolve_external_mask

        mask = ndimage.binary_dilation(np.random.default_rng(2).random(self.RAW) < 0.003, iterations=3)
        for angle in (0.3, 1.91, -5.0):
            geometry = GeometrySettings(rotation_angle_deg=angle)
            back = area_selection_to_raw(resolve_external_mask(mask, geometry, None), self.RAW, geometry)
            drawn = raw_pixels_drawn(self.RAW, geometry)[1]
            with self.subTest(angle=angle):
                np.testing.assert_array_equal(back[drawn], mask[drawn])

    def test_the_empty_corners_a_rotation_adds_mark_nothing(self) -> None:
        """The old push clamped displayed pixels outside the raw image onto its edge pixels."""
        geometry = GeometrySettings(rotation_angle_deg=5.0)
        out = spatial_output_shape(self.RAW, geometry)
        corner = np.zeros(out, dtype=bool)
        corner[:4, :4] = True  # the rotated canvas' corner shows no raw pixel
        self.assertFalse(area_selection_to_raw(corner, self.RAW, geometry).any())

    def test_flip_and_crop_are_exact(self) -> None:
        rng = np.random.default_rng(1)
        for flip_h, flip_v in ((False, False), (True, False), (False, True), (True, True)):
            crop = CropDefinition(17, 9, 200, 150, enabled=True)
            geometry = GeometrySettings(flip_horizontal=flip_h, flip_vertical=flip_v, crop=crop)
            region = rng.random(spatial_output_shape(self.RAW, geometry)) < 0.3
            # The flips act on the whole raw frame before the crop: undo them on a full-size canvas.
            full = np.zeros(self.RAW, dtype=bool)
            full[crop.y : crop.y + crop.height, crop.x : crop.x + crop.width] = region
            expected = full[:, ::-1] if flip_h else full
            expected = expected[::-1, :] if flip_v else expected
            with self.subTest(flip_h=flip_h, flip_v=flip_v):
                np.testing.assert_array_equal(area_selection_to_raw(region, self.RAW, geometry), expected)

    def test_a_region_of_another_size_gives_an_empty_mask(self) -> None:
        geometry = GeometrySettings(rotation_angle_deg=1.0)
        self.assertFalse(area_selection_to_raw(np.ones((10, 10), dtype=bool), self.RAW, geometry).any())


if __name__ == "__main__":
    unittest.main()

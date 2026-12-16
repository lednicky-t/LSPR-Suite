"""Fixes of the Mask tab audit (2026-12-16, `apps/LSPRi/eva/docs/mask_tab_audit_2026-12-16.md`), pure logic, no widgets:

- Remove blob takes the whole blob, edge pixels no displayed pixel draws included (`raster_tools.blob_in_mask`);
- Load PNG is one undo step (`MaskModule.load_mask`) and a 0/1 file is read as a mask (`io.read_mask_image`);
- a persistent edit can say which later frames it does not reach (`MaskModule.individual_masks_after`);
- the particle Scan follows the frame order it is given (`scan_transients(in_given_order=True)`).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.image_tools.geometry.model import GeometrySettings
    from lspr_imaging_app.image_tools.mask import transient_scan
    from lspr_imaging_app.image_tools.mask.io import read_mask_image
    from lspr_imaging_app.image_tools.mask.module import MaskModule
    from lspr_imaging_app.image_tools.mask.raster_tools import blob_in_mask
    from lspr_imaging_app.image_tools.mask.transient_scan import ScanParams, scan_transients
    from lspr_imaging_app.image_tools.preprocess import area_selection_to_raw, resolve_external_mask
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class BlobInMaskTests(unittest.TestCase):
    def test_the_whole_blob_and_no_other_is_removed_under_a_rotation(self) -> None:
        """Every displayed blob, mapped back and grown by `blob_in_mask`, takes all of its raw blob (the footprint alone missed edge
        pixels no displayed pixel draws: invisible specks) and none of another one."""
        from scipy import ndimage

        raw = (300, 410)
        eight = np.ones((3, 3), dtype=bool)
        mask = ndimage.binary_dilation(np.random.default_rng(2).random(raw) < 0.003, iterations=3)
        raw_labels, _ = ndimage.label(mask, structure=eight)
        for angle in (0.045, 1.91, 5.0):
            geometry = GeometrySettings(rotation_angle_deg=angle)
            labels, count = ndimage.label(resolve_external_mask(mask, geometry, None), structure=eight)
            left = taken_from_others = 0
            for blob in range(1, count + 1):
                footprint = area_selection_to_raw(labels == blob, raw, geometry)
                removal = blob_in_mask(mask, footprint)
                own = np.isin(raw_labels, np.unique(raw_labels[footprint & mask]))
                left += int((own & ~removal).sum())
                taken_from_others += int((removal & ~own).sum())
            with self.subTest(angle=angle):
                self.assertEqual(left, 0)
                self.assertEqual(taken_from_others, 0)

    def test_only_mask_pixels_and_the_inputs_untouched(self) -> None:
        mask = np.zeros((20, 20), dtype=bool)
        mask[5:10, 5:10] = True
        footprint = np.zeros_like(mask)
        footprint[6:9, 6:9] = True
        before = (mask.copy(), footprint.copy())
        removal = blob_in_mask(mask, footprint)
        self.assertFalse((removal & ~mask).any())
        self.assertEqual(int(removal.sum()), 25)  # the 3x3 footprint grown by one: the whole 5x5 blob
        np.testing.assert_array_equal(mask, before[0])
        np.testing.assert_array_equal(footprint, before[1])
        self.assertFalse(blob_in_mask(mask, np.zeros_like(mask)).any())


class LoadMaskTests(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.mask = MaskModule()

    def tearDown(self) -> None:
        undo_manager.clear()

    def test_load_is_one_undo_step(self) -> None:
        drawn = np.zeros((8, 8), dtype=bool)
        drawn[2:4, 2:4] = True
        self.mask.load_mask((0, 500.0), "persistent", drawn)  # a hand-drawn mask (an undoable edit like any other)
        loaded = np.eye(8, dtype=bool)
        self.assertTrue(self.mask.load_mask((0, 500.0), "persistent", loaded, label="Load mask a.png"))
        np.testing.assert_array_equal(self.mask.resolve_mask_source((0, 500.0))[1], loaded)
        undo_manager.undo()
        np.testing.assert_array_equal(self.mask.resolve_mask_source((0, 500.0))[1], drawn)
        undo_manager.redo()
        np.testing.assert_array_equal(self.mask.resolve_mask_source((0, 500.0))[1], loaded)

    def test_loading_the_same_mask_changes_nothing(self) -> None:
        loaded = np.eye(8, dtype=bool)
        self.mask.load_mask((0, 500.0), "individual", loaded)
        self.assertFalse(self.mask.load_mask((0, 500.0), "individual", loaded))

    def test_a_persistent_load_replaces_the_frames_own_individual_mask(self) -> None:
        self.mask.set_mask_change((0, 500.0), "individual", np.ones((8, 8), dtype=bool))
        loaded = np.eye(8, dtype=bool)
        self.mask.load_mask((0, 500.0), "persistent", loaded)
        self.assertEqual(self.mask.own_scope((0, 500.0)), "persistent")
        np.testing.assert_array_equal(self.mask.resolve_mask_source((0, 500.0))[1], loaded)
        self.assertEqual(self.mask.individual_wavelengths(0), ())


class IndividualMasksAfterTests(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.mask = MaskModule()
        plane = np.zeros((8, 8), dtype=bool)
        self.mask.set_mask_change((0, 500.0), "persistent", plane)
        self.mask.set_mask_change((3, 500.0), "persistent", plane)  # the next persistent mask
        for frame in ((0, 450.0), (0, 600.0), (1, 500.0), (2, 700.0), (4, 500.0)):
            self.mask.set_mask_change(frame, "individual", plane)

    def tearDown(self) -> None:
        undo_manager.clear()

    def test_counts_the_later_individual_frames_until_the_next_persistent_mask(self) -> None:
        # From (0, 500): (0, 600), (1, 500), (2, 700) hide it; (0, 450) is earlier, (4, 500) follows the next persistent mask.
        self.assertEqual(self.mask.individual_masks_after((0, 500.0)), 3)
        self.assertEqual(self.mask.individual_masks_after((2, 500.0)), 1)  # (2, 700) only
        self.assertEqual(self.mask.individual_masks_after((3, 500.0)), 1)  # (4, 500)

    def test_nothing_without_a_persistent_mask(self) -> None:
        empty = MaskModule()
        empty.set_mask_change((1, 500.0), "individual", np.zeros((8, 8), dtype=bool))
        self.assertEqual(empty.individual_masks_after((0, 500.0)), 0)


class ReadMaskImageTests(unittest.TestCase):
    def _read(self, pixels: np.ndarray) -> np.ndarray:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mask.png"
            Image.fromarray(pixels.astype(np.uint8), mode="L").save(path)
            return read_mask_image(path, expected_shape=pixels.shape)

    def test_a_zero_one_file_is_a_mask(self) -> None:
        pixels = np.zeros((6, 7), dtype=np.uint8)
        pixels[1:3, 2:5] = 1
        np.testing.assert_array_equal(self._read(pixels), pixels == 1)

    def test_a_zero_255_file_is_read_as_before(self) -> None:
        pixels = np.zeros((6, 7), dtype=np.uint8)
        pixels[1:3, 2:5] = 255
        pixels[5, 6] = 100  # below the 128 threshold
        np.testing.assert_array_equal(self._read(pixels), pixels >= 128)


class ScanFrameOrderTests(unittest.TestCase):
    """The order passed to the passage linking is the frame order the scan follows."""

    def _order_seen(self, frame_index: dict[int, tuple[float, ...]], **kwargs: object) -> list[tuple[int, float]]:
        seen: list[list[tuple[int, float]]] = []
        original = transient_scan.link_passages

        def spy(events, order, *args, **kw):  # noqa: ANN001, ANN002, ANN003 - the real signature, passed on
            seen.append(list(order))
            return original(events, order, *args, **kw)

        transient_scan.link_passages = spy
        try:
            scan_transients(frame_index, lambda c, w: np.ones((16, 16), dtype=np.float32), ScanParams(workers=1), **kwargs)
        finally:
            transient_scan.link_passages = original
        return seen[0]

    def test_ascending_by_default(self) -> None:
        order = self._order_seen({0: (600.0, 500.0), 1: (600.0, 500.0)})
        self.assertEqual(order, [(0, 500.0), (0, 600.0), (1, 500.0), (1, 600.0)])

    def test_recording_order_when_given(self) -> None:
        order = self._order_seen({0: (600.0, 500.0), 1: (600.0, 500.0)}, in_given_order=True)
        self.assertEqual(order, [(0, 600.0), (0, 500.0), (1, 600.0), (1, 500.0)])


if __name__ == "__main__":
    unittest.main()

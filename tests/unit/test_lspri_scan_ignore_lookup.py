"""The ignore-mask lookup the scan worker reuses from frame to frame (2026-12-01) gives, **bit for bit**, what the reduction gives when it asks the
mask itself, so "same hash => same numbers" holds and `SCAN_ALGORITHM_VERSION` needs no bump.

Why: a persistent ignore mask is the same processed-space mask for every cube at one wavelength, and the pixel layout is the same too, so the
worker works out once which ROI pixels the mask removes (`frame_reduce.ignore_lookup`) and keeps it per (layout, ``ignore_key``)
(`scan._Worker.mask_lookup`) instead of asking the mask again for each frame (~3 ms of ~17 ms per frame, docs/scan_speed_2026-12-01.md).
The lookup depends only on the mask and the layout, never on pixel values. Every case of the mean fast path test runs again here with a lookup
made beforehand, plus: one lookup reused over many frames of different pixels, and the worker cache's keys, counting and size limit.
No Qt, no files, small synthetic images.
"""

from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import frame_reduce as fr
    from lspr_imaging_app.analysis import scan
    from lspr_imaging_app.domain.roi_model import AreaRoiDetectionSettings
    from lspr_imaging_app.image_tools.background.model import BackgroundSettings
    from lspr_imaging_app.image_tools.geometry.model import GeometrySettings
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

from tests.unit import test_lspri_frame_reduce_mean_fast_path as base  # noqa: E402


def _both_with_lookup(rois, image, ignore=None, affine=base.IDENTITY, exclusion=fr.EXCLUDE_ALL_SAMPLE_ROIS):
    """(general path result, fast path result with a lookup made before the pixels were known)."""
    rs = fr.build_roi_set(rois, base.BORDER)
    layout = fr.build_layout(rs, affine, image.shape, exclusion)
    lookup = fr.ignore_lookup(layout, ignore)
    general = fr.reduce_frame(rs, image, ignore, affine, ("mean",), exclusion_mode=exclusion, layout=layout)
    fast = fr.reduce_frame(
        rs, None, ignore, affine, ("mean",), exclusion_mode=exclusion, layout=layout,
        layout_values=image.reshape(-1)[layout.needed_flat], mask_lookup=lookup,
    )
    return general, fast


class LookupMadeBeforehandTests(base.MeanFastPathTests):
    """Every case of the mean fast path test, with the reduction handed a lookup instead of the mask being asked inside."""

    def setUp(self) -> None:
        self._saved_both = base._both
        base._both = _both_with_lookup

    def tearDown(self) -> None:
        base._both = self._saved_both


def _mask() -> np.ndarray:
    ignore = np.zeros((base.HEIGHT, base.WIDTH), dtype=bool)
    ignore[20:60, 30:90] = True
    return ignore


class LookupReuseTests(unittest.TestCase):
    def test_one_lookup_over_many_frames_is_the_same_as_asking_each_time(self):
        rs = fr.build_roi_set(base._roi_grid(14.0, references=(6,)), base.BORDER)
        layout = fr.build_layout(rs, base.CHROMATIC, (base.HEIGHT, base.WIDTH), fr.EXCLUDE_ALL_SAMPLE_ROIS)
        ignore = _mask()
        lookup = fr.ignore_lookup(layout, ignore)
        for seed in range(8):  # different pixels (some NaN), same mask: the cubes of one wavelength
            image = base._image(100 + seed)
            image[::9, ::4] = np.nan
            values = image.reshape(-1)[layout.needed_flat]
            fresh = fr.reduce_frame(rs, None, ignore, base.CHROMATIC, ("mean",), layout=layout, layout_values=values)
            reused = fr.reduce_frame(rs, None, ignore, base.CHROMATIC, ("mean",), layout=layout, layout_values=values, mask_lookup=lookup)
            base.MeanFastPathTests.assert_same(self, fresh, reused)
            self.assertGreater(int(reused.n_masked.sum()), 0)

    def test_lookup_arrays_are_read_only(self):
        rs = fr.build_roi_set(base._roi_grid(14.0), base.BORDER)
        layout = fr.build_layout(rs, base.IDENTITY, (base.HEIGHT, base.WIDTH), fr.EXCLUDE_ALL_SAMPLE_ROIS)
        for ignore in (_mask(), None):
            lookup = fr.ignore_lookup(layout, ignore)
            self.assertFalse(lookup.masked.flags.writeable)
            if lookup.ignored is not None:
                self.assertFalse(lookup.ignored.flags.writeable)

    def test_mask_of_another_shape_or_no_mask_removes_nothing(self):
        rs = fr.build_roi_set(base._roi_grid(14.0), base.BORDER)
        layout = fr.build_layout(rs, base.IDENTITY, (base.HEIGHT, base.WIDTH), fr.EXCLUDE_ALL_SAMPLE_ROIS)
        for ignore in (None, np.ones((10, 10), dtype=bool)):
            lookup = fr.ignore_lookup(layout, ignore)
            self.assertIsNone(lookup.ignored)
            self.assertEqual(int(lookup.masked.sum()), 0)


class WorkerCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.worker = scan._Worker(scan.ScanSettings(GeometrySettings(), BackgroundSettings(), AreaRoiDetectionSettings()))
        rs = fr.build_roi_set(base._roi_grid(14.0), base.BORDER)
        self.layout = fr.build_layout(rs, base.IDENTITY, (base.HEIGHT, base.WIDTH), fr.EXCLUDE_ALL_SAMPLE_ROIS)
        self.other_layout = fr.build_layout(rs, base.CHROMATIC, (base.HEIGHT, base.WIDTH), fr.EXCLUDE_ALL_SAMPLE_ROIS)

    def _frame(self, ignore, key):
        return scan.FrameJob("unused", base.IDENTITY, ignore, key)

    def test_same_mask_key_and_layout_is_reused(self):
        first = self.worker.mask_lookup(self.layout, self._frame(_mask(), b"a"))
        second = self.worker.mask_lookup(self.layout, self._frame(_mask(), b"a"))  # another array of the same mask, as after pickling
        self.assertIs(first, second)
        self.assertEqual((self.worker.ignore_lookup_hits, self.worker.ignore_lookup_misses), (1, 1))

    def test_another_key_or_layout_is_a_new_lookup(self):
        a = self.worker.mask_lookup(self.layout, self._frame(_mask(), b"a"))
        b = self.worker.mask_lookup(self.layout, self._frame(_mask(), b"b"))
        c = self.worker.mask_lookup(self.other_layout, self._frame(_mask(), b"a"))
        self.assertIsNot(a, b)
        self.assertIsNot(a, c)
        self.assertEqual((self.worker.ignore_lookup_hits, self.worker.ignore_lookup_misses), (0, 3))

    def test_no_mask_or_no_key_is_not_cached(self):
        self.assertIsNone(self.worker.mask_lookup(self.layout, self._frame(None, None)))
        self.assertIsNone(self.worker.mask_lookup(self.layout, self._frame(_mask(), None)))  # a hand-built job: the reduction asks the mask itself
        self.assertEqual((self.worker.ignore_lookup_hits, self.worker.ignore_lookup_misses), (0, 0))

    def test_size_is_limited_and_oldest_go_first(self):
        for k in range(scan.IGNORE_LOOKUPS_KEPT + 5):
            self.worker.mask_lookup(self.layout, self._frame(_mask(), b"key%d" % k))
        self.assertEqual(len(self.worker._ignore_lookups), scan.IGNORE_LOOKUPS_KEPT)
        self.worker.mask_lookup(self.layout, self._frame(_mask(), b"key0"))  # the oldest was dropped: worked out again
        self.assertEqual(self.worker.ignore_lookup_hits, 0)
        self.worker.mask_lookup(self.layout, self._frame(_mask(), b"key%d" % (scan.IGNORE_LOOKUPS_KEPT + 4)))  # the newest is still there
        self.assertEqual(self.worker.ignore_lookup_hits, 1)

    def test_entries_never_keep_their_layout_alive(self):
        """2026-12-07: a lookup or read plan used to hold its layout (~9 MB), keeping up to 128 layouts per worker alive beside the LayoutCache;
        now a layout's entries go when the layout is freed, and a dropped worker is not kept alive by them either."""
        import gc
        import weakref

        rs = fr.build_roi_set(base._roi_grid(14.0), base.BORDER)
        layout = fr.build_layout(rs, base.CHROMATIC, (base.HEIGHT, base.WIDTH), fr.EXCLUDE_ALL_SAMPLE_ROIS)
        gone = weakref.ref(layout)
        self.worker.mask_lookup(layout, self._frame(_mask(), b"a"))
        self.worker.mask_lookup(self.layout, self._frame(_mask(), b"a"))
        self.worker._read_plans[(self.worker._watch(layout), "grid")] = None  # a read plan of the same layout
        self.assertEqual((len(self.worker._ignore_lookups), len(self.worker._read_plans)), (2, 1))
        del layout
        gc.collect()
        self.assertIsNone(gone())  # nothing in the worker held it
        self.assertEqual((len(self.worker._ignore_lookups), len(self.worker._read_plans)), (1, 0))  # its entries went with it; the other stays
        worker = weakref.ref(self.worker)
        self.worker = None
        gc.collect()
        self.assertIsNone(worker())  # the finalizer of self.layout (still alive) does not keep the worker


if __name__ == "__main__":
    unittest.main()

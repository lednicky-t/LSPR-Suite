"""A sample with no ring keeps its own value in the scan (2026-12-18, `SCAN_ALGORITHM_VERSION` 2).

The bug: `frame_reduce` stored a sample's mean only when it also had valid ring pixels (a reference ROI was the one exception). A rim-less sample
whose reference is a linked reference ROI (the Stripes tool, "Turn rim off" + "Rim to reference") therefore had NaN stored for its own value in
every cell, and the Spectra panel had nothing to draw ("No wavelength has a value for this ROI"). The older pairing tests built their stored
numbers by hand, so none of them ran a rim-less sample through the real reduction.

Here every step runs for real on small synthetic frames: `reduce_frame` (both paths and every method) -> a `StoredScan` -> `pair_scan` ->
`prepare_spectra`. Region values are constants inside blocks of the image, so every expected number is exact whatever the pixel-edge rules are.
Also pinned: a sample with a ring (the usual case) stores exactly what it stored before, a fully ignored region still gives no value, and the
fingerprint changed (old scans are out of date). No Qt, no files.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import frame_reduce as fr
    from lspr_imaging_app.analysis import scan_fingerprint
    from lspr_imaging_app.analysis.query import formula_spectrum
    from lspr_imaging_app.analysis.reference_pairing import REFERENCE, SAMPLE, pair_scan
    from lspr_imaging_app.analysis.display_scan import display_scan_of
    from lspr_imaging_app.analysis.scan_store import StoredScan
    from lspr_imaging_app.analysis.scan_view import SpectraRequest, SpectrumFitJob, prepare_spectra
    from lspr_imaging_app.analysis.settings import MetricSettings
    from lspr_imaging_app.domain.roi_model import AreaRoi
    from lspr_imaging_app.domain.roi_shapes import Border, Circle, NO_BORDER, Rectangle
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

H, W = 80, 160
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
WL = (500.0, 510.0, 520.0, 530.0)
RING = Border(3.0, 4.0)


def _frame(sample_value: float, reference_value: float, background: float = 700.0) -> np.ndarray:
    """A frame with a constant block under each ROI: the sample's at x 20..40, the reference's at x 100..120 (both y 20..40)."""
    image = np.full((H, W), background, dtype=np.float32)
    image[15:46, 15:46] = sample_value  # a margin round the ROI so every pixel it can read is the block's
    image[15:46, 95:126] = reference_value
    return image


def _rimless_pair(shape_of=lambda: Rectangle(10.0, 12.0, 0.0), links: tuple[int, ...] = (2,)) -> list[AreaRoi]:
    sample = AreaRoi(1, 30.0, 30.0, shape_of(), border=NO_BORDER, reference_roi_ids=links)
    reference = AreaRoi(2, 110.0, 30.0, shape_of(), border=NO_BORDER, role="reference")
    return [sample, reference]


def _both_paths(rois: list[AreaRoi], image: np.ndarray, ignore=None, default=NO_BORDER):
    """(general path, fast path) of the mean on the same pixels."""
    rs = fr.build_roi_set(rois, default)
    layout = fr.build_layout(rs, IDENTITY, image.shape)
    general = fr.reduce_frame(rs, image, ignore, IDENTITY, ("mean",), layout=layout)
    fast = fr.reduce_frame(rs, None, ignore, IDENTITY, ("mean",), layout=layout, layout_values=image.reshape(-1)[layout.needed_flat])
    return rs, general, fast


def _stored(rois: list[AreaRoi], reductions: list[fr.FrameReduction]) -> StoredScan:
    """One cube, one wavelength per reduction: what the scan file holds, built from the real reduction."""
    n, n_wl = len(rois), len(reductions)

    def stack(get) -> np.ndarray:
        return np.stack([np.asarray(get(r)) for r in reductions], axis=1)[None]  # [cube, roi, wavelength, side]

    return StoredScan(
        path=Path("memory.h5"), attrs={}, cube_indices=(0,), roi_ids=tuple(r.area_roi_id for r in rois), wavelength_nm=WL[:n_wl],
        acquired_at_unix_ms=np.zeros((1, n_wl), dtype=np.int64), values={"mean": stack(lambda r: r.values["mean"])},
        std=stack(lambda r: r.std), n_valid=stack(lambda r: r.n_valid).astype(np.uint32),
        n_nominal=stack(lambda r: r.n_nominal).astype(np.uint32), n_masked=stack(lambda r: r.n_masked).astype(np.uint32),
        cell_hash=np.ones((1, n), dtype=np.uint64), recipe_id=np.ones((1, n), dtype=np.int32), layout_id=np.ones(1, dtype=np.int32),
    )


class RimlessSampleKeepsItsValueTest(unittest.TestCase):
    def test_a_rimless_sample_stores_its_own_mean_and_no_reference_on_both_paths(self) -> None:
        for name, shape_of in (("rectangle", lambda: Rectangle(10.0, 12.0, 0.0)), ("circle", lambda: Circle(11.0))):
            with self.subTest(name):
                rois = _rimless_pair(shape_of)
                _rs, general, fast = _both_paths(rois, _frame(1200.0, 900.0))
                for label, red in (("general", general), ("fast", fast)):
                    mean = red.values["mean"]
                    self.assertEqual(mean[0, SAMPLE], 1200.0, f"{label}: the sample's own region")
                    self.assertTrue(np.isnan(mean[0, REFERENCE]), f"{label}: no ring, so no built-in reference")
                    self.assertEqual(red.n_valid[0, REFERENCE], 0)
                    self.assertEqual(mean[1, SAMPLE], 900.0, f"{label}: the reference ROI is one region")
                    self.assertTrue(np.isnan(mean[1, REFERENCE]))
                    self.assertTrue(np.isfinite(red.std[0, SAMPLE]), f"{label}: its spread was stored all along")
                np.testing.assert_array_equal(general.values["mean"], fast.values["mean"])  # the two paths stay bit for bit the same
                np.testing.assert_array_equal(general.std, fast.std)

    def test_every_reduction_method_keeps_the_rimless_sample_too(self) -> None:
        rois = _rimless_pair()
        rs = fr.build_roi_set(rois, NO_BORDER)
        red = fr.reduce_frame(rs, _frame(1200.0, 900.0), None, IDENTITY, ("mean", "median", "trimmed_mean", "plane_fit"))
        for method, mean in red.values.items():
            with self.subTest(method):
                self.assertEqual(mean[0, SAMPLE], 1200.0)
                self.assertTrue(np.isnan(mean[0, REFERENCE]))
                self.assertEqual(mean[1, SAMPLE], 900.0)

    def test_a_noisy_region_gives_the_same_mean_as_a_hand_calculation(self) -> None:
        rng = np.random.default_rng(3)
        image = rng.normal(1000.0, 50.0, (H, W)).astype(np.float32)
        rois = _rimless_pair()
        rs, general, fast = _both_paths(rois, image)
        layout = fr.build_layout(rs, IDENTITY, image.shape)
        pixels = image.reshape(-1)[layout.sample_flat[layout.sample_roi == 0]].astype(np.float64)
        self.assertGreater(pixels.size, 100)
        self.assertEqual(general.values["mean"][0, SAMPLE], pixels.sum() / pixels.size)
        self.assertEqual(fast.values["mean"][0, SAMPLE], general.values["mean"][0, SAMPLE])

    def test_a_region_with_no_valid_pixel_still_gives_no_value(self) -> None:
        rois = _rimless_pair()
        everything = np.ones((H, W), dtype=bool)  # every pixel ignored
        _rs, general, fast = _both_paths(rois, _frame(1200.0, 900.0), ignore=everything)
        for red in (general, fast):
            self.assertTrue(np.isnan(red.values["mean"]).all())
            self.assertTrue((red.n_valid == 0).all())

    def test_a_sample_whose_ring_is_all_ignored_keeps_its_value_but_has_no_ring_value(self) -> None:
        sample = AreaRoi(1, 30.0, 30.0, Circle(10.0), border=RING)
        rs = fr.build_roi_set([sample], RING)
        layout = fr.build_layout(rs, IDENTITY, (H, W))
        ignore = np.zeros(H * W, dtype=bool)
        ignore[layout.ring_flat] = True
        image = _frame(1200.0, 900.0)
        for red in (
            fr.reduce_frame(rs, image, ignore.reshape(H, W), IDENTITY, ("mean",), layout=layout),
            fr.reduce_frame(rs, None, ignore.reshape(H, W), IDENTITY, ("mean",), layout=layout, layout_values=image.reshape(-1)[layout.needed_flat]),
        ):
            self.assertEqual(red.values["mean"][0, SAMPLE], 1200.0)
            self.assertTrue(np.isnan(red.values["mean"][0, REFERENCE]))
            self.assertEqual(red.n_valid[0, REFERENCE], 0)


class SamplesWithARingAreUnchangedTest(unittest.TestCase):
    """The usual session (a ring on every sample, perhaps reference ROIs) must store the numbers it stored before the fix, bit for bit."""

    def test_with_a_ring_the_stored_mean_is_the_old_rule_on_random_frames_and_masks(self) -> None:
        rng = np.random.default_rng(7)
        rois = []
        for k in range(12):
            rois.append(AreaRoi(k + 1, 15.0 + 12.0 * k, 40.0, Circle(8.0 if k % 2 else 5.0), role="reference" if k in (3, 8) else "sample"))
        rois.append(AreaRoi(13, 60.0, 15.0, Rectangle(9.0, 6.0, 20.0), border=Border(2.0, 3.0)))
        rs = fr.build_roi_set(rois, RING)
        for trial in range(4):
            image = rng.normal(1000.0, 60.0, (H, W)).astype(np.float32)
            image[rng.random((H, W)) < 0.03] = np.nan
            ignore = rng.random((H, W)) < (0.0 if trial == 0 else 0.15)
            layout = fr.build_layout(rs, IDENTITY, image.shape)
            new = fr.reduce_frame(rs, image, ignore, IDENTITY, ("mean",), layout=layout).values["mean"]
            # the old rule, from first principles: a sample's mean and ring mean, both or neither; a reference ROI's region alone
            flat = image.reshape(-1).astype(np.float64)
            good = np.isfinite(flat) & ~ignore.reshape(-1)
            for i in range(rs.n):
                s_px = layout.sample_flat[layout.sample_roi == i]
                r_px = layout.ring_flat[layout.ring_roi == i]
                s_px, r_px = s_px[good[s_px]], r_px[good[r_px]]
                s_ok, r_ok = s_px.size > 0, r_px.size > 0
                old_sample = flat[s_px].sum() / s_px.size if s_ok and (r_ok or rs.is_ref[i]) else np.nan
                old_ring = flat[r_px].sum() / r_px.size if s_ok and (r_ok or rs.is_ref[i]) and r_ok else np.nan
                if s_ok and r_ok and not rs.is_ref[i]:  # the cases the fix leaves alone must agree exactly
                    self.assertEqual(new[i, SAMPLE], old_sample, f"trial {trial}, ROI {i + 1}")
                    self.assertEqual(new[i, REFERENCE], old_ring, f"trial {trial}, ROI {i + 1}")
                if rs.is_ref[i]:
                    self.assertTrue(np.isnan(new[i, REFERENCE]))
                    if s_ok:
                        self.assertEqual(new[i, SAMPLE], old_sample)
                if not s_ok:
                    self.assertTrue(np.isnan(new[i]).all(), f"trial {trial}, ROI {i + 1}: nothing valid, nothing stored")


class WholeChainTest(unittest.TestCase):
    """Real reduction -> stored scan -> pairing with the linked reference -> the spectrum the Spectra panel draws."""

    def test_a_rimless_sample_linked_to_a_reference_roi_has_a_spectrum(self) -> None:
        rois = _rimless_pair()
        sample_values, reference_values = (1000.0, 1100.0, 1250.0, 1180.0), (900.0, 905.0, 910.0, 915.0)
        reductions = [_both_paths(rois, _frame(s, r))[1] for s, r in zip(sample_values, reference_values)]
        stored = _stored(rois, reductions)
        paired = display_scan_of(stored, rois)  # the pairing as the app does it
        request = SpectraRequest(roi_ids=(1,), cube=0, formula_key="absorbance", metric=MetricSettings())
        (job,) = prepare_spectra(paired, request)
        self.assertIsInstance(job, SpectrumFitJob, "it used to be an empty spectrum: 'No wavelength has a value for this ROI'")
        want = formula_spectrum(np.asarray(WL), np.asarray(sample_values), np.asarray(reference_values), "absorbance").values
        np.testing.assert_array_equal(job.spectrum.values, want)

    def test_two_linked_references_are_pooled_with_the_samples_own_value(self) -> None:
        sample = AreaRoi(1, 30.0, 30.0, Rectangle(10.0, 12.0, 0.0), border=NO_BORDER, reference_roi_ids=(2, 3))
        ref_a = AreaRoi(2, 110.0, 30.0, Rectangle(10.0, 12.0, 0.0), border=NO_BORDER, role="reference")
        ref_b = AreaRoi(3, 110.0, 30.0, Rectangle(10.0, 12.0, 0.0), border=NO_BORDER, role="reference")  # the same pixels twice: same mean
        rois = [sample, ref_a, ref_b]
        reductions = [_both_paths(rois, _frame(s, 900.0))[1] for s in (1000.0, 1100.0)]
        paired = pair_scan(_stored(rois, reductions), rois).stored
        self.assertEqual(paired.roi_ids, (1,))
        np.testing.assert_array_equal(paired.values["mean"][0, 0, :, SAMPLE], [1000.0, 1100.0])
        np.testing.assert_allclose(paired.values["mean"][0, 0, :, REFERENCE], [900.0, 900.0], rtol=1e-12)

    def test_a_rimless_sample_with_no_link_has_a_value_but_no_spectrum_and_says_why(self) -> None:
        rois = _rimless_pair(links=())[:1]
        stored = _stored(rois, [_both_paths(rois, _frame(1200.0, 900.0))[1] for _ in WL])
        paired = display_scan_of(stored, rois)
        request = SpectraRequest(roi_ids=(1,), cube=0, formula_key="absorbance", metric=MetricSettings())
        (spectrum,) = prepare_spectra(paired, request, reference_notes={1: "No reference: the ROI has no ring and no linked reference ROI."})
        self.assertNotIsInstance(spectrum, SpectrumFitJob)  # nothing to divide by
        self.assertIn("No reference", spectrum.note)


class OldScansAreOutOfDateTest(unittest.TestCase):
    def test_the_algorithm_version_is_at_least_2(self) -> None:
        self.assertGreaterEqual(scan_fingerprint.SCAN_ALGORITHM_VERSION, 2)

    def test_the_cell_hash_changes_with_the_version(self) -> None:
        from tests.unit.test_lspri_analysis_scan_store import _App  # the small fake app the other fingerprint tests use

        plan = _App().plan()
        new = scan_fingerprint.cell_hashes(plan)
        with mock.patch.object(scan_fingerprint, "SCAN_ALGORITHM_VERSION", 1):
            old = scan_fingerprint.cell_hashes(_App().plan())
        self.assertTrue(all((a != b).all() for a, b in zip(new, old)), "every cell of an old scan is out of date")


if __name__ == "__main__":
    unittest.main()

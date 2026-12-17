"""`tasks.compute_cell` (the reference implementation) follows the scan's reference-ROI rule (2026-12-17).

The scan (`frame_reduce`) treats a reference ROI as one region since 2026-11-18: no ring, its pixels in the sample column, its region
minus every *sample* ROI's aperture, and the exclusion union made of sample ROIs only (a reference ROI's region takes pixels from nobody).
`compute_cell` still gave a reference ROI a ring, so the golden check (`tools/scan_golden_check.py`) reported every reference ROI as a
problem. This pins that both now give the same pixel counts and values, per side and per reduction method, with a reference ROI that
overlaps a sample aperture and sits inside a sample ROI's ring. No Qt, no dataset, a small synthetic image.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import frame_reduce as fr
    from lspr_imaging_app.analysis.tasks import WavelengthComputeInput, compute_cell
    from lspr_imaging_app.domain.roi_model import AreaRoi
    from lspr_imaging_app.domain.roi_shapes import Border, Circle
    from lspr_imaging_app.frame_naming import FrameNamingScheme
    from lspr_imaging_app.image_tools.background.model import BackgroundSettings
    from lspr_imaging_app.image_tools.geometry.model import GeometrySettings
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

HEIGHT, WIDTH = 120, 170
CHROMATIC = np.array([[1.004, 0.0021, -2.4], [-0.0017, 0.9985, 1.3]])
BORDER = Border.from_ring_diameters(12.0, 24.0, 36.0)
SAMPLE_SIDE, REFERENCE_SIDE = 0, 1


def _rois() -> list[AreaRoi]:
    # ROI 2 (reference) overlaps ROI 1's aperture and lies in ROI 1's ring; ROI 3 is a sample ROI far away; ROI 4 a reference ROI alone.
    return [
        AreaRoi(1, 50.0, 60.0, Circle(12.0)),
        AreaRoi(2, 62.0, 60.0, Circle(16.0), role="reference"),
        AreaRoi(3, 120.0, 40.0, Circle(10.0)),
        AreaRoi(4, 130.0, 90.0, Circle(14.0), role="reference"),
    ]


def _image() -> np.ndarray:
    image = np.random.default_rng(3).normal(1000.0, 60.0, (HEIGHT, WIDTH)).astype(np.float32)
    image[58:62, 60:66] = np.nan  # a few pixels without a value inside the reference ROI's region
    return image


class TestComputeCellReferenceRoi(unittest.TestCase):
    def _cells(self, method: str, mode: str):
        rois = tuple(_rois())
        image = _image()
        wl_input = WavelengthComputeInput(
            wavelength_nm=500.0, raw_image=image, geometry_settings=GeometrySettings(), background_settings=BackgroundSettings(),
            chromatic_affine=CHROMATIC, resolved_mask=None, mask_authored_frame=None, mask_scope=None,
        )
        cells = []
        with tempfile.TemporaryDirectory() as tmp:
            for roi in rois:
                cells.append(compute_cell(
                    roi, 0, {500.0: wl_input}, reduction_method=method, trimmed_mean_fraction=0.1, default_border=BORDER,
                    masks_dir=Path(tmp), chromatic_dir=Path(tmp), settings_dir=Path(tmp),
                    naming=FrameNamingScheme(cube_digits=3, wavelength_decimals=1), all_rois=rois, reference_exclusion_mode=mode,
                ))
        rs = fr.build_roi_set(rois, BORDER)
        scan = fr.reduce_frame(rs, image, None, CHROMATIC, (method,), trimmed_fraction=0.1, exclusion_mode=mode)
        return cells, scan

    def test_counts_and_values_match_the_scan(self) -> None:
        for mode in (fr.EXCLUDE_ALL_SAMPLE_ROIS, "none"):
            for method in ("mean", "median", "trimmed_mean", "plane_fit"):
                with self.subTest(mode=mode, method=method):
                    cells, scan = self._cells(method, mode)
                    for row, cell in enumerate(cells):
                        cov = cell.coverage[0]
                        self.assertEqual((cov.n_sample_nominal, cov.n_sample_valid), (scan.n_nominal[row, SAMPLE_SIDE], scan.n_valid[row, SAMPLE_SIDE]))
                        self.assertEqual((cov.n_reference_nominal, cov.n_reference_valid), (scan.n_nominal[row, REFERENCE_SIDE], scan.n_valid[row, REFERENCE_SIDE]))
                        expected = scan.values[method][row]
                        # compute_cell's mean accumulates in float32, the scan's in float64 (frame_reduce module docstring)
                        np.testing.assert_allclose(cell.sample_values[0], expected[SAMPLE_SIDE], rtol=1e-6)
                        np.testing.assert_allclose(cell.reference_values[0], expected[REFERENCE_SIDE], rtol=1e-6)

    def test_a_reference_roi_has_no_ring_and_loses_the_sample_aperture(self) -> None:
        cells, _ = self._cells("mean", fr.EXCLUDE_ALL_SAMPLE_ROIS)
        reference = cells[1].coverage[0]
        self.assertEqual(reference.n_reference_nominal, 0)
        self.assertTrue(np.isnan(cells[1].reference_values[0]))
        self.assertTrue(np.isfinite(cells[1].sample_values[0]))
        cells_none, _ = self._cells("mean", "none")
        self.assertLess(reference.n_sample_nominal, cells_none[1].coverage[0].n_sample_nominal)  # ROI 1's aperture was cut out
        # The reference ROI's region takes nothing from ROI 1's ring: the ring is larger than when ROI 2 is a sample ROI
        as_sample = [AreaRoi(r.area_roi_id, r.center_x, r.center_y, r.shape) for r in _rois()]
        rs = fr.build_roi_set(as_sample, BORDER)
        scan_as_sample = fr.reduce_frame(rs, _image(), None, CHROMATIC, ("mean",), exclusion_mode=fr.EXCLUDE_ALL_SAMPLE_ROIS)
        self.assertGreater(cells[0].coverage[0].n_reference_nominal, scan_as_sample.n_nominal[0, REFERENCE_SIDE])


if __name__ == "__main__":
    unittest.main()

"""The readers hand out only an OME-Zarr export's measured window, and a session made in the padded planes is moved onto it once, with a
copy of its file kept (`apps/LSPRi/eva/docs/measured_area_reader_crop_2026-12-25.md`).

A small export with a rotation (so the export writes a `valid_mask`) and a frame that pads every side. Checked: the window the app reads
(`ome_zarr_pixel_grid`, `load_image_shape`, `dataset_pixel_grid`), the whole read (fast reader and the zarr fallback), a region read, a
partial read, and the valid mask, all against the stored array cut to the window; then the session load: a file without a grid is moved,
its file is copied first and not changed, and a session of another plane size fails before anything is copied.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    import lspr_imaging_app.dataset.ome_zarr_export as ome_zarr_export
    from lspr_imaging_app import plane_reader
    from lspr_imaging_app.dataset.io import dataset_load_plane_roi, dataset_pixel_grid, load_image_shape, load_ome_zarr_dataset
    from lspr_imaging_app.dataset.model import ImageDataset, ImageKey, ImageRecord
    from lspr_imaging_app.domain.roi_model import AreaRoi
    from lspr_imaging_app.domain.roi_shapes import Circle
    from lspr_imaging_app.frame_naming import FrameNamingScheme
    from lspr_imaging_app.image_tools.geometry.model import GeometrySettings
    from lspr_imaging_app.image_tools.geometry.transform import spatial_output_shape
    from lspr_imaging_app.pixel_grid import PixelGrid
    from lspr_imaging_app.storage.session import BEFORE_GRID_MOVE_PREFIX, SessionState, save_session, session_dir, session_path
    from lspr_imaging_app.storage.session_load_task import _read
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

H, W = 40, 56
CHUNK = (16, 12)
WAVELENGTHS_NM = [450.0, 500.0]
GEOMETRY = GeometrySettings(rotation_angle_deg=2.0)
NAMING = FrameNamingScheme(cube_digits=3, wavelength_decimals=0)


class MeasuredAreaReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        source = root / "source"
        source.mkdir()
        records = []
        for wavelength in WAVELENGTHS_NM:
            image = np.random.default_rng(int(wavelength)).integers(1, 4096, size=(H, W), dtype=np.uint16)
            path = source / f"cube0_wl{wavelength:.0f}.tif"
            tifffile.imwrite(str(path), image)
            records.append(ImageRecord(key=ImageKey(wavelength_nm=wavelength, spectral_cube_index=0), path=path))
        cls.processed = spatial_output_shape((H, W), GEOMETRY)
        ph, pw = cls.processed
        frame = (-5, -3, pw + 9, ph + 7)  # pads 5 / 3 px before the image and 4 / 4 px after it
        cls.destination = ome_zarr_export.export_ome_zarr_dataset(
            ImageDataset(folder=source, records=records), root / "padded.ome.zarr", chunk_shape=CHUNK, frame=frame,
            compression_enabled=True, preprocessing=GEOMETRY,
        )
        cls.dataset = load_ome_zarr_dataset(cls.destination)
        cls.grid = PixelGrid(5, 3, pw, ph, pw + 9, ph + 7)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        plane_reader.ome_zarr_pixel_grid.cache_clear()

    def _stored_window(self, record) -> np.ndarray:
        """The stored plane cut to the window, NaN where the export's valid mask says nothing was measured: what the readers must give."""
        array = plane_reader._ome_zarr_array_cached(str(self.destination))
        fi, wi = (int(p) for p in record.path.name.split(".")[:2])
        g = self.grid
        window = np.asarray(array[fi, wi], dtype=np.float32)[g.y : g.y + g.height, g.x : g.x + g.width]
        mask = plane_reader._ome_zarr_valid_mask_cached(str(self.destination))
        self.assertIsNotNone(mask, "a rotated export records which pixels were measured")
        self.assertEqual(mask.shape, g.shape)
        self.assertFalse(mask.all(), "the rotation leaves unmeasured corners inside the window")
        window = window.copy()
        window[~mask] = np.nan
        return window

    def test_the_app_reads_the_window_not_the_padding(self) -> None:
        self.assertEqual(plane_reader.ome_zarr_pixel_grid(str(self.destination)), self.grid)
        self.assertEqual(dataset_pixel_grid(self.dataset), self.grid)
        self.assertEqual(tuple(load_image_shape(str(self.dataset.records[0].path))), self.processed)

    def test_whole_reads_are_the_stored_window(self) -> None:
        for record in self.dataset.records:
            expected = self._stored_window(record)
            fast = plane_reader.load_image_array_uncached(str(record.path))
            np.testing.assert_array_equal(fast, expected)
            with mock.patch.object(plane_reader, "_fast_read_zarr_plane", return_value=None):  # the zarr fallback
                slow = plane_reader.load_image_array_uncached(str(record.path))
            np.testing.assert_array_equal(slow, expected)

    def test_region_and_partial_reads_are_the_same_pixels(self) -> None:
        record = self.dataset.records[1]
        plane = self._stored_window(record)
        region = dataset_load_plane_roi(self.dataset, 0, record.key.wavelength_nm, 7, 30, 9, 41, record=record)
        np.testing.assert_array_equal(region, plane[7:30, 9:41])
        grid = plane_reader.ome_zarr_plane_grid(str(record.path))
        self.assertEqual((grid.height, grid.width, grid.origin_x, grid.origin_y), (*self.processed, 5, 3))
        flat = np.unique(np.random.default_rng(1).integers(0, plane.size, 300))
        plan = plane_reader.partial_read_plan(grid, flat)
        assert plan is not None
        values = plane_reader.read_plane_pixels(str(record.path), plan)
        assert values is not None
        np.testing.assert_array_equal(values, plane.reshape(-1)[flat])


class GridMoveOnLoadTests(unittest.TestCase):
    PLANE = (60, 80)
    WINDOW = PixelGrid(4, 6, 70, 50, 80, 60)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_a_session_without_a_grid_is_moved_and_its_file_kept(self) -> None:
        save_session(self.root, SessionState(rois=(AreaRoi(1, 30.0, 20.0, Circle(5.0)),)), NAMING)
        before = session_path(self.root).read_text(encoding="utf-8")
        state, _copy, move, backup = _read(self.root, self.WINDOW, None, None)
        self.assertIsNotNone(move)
        self.assertEqual(move.shift, (-4, -6))
        self.assertEqual((state.rois[0].center_x, state.rois[0].center_y), (26.0, 14.0))
        self.assertEqual(state.pixel_grid, self.WINDOW)
        assert backup is not None
        self.assertTrue(backup.name.startswith(BEFORE_GRID_MOVE_PREFIX))
        self.assertEqual(backup.read_text(encoding="utf-8"), before)
        self.assertEqual(session_path(self.root).read_text(encoding="utf-8"), before)  # the load writes nothing over the file

    def test_a_session_on_the_grid_is_not_moved_or_copied(self) -> None:
        save_session(self.root, SessionState(rois=(AreaRoi(1, 30.0, 20.0, Circle(5.0)),), pixel_grid=self.WINDOW), NAMING)
        state, _copy, move, backup = _read(self.root, self.WINDOW, None, None)
        self.assertIsNone(move)
        self.assertIsNone(backup)
        self.assertEqual(state.rois[0].center_x, 30.0)
        self.assertEqual([p.name for p in session_dir(self.root).iterdir() if p.name.startswith(BEFORE_GRID_MOVE_PREFIX)], [])

    def test_a_session_of_another_plane_size_fails_before_anything_is_copied(self) -> None:
        save_session(self.root, SessionState(pixel_grid=PixelGrid.whole((10, 10))), NAMING)
        with self.assertRaises(ValueError):
            _read(self.root, self.WINDOW, None, None)
        self.assertEqual([p.name for p in session_dir(self.root).iterdir() if p.name.startswith(BEFORE_GRID_MOVE_PREFIX)], [])


if __name__ == "__main__":
    unittest.main()

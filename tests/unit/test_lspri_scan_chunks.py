"""Fast reads of scan.h5's per-cube arrays (`analysis/scan_chunks.py`) give exactly what h5py gives.

Pinned: the same bytes as ``dataset.astype(dtype)[rows]`` for float32 -> float64 (NaN included) and for the uint32 counts, on any slice; a cube never
written gets the fill value; a chunk HDF5 stored with its filters skipped, and a dataset in another layout, are read by h5py itself; the result does
not depend on the number of threads. h5py + temp files, no Qt."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    import h5py

    from lspr_imaging_app.analysis import scan_chunks
    from lspr_imaging_app.analysis.scan_chunks import read_rows
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

N_CUBE, N_ROI, N_WL = 9, 7, 5
SHAPE = (N_CUBE, N_ROI, N_WL, 2)
COMPRESSION = {"compression": "gzip", "compression_opts": 1, "shuffle": True}  # as scan_store._COMPRESSION
NEVER_WRITTEN = 6


class ReadRowsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "scan.h5"
        rng = np.random.default_rng(11)
        mean = rng.normal(1000.0, 50.0, size=SHAPE).astype(np.float32)
        mean[1, 2, :, 1] = np.nan  # a ring without pixels
        counts = rng.integers(0, 4_000_000_000, size=SHAPE, dtype=np.uint32)
        with h5py.File(self.path, "w") as f:
            chunks = (1, *SHAPE[1:])
            fm = f.create_dataset("mean", shape=SHAPE, dtype=np.float32, chunks=chunks, fillvalue=np.nan, **COMPRESSION)
            fc = f.create_dataset("count", shape=SHAPE, dtype=np.uint32, chunks=chunks, fillvalue=0, **COMPRESSION)
            for k in range(N_CUBE):
                if k != NEVER_WRITTEN:
                    fm[k], fc[k] = mean[k], counts[k]
            f.create_dataset("plain", data=mean)  # not chunked: h5py reads it
            f.create_dataset("by_roi", data=mean, chunks=(N_CUBE, 1, N_WL, 2), **COMPRESSION)  # another chunk shape: h5py reads it
            skipped = f.create_dataset("skipped", shape=SHAPE, dtype=np.float32, chunks=chunks, **COMPRESSION)
            skipped[:] = mean
            skipped.id.write_direct_chunk((3, 0, 0, 0), mean[3].tobytes(), filter_mask=0b11)  # stored with both filters skipped
        self.f = h5py.File(self.path, "r")

    def tearDown(self) -> None:
        self.f.close()
        self._tmp.cleanup()

    def assert_as_h5py(self, name: str, rows: slice, dtype=None) -> np.ndarray:
        d = self.f[name]
        want = d.astype(dtype)[rows] if dtype is not None else d[rows]
        got = read_rows(d, rows, dtype)
        self.assertEqual(got.dtype, want.dtype, name)
        self.assertEqual(got.shape, want.shape, name)
        self.assertEqual(got.tobytes(), want.tobytes(), f"{name} {rows}")
        return got

    def test_the_same_bytes_as_h5py_on_any_slice(self) -> None:
        for rows in (slice(None), slice(0, 1), slice(2, 7), slice(5, None), slice(8, 30), slice(4, 4)):
            self.assert_as_h5py("mean", rows, np.float64)
            self.assert_as_h5py("mean", rows)
            self.assert_as_h5py("count", rows)

    def test_a_cube_never_written_gets_the_fill_value(self) -> None:
        self.assertIsNone(self.f["mean"].id.get_chunk_info_by_coord((NEVER_WRITTEN, 0, 0, 0)).byte_offset)  # really no chunk
        self.assertTrue(np.isnan(self.assert_as_h5py("mean", slice(None), np.float64)[NEVER_WRITTEN]).all())
        self.assertFalse(self.assert_as_h5py("count", slice(None))[NEVER_WRITTEN].any())

    def test_other_layouts_and_a_chunk_with_skipped_filters_are_read_by_h5py(self) -> None:
        self.assertTrue(scan_chunks._decodable(self.f["mean"]))
        self.assertFalse(scan_chunks._decodable(self.f["plain"]))
        self.assertFalse(scan_chunks._decodable(self.f["by_roi"]))
        self.assert_as_h5py("plain", slice(1, 8), np.float64)
        self.assert_as_h5py("by_roi", slice(1, 8), np.float64)
        self.assertNotEqual(self.f["skipped"].id.read_direct_chunk((3, 0, 0, 0))[0], 0)
        self.assert_as_h5py("skipped", slice(None), np.float64)

    def test_the_result_does_not_depend_on_the_thread_count(self) -> None:
        results = []
        for threads in (1, 2, 4):
            with mock.patch.object(scan_chunks, "get_runtime") as runtime:
                runtime.return_value.pool_threads.return_value = threads
                results.append(read_rows(self.f["mean"], slice(None), np.float64).tobytes())
        self.assertEqual(len(set(results)), 1)


if __name__ == "__main__":
    unittest.main()

"""The display's view of a scan (`analysis/display_scan.py`) and the scan file's one-opening-at-a-time lock (`scan_store.scan_file_access`).

Pinned: the view read from the file block by block is the view of the whole scan read at once (same numbers, rows, pairing and key), with or
without a reference ROI link; the per-cube spread and pixel counts are the whole scan's; a cube rewritten after the view was built is refused
(`ScanFileChanged`), never shown against the old means; the build reports progress, stage times and can be cancelled; a writer waits while
another thread has the file open. h5py + temp files, no Qt."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import display_scan, scan_store
    from lspr_imaging_app.analysis.display_scan import build_display_scan, display_scan_of
    from lspr_imaging_app.analysis.scan_arrays import new_arrays
    from lspr_imaging_app.analysis.scan_fingerprint import cell_hashes
    from lspr_imaging_app.domain.roi_model import AreaRoi
    from lspr_imaging_app.domain.roi_shapes import Circle
    from lspr_imaging_app.progress import Cancelled
    from tests.unit.test_lspri_analysis_scan_store import _App
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

N_CUBES = 4


def _roi(roi_id: int, role: str = "sample", links: tuple[int, ...] = ()) -> AreaRoi:
    return AreaRoi(area_roi_id=roi_id, center_x=10.0 * roi_id, center_y=20.0, shape=Circle(6.0), role=role, reference_roi_ids=links)


LINKED = (_roi(1, links=(3,)), _roi(2), _roi(3, role="reference"))  # ROI 1 measured against reference ROI 3; ROI 2 keeps its ring


class _Case(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "scan.h5"
        self.plan = _App(cubes=N_CUBES).plan()
        self.store = scan_store.ScanStore(self.path)
        self.store.prepare(self.plan)
        arrays = new_arrays(self.plan)
        rng = np.random.default_rng(7)
        arrays.values["mean"][:] = rng.uniform(800.0, 1200.0, size=arrays.values["mean"].shape)
        arrays.std[:] = rng.uniform(5.0, 30.0, size=arrays.std.shape)
        arrays.n_valid[:] = rng.integers(50, 120, size=arrays.n_valid.shape)
        arrays.n_nominal[:] = 130
        arrays.n_masked[:] = 0
        arrays.n_masked[1, 0, :, 1] = 4  # a mask touched ROI 1's ring on cube 1
        arrays.n_valid[2, 1, 0, 0] = 0  # ROI 2 lost every sample pixel on cube 2 at the first wavelength
        self.hashes = cell_hashes(self.plan)
        for p in range(N_CUBES - 1):  # the last cube is never scanned
            arrays.done[p] = True
            self.store.write_cube(self.plan, arrays.cube(p), self.hashes[p])
        self.arrays = arrays

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def from_file(self, rois=(), **kw):
        return build_display_scan(scan_store.read_scan_header(self.path), rois, **kw)

    def at_once(self, rois=()):
        return display_scan_of(scan_store.read_scan(self.path), rois)


class BlockByBlockTests(_Case):
    def assert_same_view(self, rois) -> None:
        with mock.patch.object(display_scan, "BLOCK_CELLS", 1):  # one cube per block: every seam between blocks is crossed
            got = self.from_file(rois)
        want = self.at_once(rois)
        self.assertEqual(got.roi_ids, want.roi_ids)
        self.assertEqual(got.cube_indices, want.cube_indices)
        self.assertEqual(got.wavelength_nm, want.wavelength_nm)
        self.assertEqual(got.method, want.method)
        for name in ("mean", "has_pixels", "sample_pixels", "mask_touched", "cell_hash"):
            a, b = getattr(got, name), getattr(want, name)
            self.assertEqual(a.dtype, b.dtype, name)
            self.assertEqual(a.tobytes(), b.tobytes(), name)  # bit for bit, NaN included
        np.testing.assert_array_equal(got.file.cell_hash, want.file.cell_hash)
        np.testing.assert_array_equal(got.layout_id, want.layout_id)
        self.assertEqual(got.content_key, want.content_key)
        self.assertEqual((got.sources, got.problems), (want.sources, want.problems))
        for row in range(N_CUBES):
            a, b = got.cube_detail(row), want.cube_detail(row)
            self.assertEqual(a.std.tobytes(), b.std.tobytes(), row)
            self.assertEqual(a.n_valid.tobytes(), b.n_valid.tobytes(), row)

    def test_every_roi_its_own_sample(self) -> None:
        self.assert_same_view(())

    def test_with_a_reference_roi_link(self) -> None:
        self.assert_same_view(LINKED)
        view = self.from_file(LINKED)
        self.assertEqual(view.roi_ids, (1, 2))  # the reference ROI has no row
        np.testing.assert_array_equal(view.mean[:3, 0, :, 1], self.arrays.values["mean"][:3, 2, :, 0].astype(np.float32))  # ROI 1 against ROI 3's region

    def test_the_view_holds_what_the_display_reads(self) -> None:
        view = self.from_file()
        self.assertTrue(view.mask_touched[1, 0].all())
        self.assertFalse(view.mask_touched[[0, 2]].any())
        self.assertFalse(view.has_pixels[2, 1, 0])  # no sample pixels: no point
        self.assertEqual(int(view.sample_pixels[2, 1, 0]), 0)
        self.assertEqual(list(view.computed().all(axis=1)), [True, True, True, False])
        self.assertEqual(view.mean.dtype, np.float64)


class BuildTests(_Case):
    def test_progress_ends_at_one_and_the_stages_are_timed(self) -> None:
        seen: list[float] = []
        stages: dict[str, float] = {}
        with mock.patch.object(display_scan, "BLOCK_CELLS", 1):
            self.from_file(progress=lambda f, _msg: seen.append(f), stages=stages)
        self.assertEqual(len(seen), N_CUBES)
        self.assertEqual(seen, sorted(seen))
        self.assertAlmostEqual(seen[-1], 1.0)
        self.assertEqual(set(stages), {"read_ms", "pair_ms", "wait_ms", "threads"})

    def test_the_view_is_the_same_at_any_thread_count(self) -> None:
        rois = (_roi(1, links=(2, 3)), _roi(2, role="reference"), _roi(3, role="reference"))  # ROI 1 against two pooled references
        views = []
        for threads in (1, 3, None):  # None: `lspr_core.perf` chooses
            with mock.patch.object(display_scan, "BLOCK_CELLS", 1):  # one cube per block: several blocks in flight at once
                views.append(self.from_file(rois, threads=threads))
        first = views[0]
        for view in views[1:]:
            self.assertEqual(view.roi_ids, first.roi_ids)
            for name in ("mean", "has_pixels", "sample_pixels", "mask_touched", "cell_hash"):
                self.assertEqual(getattr(view, name).tobytes(), getattr(first, name).tobytes(), name)
            self.assertEqual(view.file.cell_hash.tobytes(), first.file.cell_hash.tobytes())
            self.assertEqual((view.sources, view.problems, view.content_key), (first.sources, first.problems, first.content_key))

    def test_an_error_while_pairing_a_block_reaches_the_caller(self) -> None:
        def fail(*_a, **_k):
            raise RuntimeError("pairing failed")

        with mock.patch.object(display_scan, "BLOCK_CELLS", 1), mock.patch.object(display_scan, "apply_pairing", fail):
            with self.assertRaises(RuntimeError):
                self.from_file(LINKED, threads=2)

    def test_it_can_be_cancelled(self) -> None:
        with self.assertRaises(Cancelled):
            self.from_file(cancelled=lambda: True)

    def test_the_key_follows_the_pairing_and_the_files_numbers(self) -> None:
        own, linked = self.from_file().content_key, self.from_file(LINKED).content_key
        self.assertNotEqual(own, linked)
        self.assertEqual(own, self.from_file().content_key)  # read again: the same
        self.store.write_cube(self.plan, self.arrays.cube(3), self.hashes[3])  # the last cube is scanned
        self.assertNotEqual(own, self.from_file().content_key)


class CubeDetailTests(_Case):
    def test_a_cube_written_after_the_view_was_built_is_refused(self) -> None:
        view = self.from_file()
        self.arrays.std[0] += 1.0
        self.store.write_cube(self.plan, self.arrays.cube(0), self.hashes[0] ^ np.uint64(1))  # a scan rewrote cube 0 with other inputs
        with self.assertRaises(scan_store.ScanFileChanged):
            view.cube_detail(0)
        view.cube_detail(1)  # the other cubes still match the view

    def test_a_cube_never_scanned_has_no_pixels(self) -> None:
        detail = self.from_file().cube_detail(N_CUBES - 1)
        self.assertFalse(detail.n_valid.any())


class FileLockTests(_Case):
    def test_a_writer_waits_while_another_thread_has_the_file_open(self) -> None:
        """h5py cannot open a file for writing while it is open for reading in the same process ("already open for read-only")."""
        errors: list[BaseException] = []

        def write() -> None:
            try:
                self.store.write_cube(self.plan, self.arrays.cube(3), self.hashes[3])
            except BaseException as exc:  # noqa: BLE001 - reported by the test
                errors.append(exc)

        with scan_store._open(self.path, "r"):
            writer = threading.Thread(target=write)
            writer.start()
            writer.join(0.3)
            self.assertTrue(writer.is_alive(), "the writer did not wait for the reader")
        writer.join(30.0)
        self.assertFalse(writer.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(scan_store.read_scan(self.path).computed()[3].all())

    def test_the_lock_is_reentrant(self) -> None:
        with scan_store.scan_file_access(self.path), scan_store.scan_file_access(self.path.parent / "." / self.path.name):
            scan_store.read_scan_header(self.path)  # opening again inside the held lock does not deadlock


if __name__ == "__main__":
    unittest.main()

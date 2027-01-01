"""Pure-logic tests for the scan result file (`analysis/scan_store.py`) and the cell hash (`analysis/scan_fingerprint.py`).

h5py and temporary files, no Qt, no images: the plans come from plain-callable fakes and the arrays are filled with known numbers.
Decisions being pinned: plan doc `apps/LSPRi/eva/docs/analysis_redesign_plan_2026-10-19.md`, sections 15 and 18.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import scan_store
    from lspr_imaging_app.analysis.scan_arrays import new_arrays
    from lspr_imaging_app.analysis.scan_fingerprint import SCAN_ALGORITHM_VERSION, cell_hashes, recipe_json, recipe_of
    from lspr_imaging_app.analysis.scan_jobs import MaskRef, ScanSource, build_scan_plan, subset_plan
    from lspr_imaging_app.image_tools.background.model import BackgroundSettings
    from lspr_imaging_app.image_tools.geometry.model import GeometrySettings
    from lspr_imaging_app.domain.roi_model import AreaRoi, AreaRoiDetectionSettings
    from lspr_imaging_app.domain.roi_shapes import Border, Circle
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import h5py  # noqa: E402
import numpy as np  # noqa: E402

H, W = 40, 60
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
WAVELENGTHS = (0.0, 500.0, 510.0, 520.0)


class _App:
    """A small fake app whose every input can be changed, to see which changes the cell hash reacts to."""

    def __init__(self, cubes=4, shift=0.0, ids=(1, 2, 3)):
        self.cubes = cubes
        self.shift = shift
        self.ids = ids
        self.affines: dict = {}
        self.masks: dict = {}
        self.names: dict = {}
        self.folder = "/data/run1"
        self.background = BackgroundSettings(flatten_background_enabled=True, flatten_background_sigma_px=10.0)
        self.detection = AreaRoiDetectionSettings()

    def source(self) -> ScanSource:
        rois = [AreaRoi(i, 12.0 + 15.0 * k + self.shift, 14.0, Circle(8.0), border=Border.from_ring_diameters(8.0, 11.0, 16.0))
                for k, i in enumerate(self.ids)]
        return ScanSource(
            cube_indices=lambda: tuple(range(self.cubes)),
            wavelengths_for_cube=lambda c: WAVELENGTHS,
            is_spectral=lambda c, w: w != 0.0,
            record_path=lambda c, w: f"{self.folder}/{self.names.get((c, w), f'c{c}_w{int(w)}.tif')}",
            rois=lambda: rois, rois_at=lambda c: rois, has_timeline=lambda: False,
            chromatic_affine=lambda c, w: self.affines.get((c, w), IDENTITY),
            chromatic_affine_between=lambda a, b: IDENTITY,
            resolve_mask=lambda c, w: MaskRef((c, w), "individual", lambda a=self.masks[(c, w)]: a) if (c, w) in self.masks else None,
            geometry=lambda: GeometrySettings(), background=lambda: self.background, detection=lambda: self.detection,
            default_border=lambda: Border.from_ring_diameters(10.0, 11.0, 16.0),
            frame_times_ms=lambda: {(c, w): 1_700_000_000_000 + 1000 * c + int(w) for c in range(self.cubes) for w in WAVELENGTHS},
        )

    def plan(self, **kwargs):
        return build_scan_plan(self.source(), **kwargs)


def _filled(plan, base=1.0):
    """ScanArrays for the whole plan, every cube filled with recognisable numbers."""
    arrays = new_arrays(plan)
    for p in range(len(plan.jobs)):
        arrays.values["mean"][p] = base + p
        arrays.std[p] = 0.5 * (base + p)
        arrays.n_valid[p] = 100 + p
        arrays.n_nominal[p] = 120 + p
        arrays.n_masked[p] = 3 * p
        arrays.done[p] = True
    return arrays


class _TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.path = self.dir / "analysis" / scan_store.FILE_NAME

    def tearDown(self) -> None:
        self._tmp.cleanup()


class FileContentTests(_TempDirCase):
    def test_a_new_file_has_the_standard_identity_axes_and_nothing_computed(self) -> None:
        plan = _App().plan()
        stored = scan_store.ScanStore(self.path).prepare(plan, dataset_label="run1")
        self.assertTrue(np.all(stored == 0))
        self.assertFalse(list(self.path.parent.glob("*.tmp")))  # created under a temporary name, then renamed
        with h5py.File(self.path, "r") as f:
            for key in ("schema_name", "schema_version", "schema_major", "schema_minor", "format_name", "format_version", "app_name",
                        "app_version", "created_by", "created_at_utc", "started_at_utc"):
                self.assertIn(key, f.attrs, key)
            self.assertEqual(f.attrs["schema_name"], "lspri_scan")
            self.assertEqual(f.attrs["dataset"], "run1")
            self.assertEqual(f["processed/scan/value/mean"].shape, (4, 3, 3, 2))
            self.assertEqual(f["processed/scan/value/mean"].chunks, (1, 3, 3, 2))  # one cube per chunk
            self.assertEqual(list(f["axes/cube_index"][()]), [0, 1, 2, 3])
            self.assertEqual(list(f["axes/roi_id"][()]), [1, 2, 3])
            self.assertEqual(list(f["axes/wavelength_nm"][()]), [500.0, 510.0, 520.0])
            self.assertEqual([s.decode() if isinstance(s, bytes) else s for s in f["axes/side"][()]], ["sample", "reference"])
            ds = f["processed/scan/std"]
            self.assertEqual([ds.dims[i].label for i in range(4)], ["cube", "roi", "wavelength", "side"])  # xarray reads these
            self.assertEqual(ds.dims[0][0].name, "/axes/cube_index")
            self.assertEqual(list(f["metadata/recipes"]), ["1"])
            self.assertEqual(list(f["metadata/roi_layouts"]), ["1"])

    def test_values_come_back_exactly_with_axes_times_and_readable_metadata(self) -> None:
        plan = _App().plan()
        store = scan_store.ScanStore(self.path)
        store.prepare(plan)
        arrays = _filled(plan)
        hashes = cell_hashes(plan)
        for p in range(len(plan.jobs)):
            store.write_cube(plan, arrays.cube(p), hashes[p])
        back = scan_store.read_scan(self.path)
        self.assertTrue(np.array_equal(back.values["mean"], arrays.values["mean"]))
        self.assertTrue(np.array_equal(back.std, arrays.std))
        self.assertTrue(np.array_equal(back.n_valid, arrays.n_valid))
        self.assertEqual(back.n_valid.dtype, np.uint32)
        self.assertTrue(np.array_equal(back.n_masked, arrays.n_masked))  # the link between a mask and a ROI survives the file
        self.assertEqual(back.n_masked.dtype, np.uint32)
        self.assertTrue(np.array_equal(back.cell_hash, hashes))
        self.assertTrue(back.computed().all())
        self.assertEqual(back.acquired_at_unix_ms[2, 0], 1_700_000_000_000 + 2000 + 500)
        self.assertTrue(np.all(back.recipe_id == 1) and np.all(back.layout_id == 1))
        self.assertIn('"algorithm_version": %d' % SCAN_ALGORITHM_VERSION, back.recipes[1])
        self.assertIn('"roi_id": 2', back.layouts[1])

    def test_a_partial_run_leaves_the_other_cubes_never_computed(self) -> None:
        plan = _App().plan()
        store = scan_store.ScanStore(self.path)
        store.prepare(plan)
        part = subset_plan(plan, [3, 1])
        arrays = _filled(part)
        hashes = cell_hashes(plan)
        for p, cube in enumerate(part.cube_indices):
            store.write_cube(part, arrays.cube(p), hashes[cube])
        back = scan_store.read_scan(self.path)
        self.assertEqual(list(back.computed().any(axis=1)), [False, True, False, True])
        self.assertTrue(np.all(back.values["mean"][3] == 1.0))  # the first cube of the partial run was cube 3
        self.assertTrue(np.all(back.values["mean"][1] == 2.0))
        self.assertTrue(np.all(np.isnan(back.values["mean"][0])))

    def test_stale_cube_positions(self) -> None:
        stored = np.array([[1, 2], [3, 4], [0, 0]], dtype=np.uint64)
        current = np.array([[1, 2], [3, 9], [5, 6]], dtype=np.uint64)
        self.assertEqual(scan_store.stale_cube_positions(stored, current), [1, 2])
        self.assertEqual(scan_store.stale_cube_positions(stored[:2], current), [0, 1, 2])  # shapes differ: everything


class CheckSkipsCubesOfAnotherRecipe(_TempDirCase):
    """The staleness check hashes only the cubes that hold a cell made with the current recipe (`scan_store.cubes_to_hash`); the answer is the
    full comparison's (2027-01-01: every cube of the LbL session had an older recipe, and hashing them all cost ~30 s)."""

    def test_the_answer_is_the_full_comparisons_and_only_cubes_with_the_current_recipe_are_hashed(self) -> None:
        from lspr_imaging_app.analysis.display_scan import build_display_scan
        from lspr_imaging_app.analysis.scan_fingerprint import recipe_digest

        app = _App()
        old_plan = app.plan()
        store = scan_store.ScanStore(self.path)
        store.prepare(old_plan)
        old_hashes, old_arrays = cell_hashes(old_plan), _filled(old_plan)
        for p in range(len(old_plan.jobs)):
            store.write_cube(old_plan, old_arrays.cube(p), old_hashes[p])
        app.background = replace(app.background, flatten_background_sigma_px=12.0)  # a new recipe
        plan = app.plan()
        hashes = cell_hashes(plan)
        store = scan_store.ScanStore(self.path)
        store.prepare(plan)
        part = subset_plan(plan, [1, 3])  # cubes 1 and 3 scanned again; cube 3's second ROI from other inputs
        arrays = _filled(part)
        for p, cube in enumerate(part.cube_indices):
            stamps = hashes[cube].copy()
            if cube == 3:
                stamps[1] ^= np.uint64(1)
            store.write_cube(part, arrays.cube(p), stamps)

        header = scan_store.read_scan_header(self.path)
        self.assertEqual(header.recipe_digests[2], recipe_digest(recipe_of(plan.settings)).hex())
        self.assertEqual(build_display_scan(header, ()).file.recipe_digests, header.recipe_digests)  # the header the app checks after pairing
        cubes = scan_store.cubes_to_hash(header.cube_indices, scan_store.recipes_in_rows(header.recipe_id), header.recipe_digests, plan)
        self.assertEqual(cubes, [1, 3])
        quick = scan_store.compare_staleness(header, plan, cell_hashes(plan, cubes=cubes), hashed=cubes)
        full = scan_store.compare_staleness(header, plan, hashes)
        self.assertEqual(quick[:2], full[:2])
        self.assertEqual(quick[0], frozenset({0, 2, 3}))
        np.testing.assert_array_equal(quick[2].cells, full[2].cells)
        self.assertEqual(int(quick[2].cells.sum()), 2 * 3 + 1)

    def test_a_recipe_without_its_digest_is_hashed_and_recipe_ids_are_summarised_per_cube(self) -> None:
        plan = _App().plan()
        ids = np.array([[1, 1, 1], [2, 0, 2], [0, 0, 0], [3, 1, 0]], dtype=np.int32)
        present = scan_store.recipes_in_rows(ids)
        self.assertEqual(present.tolist(), [[False, True, False, False], [True, False, True, False], [True, False, False, False], [True, True, False, True]])
        self.assertIsNone(scan_store.recipes_in_rows(np.array([[-1]], dtype=np.int32)))
        digests = {1: "00" * 16, 2: "11" * 16}  # neither is the current recipe; recipe 3 has no digest
        self.assertEqual(scan_store.cubes_to_hash((0, 1, 2, 3), present, digests, plan), [3])
        self.assertIsNone(scan_store.cubes_to_hash((0, 1, 2, 3), None, digests, plan))


class ReadersRefuseWhatTheyDoNotKnow(_TempDirCase):
    def _file(self, **attrs) -> None:
        plan = _App().plan()
        scan_store.ScanStore(self.path).prepare(plan)
        with h5py.File(self.path, "r+") as f:
            for key, value in attrs.items():
                f.attrs[key] = value

    def test_unknown_schema_name_is_rejected(self) -> None:
        self._file(schema_name="something_else")
        with self.assertRaises(scan_store.ScanFileError):
            scan_store.read_scan(self.path)

    def test_a_newer_major_version_is_rejected_and_a_newer_minor_is_read(self) -> None:
        self._file(schema_major=2, schema_version="2.0")
        with self.assertRaises(scan_store.ScanFileError):
            scan_store.read_scan(self.path)
        self._file(schema_major=1, schema_minor=7, schema_version="1.7")
        self.assertEqual(scan_store.read_scan(self.path).cube_indices, (0, 1, 2, 3))

    def test_a_missing_or_damaged_file_is_a_scan_file_error(self) -> None:
        with self.assertRaises(scan_store.ScanFileError):
            scan_store.read_scan(self.dir / "nothing.h5")
        (self.dir / "junk.h5").write_bytes(b"not hdf5 at all")
        with self.assertRaises(scan_store.ScanFileError):
            scan_store.read_scan(self.dir / "junk.h5")


class WritingIsCrashSafe(_TempDirCase):
    def test_a_failure_in_the_middle_of_a_cube_leaves_it_never_computed_not_stale_hashed(self) -> None:
        plan = _App().plan()
        store = scan_store.ScanStore(self.path)
        store.prepare(plan)
        arrays = _filled(plan)
        hashes = cell_hashes(plan)
        store.write_cube(plan, arrays.cube(1), hashes[1])
        self.assertTrue(scan_store.read_scan(self.path).computed()[1].all())
        broken = _filled(plan, base=50.0)
        broken.n_nominal = broken.n_nominal[:, :2]  # the last write of the cube's data fails: 2 ROI rows instead of 3 (cannot broadcast)
        with self.assertRaises(Exception):
            store.write_cube(plan, broken.cube(1), hashes[1])
        back = scan_store.read_scan(self.path)
        self.assertFalse(back.computed()[1].any())  # the old hash was removed first: half-new values can never count as current
        self.assertTrue(back.computed()[[0, 2, 3]].sum() == 0)

    def test_the_hash_is_written_last(self) -> None:
        plan = _App().plan()
        store = scan_store.ScanStore(self.path)
        store.prepare(plan)
        arrays = _filled(plan)
        seen = {}
        original = h5py.File.flush

        def spy(self_):
            if "state/cell_hash" in self_ and "processed/scan/std" in self_:
                seen.setdefault("hash_at_flush", []).append(bool(self_["state/cell_hash"][0].any()))
                seen.setdefault("std_at_flush", []).append(bool(np.any(~np.isnan(self_["processed/scan/std"][0]))))
            return original(self_)

        h5py.File.flush = spy
        try:
            store.write_cube(plan, arrays.cube(0), cell_hashes(plan)[0])
        finally:
            h5py.File.flush = original
        # flush 1: hash cleared; flush 2: values written, hash still 0; flush 3: hash set
        self.assertEqual(seen["hash_at_flush"][:2], [False, False])
        self.assertEqual(seen["std_at_flush"][1], True)
        self.assertTrue(scan_store.read_scan(self.path).computed()[0].all())


class ReuseAndReplace(_TempDirCase):
    def test_a_compatible_file_is_reused_and_recipes_are_not_duplicated(self) -> None:
        app = _App()
        plan = app.plan()
        store = scan_store.ScanStore(self.path)
        store.prepare(plan)
        store.write_cube(plan, _filled(plan).cube(2), cell_hashes(plan)[2])
        again = scan_store.ScanStore(self.path).prepare(plan)
        self.assertTrue(np.array_equal(again[2], cell_hashes(plan)[2]))
        self.assertTrue(np.all(again[[0, 1, 3]] == 0))
        with h5py.File(self.path, "r") as f:
            self.assertEqual(list(f["metadata/recipes"]), ["1"])
            self.assertEqual(list(f["metadata/roi_layouts"]), ["1"])
        app.background = replace(app.background, flatten_background_sigma_px=24.0)
        changed = app.plan()
        scan_store.ScanStore(self.path).prepare(changed)
        with h5py.File(self.path, "r") as f:
            self.assertEqual(sorted(f["metadata/recipes"]), ["1", "2"])
            self.assertIn('"flatten_background_sigma_px": 24.0', f["metadata/recipes/2"].asstr()[()])
            self.assertIn('"flatten_background_sigma_px": 10.0', f["metadata/recipes/1"].asstr()[()])  # the old one stays readable

    def test_a_file_for_other_rois_is_kept_as_previous_and_a_new_one_is_made(self) -> None:
        plan = _App().plan()
        store = scan_store.ScanStore(self.path)
        store.prepare(plan)
        store.write_cube(plan, _filled(plan).cube(0), cell_hashes(plan)[0])
        other = _App(ids=(1, 2, 3, 4)).plan()
        stored = scan_store.ScanStore(self.path).prepare(other)
        self.assertTrue(np.all(stored == 0))
        backup = self.path.with_name(scan_store.BACKUP_NAME)
        self.assertTrue(backup.exists())
        self.assertTrue(scan_store.read_scan(backup).computed()[0].all())  # nothing was lost
        self.assertEqual(scan_store.read_scan(self.path).roi_ids, (1, 2, 3, 4))

    def test_a_schema_1_0_file_without_mask_counts_is_kept_as_previous_and_replaced(self) -> None:
        plan = _App().plan()
        store = scan_store.ScanStore(self.path)
        store.prepare(plan)
        store.write_cube(plan, _filled(plan).cube(0), cell_hashes(plan)[0])
        with h5py.File(self.path, "r+") as f:  # make it look like a file from before n_masked existed
            del f["processed/scan/n_masked"]
            f.attrs["schema_version"], f.attrs["schema_minor"] = "1.0", 0
        with self.assertRaises(scan_store.ScanFileError) as caught:
            scan_store.read_scan(self.path)
        self.assertIn("scan again", str(caught.exception))
        stored = scan_store.ScanStore(self.path).prepare(plan)
        self.assertTrue(np.all(stored == 0))  # every cell has to be computed again
        self.assertTrue(self.path.with_name(scan_store.BACKUP_NAME).exists())
        self.assertEqual(scan_store.read_scan(self.path).n_masked.shape, (4, 3, 3, 2))

    def test_a_file_that_is_not_ours_is_moved_aside_not_overwritten(self) -> None:
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"precious")
        scan_store.ScanStore(self.path).prepare(_App().plan())
        self.assertEqual(self.path.with_name(scan_store.BACKUP_NAME).read_bytes(), b"precious")
        self.assertEqual(scan_store.read_scan(self.path).cube_indices, (0, 1, 2, 3))


class FileLayoutTests(_TempDirCase):
    """Schema 1.2 (2026-12-24, `docs/scan_file_compression_2026-12-23.md`): float32 mean / std, the per-cube arrays shuffled + gzip 1, free space
    persisted so rewritten chunks do not make the file grow; a file of an older layout (plain float64 of 1.1, gzip of before 2026-10-28) is
    converted once."""

    OLD_LAYOUTS = {
        "plain float64 (1.1)": {},
        "gzip 4 float64 (before 2026-10-28)": {"compression": "gzip", "compression_opts": 4, "shuffle": True},
    }

    def _old_file(self, plan, compression):
        """A scan file as an earlier version wrote it: float64, ``compression`` on the per-cube arrays, no persisted free space, schema 1.1."""
        store = scan_store.ScanStore(self.path)
        with mock.patch.multiple(scan_store, STORED_FLOAT=np.dtype(np.float64), _COMPRESSION=compression, _FILE_SPACE={},
                                 SCHEMA_VERSION="1.1", SCHEMA_MINOR=1):
            store.prepare(plan, dataset_label="old")
        arrays = _filled(plan, base=7.0)
        arrays.values["mean"][:] += np.random.default_rng(3).random(arrays.values["mean"].shape)  # numbers float32 cannot hold exactly
        hashes = cell_hashes(plan)
        for p in range(len(plan.jobs) - 1):  # the last cube stays "never computed"
            store.write_cube(plan, arrays.cube(p), hashes[p])
        return store, arrays, hashes

    def _current_layout(self) -> bool:
        with h5py.File(self.path, "r") as f:
            return scan_store._in_current_layout(f)

    def test_a_new_file_is_float32_shuffled_gzip_1_with_persisted_free_space(self) -> None:
        scan_store.ScanStore(self.path).prepare(_App().plan(), dataset_label="run1")
        with h5py.File(self.path, "r") as f:
            self.assertEqual(f.attrs["schema_version"], "1.2")
            for path in scan_store._array_paths(f):
                self.assertEqual((f[path].compression, f[path].compression_opts, f[path].shuffle), ("gzip", 1, True), path)
            self.assertEqual(f["processed/scan/value/mean"].dtype, np.float32)
            self.assertEqual(f["processed/scan/std"].dtype, np.float32)
            self.assertEqual(f["processed/scan/n_valid"].dtype, np.uint32)
            self.assertTrue(f.id.get_create_plist().get_file_space_strategy()[1])  # persisted free space
        self.assertTrue(self._current_layout())

    def test_floats_are_stored_as_float32_and_read_back_as_float64(self) -> None:
        plan = _App().plan()
        store = scan_store.ScanStore(self.path)
        store.prepare(plan)
        arrays = _filled(plan)
        rng = np.random.default_rng(1)
        arrays.values["mean"][:] = rng.normal(1000.0, 50.0, arrays.values["mean"].shape)
        arrays.std[:] = rng.normal(30.0, 1.0, arrays.std.shape)
        arrays.values["mean"][0, 0, 0, 1] = np.nan  # no value stays no value
        hashes = cell_hashes(plan)
        for p in range(len(plan.jobs)):
            store.write_cube(plan, arrays.cube(p), hashes[p])
        back = scan_store.read_scan(self.path)
        self.assertEqual(back.values["mean"].dtype, np.float64)
        self.assertEqual(back.std.dtype, np.float64)
        self.assertTrue(np.array_equal(back.values["mean"], arrays.values["mean"].astype(np.float32).astype(np.float64), equal_nan=True))
        self.assertTrue(np.array_equal(back.std, arrays.std.astype(np.float32).astype(np.float64)))
        self.assertTrue(np.isnan(back.values["mean"][0, 0, 0, 1]))
        finite = np.isfinite(arrays.values["mean"])
        rel = np.abs(back.values["mean"][finite] - arrays.values["mean"][finite]) / np.abs(arrays.values["mean"][finite])
        self.assertLessEqual(rel.max(), 2.0**-24)  # float32 rounding: half a unit in the last place

    def test_rewriting_one_roi_of_every_cube_again_and_again_does_not_keep_growing_the_file(self) -> None:
        """A rewritten compressed chunk changes size and may move; with the free-space list persisted HDF5 uses the old space again in the next
        opening. Without it every refresh added the size of the rewritten chunks (the reason compression was taken out on 2026-10-28)."""
        plan = _App(cubes=6).plan()
        store = scan_store.ScanStore(self.path)
        store.prepare(plan, dataset_label="run1")
        arrays, hashes = _filled(plan), cell_hashes(plan)
        rng = np.random.default_rng(4)
        arrays.values["mean"][:] = rng.random(arrays.values["mean"].shape)
        arrays.std[:] = rng.random(arrays.std.shape)
        for p in range(len(plan.jobs)):
            store.write_cube(plan, arrays.cube(p), hashes[p])
        sizes = [self.path.stat().st_size]
        for _ in range(6):
            arrays.values["mean"][:, 1] = rng.random(arrays.values["mean"][:, 1].shape)  # numbers that do not compress alike
            arrays.std[:, 1] = rng.random(arrays.std[:, 1].shape)
            for p in range(len(plan.jobs)):
                store.write_cells(plan, arrays.cube(p), (1,), hashes[p])
            sizes.append(self.path.stat().st_size)
        with h5py.File(self.path, "r") as f:  # what one refresh rewrites: the mean and std chunks of every cube
            rewritten = sum(f[path].id.get_chunk_info(i).size for path in scan_store._float_paths(f) for i in range(f[path].id.get_num_chunks()))
        self.assertLess(sizes[-1] - sizes[0], 2 * rewritten, sizes)  # a one-time slack, not one more `rewritten` per refresh
        self.assertLessEqual(sizes[-1], max(sizes[1:3]) + rewritten // 2, sizes)  # and it stops growing

    def test_a_file_of_an_older_layout_is_converted_once_with_floats_rounded_and_everything_else_kept(self) -> None:
        for label, compression in self.OLD_LAYOUTS.items():
            with self.subTest(label):
                if self.path.exists():
                    self.path.unlink()
                plan = _App().plan()
                _store, arrays, hashes = self._old_file(plan, compression)
                self.assertFalse(self._current_layout())
                before = scan_store.read_scan(self.path)
                again = scan_store.ScanStore(self.path)
                stored = again.prepare(plan, dataset_label="old")
                self.assertTrue(self._current_layout())
                self.assertFalse(list(self.path.parent.glob("*.tmp")))
                self.assertTrue(np.array_equal(stored, hashes.astype(np.uint64) * (np.arange(len(plan.jobs)) < len(plan.jobs) - 1)[:, None]))
                after = scan_store.read_scan(self.path)
                for name in ("n_valid", "n_nominal", "n_masked", "cell_hash", "recipe_id", "layout_id", "acquired_at_unix_ms"):
                    self.assertTrue(np.array_equal(getattr(before, name), getattr(after, name)), name)
                self.assertFalse(np.array_equal(before.values["mean"], after.values["mean"], equal_nan=True))  # the test's numbers do need rounding
                for old, new in ((before.values["mean"], after.values["mean"]), (before.std, after.std)):
                    self.assertTrue(np.array_equal(old.astype(np.float32).astype(np.float64), new, equal_nan=True))
                self.assertEqual((before.recipes, before.layouts, before.cube_indices, before.roi_ids), (after.recipes, after.layouts, after.cube_indices, after.roi_ids))
                self.assertEqual((after.attrs["schema_version"], after.attrs["schema_minor"], after.attrs["converted_from_schema_version"]), ("1.2", 2, "1.1"))
                layout = {"schema_version", "schema_minor", "converted_from_schema_version", "converted_at_utc"}
                self.assertEqual({k: v for k, v in before.attrs.items() if k not in layout}, {k: v for k, v in after.attrs.items() if k not in layout})
                # the file is still a working file: the next cube can be written and read back
                again.write_cube(plan, arrays.cube(len(plan.jobs) - 1), hashes[-1])
                self.assertTrue(np.all(scan_store.read_scan(self.path).cell_hash == hashes))

    def test_the_conversion_reports_rising_progress_to_the_end(self) -> None:
        plan = _App().plan()
        self._old_file(plan, {})
        seen: list[tuple[float, str]] = []
        scan_store.ScanStore(self.path).prepare(plan, dataset_label="old", progress=lambda f, m: seen.append((f, m)))
        fractions = [f for f, _m in seen]
        self.assertEqual(fractions[0], 0.0)
        self.assertAlmostEqual(fractions[-1], 1.0)
        self.assertEqual(fractions, sorted(fractions))
        self.assertTrue(all(m == scan_store.CONVERTING_TEXT for _f, m in seen))
        self.assertTrue(self._current_layout())

    def test_a_cancel_during_the_conversion_keeps_the_original_and_removes_the_copy(self) -> None:
        from lspr_imaging_app.progress import Cancelled

        plan = _App().plan()
        self._old_file(plan, {})
        before = self.path.read_bytes()
        calls = []

        def cancelled() -> bool:
            calls.append(1)
            return len(calls) > 3  # part-way through the copy

        with self.assertRaises(Cancelled):
            scan_store.ScanStore(self.path).prepare(plan, dataset_label="old", cancelled=cancelled)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(list(self.path.parent.glob("*.tmp")))

    def test_a_file_in_the_current_layout_reports_no_progress(self) -> None:
        plan = _App().plan()
        store = scan_store.ScanStore(self.path)
        store.prepare(plan)
        seen = []
        store.prepare(plan, progress=lambda f, m: seen.append(f), cancelled=lambda: True)  # nothing to convert: Cancel is not even asked
        self.assertEqual(seen, [])

    def test_the_file_facts_say_size_cubes_saved_axes_and_format(self) -> None:
        self.assertIsNone(scan_store.read_file_facts(self.path))
        plan = _App().plan()
        _store, _arrays, _hashes = self._old_file(plan, {})  # every cube but the last is saved
        old = scan_store.read_file_facts(self.path)
        self.assertEqual((old.cubes_saved, old.cubes, old.rois, old.wavelengths, old.schema_version), (3, 4, 3, 3, "1.1"))
        self.assertEqual(old.size_bytes, self.path.stat().st_size)
        self.assertTrue(old.needs_conversion())
        self.assertEqual(old.line(), scan_store.describe_file(self.path))
        scan_store.ScanStore(self.path).prepare(plan)
        new = scan_store.read_file_facts(self.path)
        self.assertEqual((new.schema_version, new.needs_conversion(), new.cubes_saved), ("1.2", False, 3))
        bad = self.path.with_name("bad.h5")
        bad.write_bytes(b"not hdf5")
        broken = scan_store.read_file_facts(bad)
        self.assertTrue(broken.error)
        self.assertFalse(broken.needs_conversion())
        self.assertIn("cannot be read", broken.line())

    def test_a_converted_file_is_not_converted_again(self) -> None:
        plan = _App().plan()
        self._old_file(plan, {})
        scan_store.ScanStore(self.path).prepare(plan, dataset_label="old")
        with mock.patch.object(scan_store.ScanStore, "_convert_to_current_layout") as convert:
            scan_store.ScanStore(self.path).prepare(plan, dataset_label="old")
        convert.assert_not_called()

    def test_a_conversion_that_finds_a_difference_keeps_the_original_file(self) -> None:
        plan = _App().plan()
        self._old_file(plan, {})
        before = self.path.read_bytes()
        with mock.patch.object(scan_store, "_same_scan_content", return_value=False):
            scan_store.ScanStore(self.path).prepare(plan, dataset_label="old")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(list(self.path.parent.glob("*.tmp")))

    def test_a_conversion_that_cannot_swap_the_file_in_keeps_the_original_and_the_run_goes_on(self) -> None:
        plan = _App().plan()
        self._old_file(plan, {})
        before = self.path.read_bytes()
        with mock.patch.object(scan_store.os, "replace", side_effect=PermissionError("held by a reader")):
            stored = scan_store.ScanStore(self.path).prepare(plan, dataset_label="old")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(list(self.path.parent.glob("*.tmp")))
        self.assertEqual(stored.shape, (len(plan.jobs), len(plan.roi_ids)))


def _reference_cell_hashes(plan) -> np.ndarray:
    """`scan_fingerprint.cell_hashes` as it was written until 2026-10-27, cell by cell: the stored hashes of every scan file are made this way, so
    the faster version must give exactly these numbers (a different hash would make every stored cell read as out of date)."""
    import hashlib

    from lspr_imaging_app.analysis import scan_fingerprint as fp
    from lspr_imaging_app.analysis.frame_reduce import local_roi_keys

    base = fp.recipe_digest(fp.recipe_of(plan.settings))
    ignore_cache: dict[int, bytes] = {}
    global_layout = fp.layout_is_global(plan.settings)
    local_keys: dict[str, list[bytes]] = {}
    out = np.zeros((len(plan.jobs), len(plan.roi_ids)), dtype=np.uint64)
    for p, job in enumerate(plan.jobs):
        cube = hashlib.blake2b(digest_size=16)
        cube.update(base)
        if global_layout:
            cube.update(job.rois.key.encode("ascii"))
        elif job.rois.key not in local_keys:
            local_keys[job.rois.key] = local_roi_keys(job.rois, plan.settings.exclusion_mode)
        for column, frame in zip(plan.axis_positions[p], job.frames):
            cube.update(np.int64(column).tobytes())
            cube.update(frame.path.replace("\\", "/").rsplit("/", 1)[-1].encode("utf-8"))
            cube.update(np.ascontiguousarray(frame.affine, dtype=np.float64).tobytes())
            if frame.ignore_key is not None:
                cube.update(frame.ignore_key)
            elif frame.ignore is None:
                cube.update(b"-")
            else:
                key = id(frame.ignore)
                if key not in ignore_cache:
                    ignore_cache[key] = fp._ignore_digest(frame.ignore)
                cube.update(ignore_cache[key])
        digest = cube.digest()
        keys = None if global_layout else local_keys[job.rois.key]
        for r, roi_id in enumerate(plan.roi_ids):
            own = b"" if keys is None else keys[r]
            h = hashlib.blake2b(digest + own + np.int64(roi_id).tobytes() + np.int64(r).tobytes(), digest_size=8).digest()
            out[p, r] = int.from_bytes(h, "little") or 1
    return out


class CellHashMatchesTheOriginalTests(unittest.TestCase):
    """The hash loop was rewritten for speed (2026-10-28); it must give the original's numbers in every situation the plan can be in."""

    def _same(self, plan) -> None:
        # ``local_masks=False`` is the formula of the reference (the whole ignore mask in every cell); the default only differs for cubes that have masks
        self.assertTrue(np.array_equal(cell_hashes(plan, local_masks=False), _reference_cell_hashes(plan)))
        has_mask = [any(f.ignore_key is not None or f.ignore is not None for f in job.frames) for job in plan.jobs]
        default = cell_hashes(plan)
        reference = _reference_cell_hashes(plan)
        self.assertTrue(np.array_equal(default[[not m for m in has_mask]], reference[[not m for m in has_mask]]))  # cubes without masks: unchanged

    def test_plain_plan_and_many_rois(self) -> None:
        self._same(_App().plan())
        self._same(_App(cubes=7, ids=tuple(range(1, 41))).plan())

    def test_plans_with_masks_chromatic_affines_and_other_names(self) -> None:
        app = _App(cubes=5)
        mask = np.zeros((H, W), dtype=bool)
        mask[5:15, 5:20] = True
        app.masks[(1, 500.0)] = mask
        app.masks[(3, 510.0)] = mask.copy()
        app.affines[(2, 520.0)] = np.array([[1.002, 0.001, -1.4], [-0.001, 0.999, 0.7]])
        app.names[(4, 500.0)] = "other_name.tif"
        self._same(app.plan())
        self._same(app.plan(resolve_masks=False))

    def test_global_layout_and_a_hand_built_frame_without_a_mask_key(self) -> None:
        app = _App(cubes=3)
        app.background = BackgroundSettings(flatten_background_enabled=True, flatten_background_exclude_area_rois=True)
        plan = app.plan()
        self._same(plan)
        keyless = []
        for job in plan.jobs:
            frames = tuple(replace(f, ignore_key=None, ignore=_ignore_for(f)) if k == 1 else f for k, f in enumerate(job.frames))
            keyless.append(replace(job, frames=frames))
        self._same(replace(plan, jobs=tuple(keyless)))

    def test_affines_that_are_not_float64_or_not_contiguous(self) -> None:
        plan = _App(cubes=2).plan()
        odd = []
        for job in plan.jobs:
            frames = []
            for k, f in enumerate(job.frames):
                affine = f.affine.astype(np.float32) if k == 0 else np.asfortranarray(f.affine) if k == 1 else f.affine.tolist()
                frames.append(replace(f, affine=affine))
            odd.append(replace(job, frames=tuple(frames)))
        odd_plan = replace(plan, jobs=tuple(odd))
        self.assertTrue(np.array_equal(cell_hashes(odd_plan), _reference_cell_hashes(odd_plan)))


def _ignore_for(frame):
    out = np.zeros((H, W), dtype=bool)
    out[2:9, 3:12] = True
    return out


class CellHashTests(unittest.TestCase):
    def _hashes(self, app: _App):
        return cell_hashes(app.plan())

    def test_the_same_inputs_give_the_same_nonzero_hashes_that_differ_per_roi(self) -> None:
        a, b = self._hashes(_App()), self._hashes(_App())
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(a.dtype, np.uint64)
        self.assertTrue((a != 0).all())
        self.assertEqual(len(set(a[0].tolist())), 3)

    def test_inputs_that_change_the_numbers_change_the_hash(self) -> None:
        base = self._hashes(_App())
        # a recipe setting
        app = _App()
        app.background = replace(app.background, flatten_background_sigma_px=24.0)
        self.assertTrue((self._hashes(app) != base).all())
        # every ROI moves: every cell of every cube (a single moved ROI changes only its own cells: test_lspri_scan_local_staleness.py)
        self.assertTrue((self._hashes(_App(shift=0.5)) != base).all())
        # one frame's chromatic affine: only that cube
        app = _App()
        app.affines[(2, 510.0)] = np.array([[1.001, 0.0, 0.2], [0.0, 1.0, 0.0]])
        h = self._hashes(app)
        self.assertEqual(list((h != base).any(axis=1)), [False, False, True, False])
        # the CONTENT of an ignore mask (same shape, one pixel flipped)
        app = _App()
        mask = np.zeros((H, W), dtype=bool)
        mask[5:9, 5:9] = True
        app.masks[(1, 500.0)] = mask
        with_mask = self._hashes(app)
        self.assertEqual(list((with_mask != base).any(axis=1)), [False, True, False, False])
        flipped = mask.copy()
        flipped[20, 20] = True
        app.masks[(1, 500.0)] = flipped
        self.assertEqual(list((self._hashes(app) != with_mask).any(axis=1)), [False, True, False, False])
        # a different file name for a frame
        app = _App()
        app.names[(3, 520.0)] = "replaced.tif"
        self.assertEqual(list((self._hashes(app) != base).any(axis=1)), [False, False, False, True])

    def test_inputs_that_do_not_change_the_numbers_do_not_change_the_hash(self) -> None:
        base = self._hashes(_App())
        moved = _App()
        moved.folder = "D:/somewhere/else/entirely"  # the dataset was moved
        self.assertTrue(np.array_equal(self._hashes(moved), base))
        app = _App()
        app.detection = replace(app.detection, formula_key="transmittance", reduction_method="median", array_rows=4)
        self.assertTrue(np.array_equal(self._hashes(app), base))  # formula and fit settings are never stored, so never stale a scan
        app = _App()
        self.assertTrue(np.array_equal(cell_hashes(app.plan(fast_tiff_decoder=False)), base))

    def test_the_same_mask_in_a_second_array_gives_the_same_hash(self) -> None:
        mask = np.zeros((H, W), dtype=bool)
        mask[5:9, 5:9] = True
        a, b = _App(), _App()
        a.masks[(1, 500.0)] = mask
        b.masks[(1, 500.0)] = mask.copy()
        self.assertTrue(np.array_equal(self._hashes(a), self._hashes(b)))

    def test_the_recipe_text_is_readable_and_stable(self) -> None:
        plan = _App().plan()
        text = recipe_json(recipe_of(plan.settings))
        self.assertEqual(text, recipe_json(recipe_of(plan.settings)))
        self.assertIn('"exclusion_mode"', text)
        self.assertNotIn("formula_key", text)


if __name__ == "__main__":
    unittest.main()

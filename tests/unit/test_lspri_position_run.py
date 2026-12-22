"""The position check of a dataset on disk (`analysis/position_check.py`), its result file (`analysis/position_store.py`) and what a result says
(`analysis/position_summary.py`). The numbers must not depend on the number of worker processes or on how a frame was read (whole, or only the
OME-Zarr chunks under the patches)."""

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
    import lspr_imaging_app.dataset.io as dio
    import lspr_imaging_app.dataset.ome_zarr_export as ome_zarr_export
    from lspr_imaging_app import plane_reader
    from lspr_imaging_app.analysis import position_check, position_store, position_summary
    from lspr_imaging_app.image_tools.geometry.model import GeometrySettings
    from lspr_imaging_app.image_tools.position import engine
    from lspr_imaging_app.image_tools.position.rigid import rigid_matrix
    from lspr_imaging_app.progress import Cancelled
    from tests import _position_dataset as made
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import h5py  # noqa: E402
import numpy as np  # noqa: E402


# Four small patches: on an image this small the app's twelve would cover most of its chunks, and then the whole plane is read.
FEW_PATCHES = engine.PositionParams(tile_px=48, grid=(2, 2))


def _request(dataset, geometry: GeometrySettings | None = None, frames=None, params=engine.DEFAULTS) -> position_check.PositionCheckRequest:
    paths = {(r.key.spectral_cube_index, r.key.wavelength_nm): str(r.path) for r in dataset.records}
    return position_check.PositionCheckRequest(paths, tuple(paths if frames is None else frames), 0, geometry or GeometrySettings(), params)


def _assert_same(test: unittest.TestCase, a: engine.PositionRun, b: engine.PositionRun) -> None:
    test.assertEqual(a.tiles, b.tiles)
    test.assertEqual([(r.cube_index, r.wavelength_nm, r.position.flags) for r in a.records],
                     [(r.cube_index, r.wavelength_nm, r.position.flags) for r in b.records])
    for x, y in zip(a.records, b.records):
        np.testing.assert_array_equal(x.position.matrix, y.position.matrix)
        np.testing.assert_array_equal(x.position.tile_shifts, y.position.tile_shifts)
        test.assertEqual(x.position.sharpness, y.position.sharpness)


class RunPositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls._tmp.name)
        source = cls.root / "tif"
        source.mkdir()
        cls.dataset = made.write_dataset(source)
        export = ome_zarr_export.export_ome_zarr_dataset(cls.dataset, cls.root / "made.ome.zarr", chunk_shape=(16, 16), adaptive_workers_enabled=False)
        cls.zarr = dio.load_ome_zarr_dataset(export)
        cls.serial = position_check.run_position_check(_request(cls.dataset), processes=1)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_the_known_position_is_measured(self) -> None:
        self.assertEqual(len(self.serial.records), len(made.CUBES) * len(made.WAVELENGTHS))
        self.assertEqual(self.serial.shape, (made.H, made.W))
        for record in self.serial.records:
            np.testing.assert_allclose(record.position.shift, made.truth(record.cube_index, record.wavelength_nm), atol=0.08,
                                       err_msg=f"cube {record.cube_index} at {record.wavelength_nm}")

    def test_two_worker_processes_give_the_same_numbers(self) -> None:
        with mock.patch.object(position_check, "IN_PROCESS_FRAMES", 0), mock.patch.object(position_check, "_FRAMES_PER_TASK", 2):
            pooled = position_check.run_position_check(_request(self.dataset), processes=2)
        _assert_same(self, self.serial, pooled)

    def test_reading_only_the_chunks_under_the_patches_gives_the_same_numbers(self) -> None:
        reads: list[bool] = []
        real = plane_reader.read_plane_pixels

        def counted(path, plan):
            values = real(path, plan)
            reads.append(values is not None)
            return values

        with mock.patch.object(plane_reader, "read_plane_pixels", counted):
            partial = position_check.run_position_check(_request(self.zarr, params=FEW_PATCHES), processes=1)
        self.assertEqual(sum(reads), len(made.CUBES) * len(made.WAVELENGTHS))  # every frame measured was read in chunks
        with mock.patch.object(plane_reader, "ome_zarr_plane_grid", lambda _path: None):
            whole = position_check.run_position_check(_request(self.zarr, params=FEW_PATCHES), processes=1)
        _assert_same(self, whole, partial)
        _assert_same(self, position_check.run_position_check(_request(self.dataset, params=FEW_PATCHES), processes=1), partial)  # the export holds the same images

    def test_a_spatial_transform_reads_whole_planes_and_measures_in_processed_coordinates(self) -> None:
        with mock.patch.object(plane_reader, "read_plane_pixels", side_effect=AssertionError("no chunk reads with a transform")):
            flipped = position_check.run_position_check(_request(self.zarr, GeometrySettings(flip_horizontal=True)), processes=1)
        jumped = next(r for r in flipped.records if r.cube_index == made.JUMP_CUBE and r.wavelength_nm == 570.0)
        np.testing.assert_allclose(jumped.position.shift, (-made.JUMP_SHIFT[0], made.JUMP_SHIFT[1]), atol=0.08)

    def test_a_rotated_image_with_unmeasured_corners_is_measured(self) -> None:
        # (small patches: on an image this small the app's own cannot stay clear of the empty corners; real frames of 1440 x 1080 keep all twelve)
        turned = position_check.run_position_check(_request(self.dataset, GeometrySettings(rotation_angle_deg=4.0), params=FEW_PATCHES), processes=1)
        jumped = next(r for r in turned.records if r.cube_index == made.JUMP_CUBE and r.wavelength_nm == 570.0)
        self.assertEqual(jumped.position.flags, ())
        self.assertAlmostEqual(float(np.hypot(*jumped.position.shift)), float(np.hypot(*made.JUMP_SHIFT)), delta=0.08)  # turned, not stretched
        self.assertTrue(all(r.position.measured for r in turned.records))

    def test_a_quick_check_uses_the_same_patches_and_gives_the_same_numbers_for_its_frames(self) -> None:
        frames = [(cube, 570.0) for cube in made.CUBES]
        quick = position_check.run_position_check(_request(self.dataset, frames=frames), processes=1)
        self.assertEqual(quick.tiles, self.serial.tiles)
        full = {r.cube_index: r for r in self.serial.records if r.wavelength_nm == 570.0}
        for record in quick.records:
            np.testing.assert_array_equal(record.position.matrix, full[record.cube_index].position.matrix)

    def test_a_wavelength_the_reference_cube_lacks_is_listed_as_not_measured(self) -> None:
        request = _request(self.dataset)
        paths = {key: path for key, path in request.paths.items() if key != (0, 600.0)}
        run = position_check.run_position_check(replace(request, paths=paths, frames=tuple(paths)), processes=1)
        missing = [r for r in run.records if r.wavelength_nm == 600.0]
        self.assertEqual(len(missing), len(made.CUBES) - 1)
        self.assertTrue(all(r.position.flags == (engine.NOT_MEASURED,) for r in missing))

    def test_progress_runs_to_the_end_and_cancel_stops(self) -> None:
        seen: list[float] = []
        position_check.run_position_check(_request(self.dataset), processes=1, progress=lambda fraction, _message: seen.append(fraction))
        self.assertEqual(seen, sorted(seen))
        self.assertEqual(seen[-1], 1.0)
        with self.assertRaises(Cancelled):
            position_check.run_position_check(_request(self.dataset), processes=1, cancelled=lambda: len(seen) > 0)

    def test_a_missing_image_is_an_error_not_a_skipped_frame(self) -> None:
        request = _request(self.dataset)
        paths = dict(request.paths)
        paths[(4, 570.0)] = str(self.root / "not_there.tif")
        with self.assertRaises((OSError, ValueError)):
            position_check.run_position_check(replace(request, paths=paths), processes=1)


def _record(cube: int, wavelength: float, shift=(0.0, 0.0), angle: float = 0.0, flags: tuple[str, ...] = ()) -> engine.PositionRecord:
    position = replace(engine.unmeasured(2), shift=shift, angle_rad=angle, scale=1.0, n_used=2, spread_px=0.01, correlation=0.99, sharpness=1.0,
                     tile_shifts=np.zeros((2, 2)), tile_used=np.ones(2, bool), matrix=rigid_matrix(shift, angle, (499.5, 399.5)), flags=flags)
    return engine.PositionRecord(cube, wavelength, position)


def _result(shifts: dict[int, tuple[float, float]], depth: str = position_store.FULL, frames: dict | None = None) -> position_store.PositionResult:
    """A result over three wavelengths: cube -> shift, with ``frames`` ((cube, wavelength) -> record keyword arguments) overriding single frames."""
    records = []
    for wavelength in (550.0, 585.0, 620.0):
        for cube, shift in shifts.items():
            records.append(_record(cube, wavelength, **{"shift": shift, **(frames or {}).get((cube, wavelength), {})}))
    run = engine.PositionRun(0, (engine.Tile(10, 20, 96), engine.Tile(300, 200, 96)), tuple(records), (800, 1000))
    return position_store.new_result(depth, run, GeometrySettings())


class DensityTests(unittest.TestCase):
    """Which frames one frame in every N measures (2026-12-06): recording order, staggered across cubes, every cube kept."""

    FRAMES = [(c, w) for c in (0, 1, 2) for w in (540.0, 570.0, 600.0)]

    def test_recording_order_follows_the_frame_times_when_every_frame_has_one(self) -> None:
        times = {(c, w): 1000 * (3 * c + k) for c in (0, 1, 2) for k, w in enumerate((600.0, 570.0, 540.0))}  # recorded red to blue
        ordered = position_check.recording_order(self.FRAMES, times)
        self.assertEqual(ordered[:3], ((0, 600.0), (0, 570.0), (0, 540.0)))
        self.assertEqual(position_check.recording_order(self.FRAMES, {}), tuple(sorted(self.FRAMES)))
        partly = dict(list(times.items())[:4])
        self.assertEqual(position_check.recording_order(self.FRAMES, partly), tuple(sorted(self.FRAMES)))  # not all timed: cube, wavelength

    def test_every_n_staggers_across_cubes_and_reports_the_gap(self) -> None:
        times = {f: 2000 * k for k, f in enumerate(sorted(self.FRAMES))}
        ordered = position_check.recording_order(self.FRAMES, times)
        sampling = position_check.sample_frames(ordered, 2, times)
        self.assertEqual(sampling.frames, ((0, 540.0), (0, 600.0), (1, 570.0), (2, 540.0), (2, 600.0)))
        self.assertEqual((sampling.every, sampling.total), (2, 9))
        self.assertAlmostEqual(sampling.gap_s, 4.0)
        self.assertIsNone(position_check.sample_frames(ordered, 2, {}).gap_s)
        self.assertEqual(position_check.sample_frames(ordered, 1, times).frames, ordered)
        self.assertEqual(position_check.sample_frames(ordered, 0, times).every, 1)

    def test_max_every_is_the_fewest_frames_of_a_cube(self) -> None:
        self.assertEqual(position_check.max_every(self.FRAMES), 3)
        self.assertEqual(position_check.max_every(self.FRAMES + [(3, 540.0)]), 1)
        self.assertEqual(position_check.max_every([]), 1)
        for every in (1, 2, 3):
            chosen = position_check.sample_frames(tuple(sorted(self.FRAMES)), every, {}).frames
            self.assertEqual({c for c, _w in chosen}, {0, 1, 2})


class SummaryTests(unittest.TestCase):
    def test_range_r_is_the_largest_distance_between_two_positions(self) -> None:
        """Not "largest r minus smallest r": moving around the reference at a constant distance is still a move (2026-12-06)."""
        around = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])  # r = 1 everywhere
        self.assertAlmostEqual(position_summary.largest_distance(around), 2.0)
        self.assertEqual(position_summary.largest_distance(np.zeros((1, 2))), 0.0)
        points = np.random.default_rng(3).normal(size=(40, 2))
        brute = max(np.hypot(*(p - q)) for p in points for q in points)
        self.assertAlmostEqual(position_summary.largest_distance(points), brute)

    def test_a_still_run_has_no_events(self) -> None:
        result = _result({c: (0.01 * (c % 2), 0.0) for c in range(8)})
        self.assertEqual(position_summary.find_events(result), [])
        report = position_summary.build_report(result, steps=(("1: water", range(8)),))
        self.assertIn("Position check: nothing over the limits", report.summary)
        self.assertEqual(report.table.rows[0][-1], "ok")

    def test_a_jump_a_displacement_that_returns_a_single_frame_and_a_flag(self) -> None:
        shifts = {c: (0.0, 0.0) for c in range(20)}
        shifts[3] = shifts[4] = (2.0, 0.0)  # away for two cubes
        for c in range(10, 20):
            shifts[c] = (0.0, 0.7)  # and for good
        frames = {(15, 620.0): {"shift": (0.5, 0.7)}, (17, 550.0): {"flags": (engine.BLURRED,)}, (18, 550.0): {"flags": (engine.BLURRED,)}}
        events = position_summary.find_events(_result(shifts, frames=frames))
        found = [(e.kind, e.first_cube, e.last_cube, e.wavelength_nm) for e in events]
        self.assertEqual(found, [
            (position_summary.BACK, 3, 4, None), (position_summary.JUMP, 10, 10, None), (position_summary.FRAME, 15, 15, 620.0),
            (engine.BLURRED, 17, 18, 550.0),
        ])
        self.assertAlmostEqual(events[0].size_px, 2.0)
        self.assertAlmostEqual(events[1].size_px, 0.7)

    def test_a_rotation_counts_for_what_it_does_at_the_corners(self) -> None:
        result = _result({c: (0.0, 0.0) for c in range(6)}, frames={(c, w): {"angle": 0.002} for c in (3, 4, 5) for w in (550.0, 585.0, 620.0)})
        events = position_summary.find_events(result)
        self.assertEqual([(e.kind, e.first_cube) for e in events], [(position_summary.JUMP, 3)])
        self.assertAlmostEqual(events[0].size_px, 0.002 * np.hypot(499.5, 399.5), delta=0.01)


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self._tmp.name) / "analysis" / position_store.FILE_NAME

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_a_result_comes_back_as_it_was_saved(self) -> None:
        saved = _result({c: (0.1 * c, -0.2) for c in range(4)}, frames={(2, 620.0): {"flags": (engine.BLURRED, engine.POOR_MATCH)}})
        saved.run.records[0].position.tile_shifts[1] = (0.25, -0.5)
        position_store.save_result(self.path, saved, dataset_label="made")
        back = position_store.read_results(self.path)[position_store.FULL]
        self.assertEqual((back.depth, back.geometry, back.created_at_utc, back.algorithm_version, back.params_json),
                         (saved.depth, saved.geometry, saved.created_at_utc, saved.algorithm_version, saved.params_json))
        self.assertEqual((back.run.reference_cube, back.run.tiles, back.run.shape), (saved.run.reference_cube, saved.run.tiles, saved.run.shape))
        _assert_same(self, saved.run, back.run)
        with h5py.File(self.path, "r") as f:
            self.assertEqual(f.attrs["schema_name"], "lspri_position")
            self.assertEqual(f.attrs["dataset"], "made")

    def test_the_quick_and_the_full_check_are_kept_side_by_side(self) -> None:
        position_store.save_result(self.path, _result({0: (0.0, 0.0), 1: (1.0, 0.0)}, position_store.FULL))
        position_store.save_result(self.path, _result({0: (0.0, 0.0), 1: (2.0, 0.0)}, position_store.QUICK))
        position_store.save_result(self.path, _result({0: (0.0, 0.0), 1: (3.0, 0.0)}, position_store.QUICK))
        results = position_store.read_results(self.path)
        self.assertEqual(results[position_store.FULL].run.records[1].position.shift, (1.0, 0.0))
        self.assertEqual(results[position_store.QUICK].run.records[1].position.shift, (3.0, 0.0))
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), [position_store.FILE_NAME])

    def test_a_file_that_cannot_be_read_is_kept_aside_not_overwritten(self) -> None:
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"not an HDF5 file")
        with self.assertRaises(position_store.PositionFileError):
            position_store.read_results(self.path)
        position_store.save_result(self.path, _result({0: (0.0, 0.0), 1: (0.0, 0.0)}))
        self.assertEqual((self.path.parent / position_store.BACKUP_NAME).read_bytes(), b"not an HDF5 file")
        self.assertIn(position_store.FULL, position_store.read_results(self.path))

    def test_no_file_is_no_result(self) -> None:
        self.assertEqual(position_store.read_results(self.path), {})

    def test_the_geometry_key_changes_with_what_changes_the_processed_image(self) -> None:
        plain = position_store.geometry_key(GeometrySettings())
        self.assertNotEqual(plain, position_store.geometry_key(GeometrySettings(rotation_angle_deg=1.0)))
        self.assertNotEqual(plain, position_store.geometry_key(GeometrySettings(flip_vertical=True)))


if __name__ == "__main__":
    unittest.main()

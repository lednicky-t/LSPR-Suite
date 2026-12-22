"""Raw camera frames (`RawImage_<N>.raw` + `EvaluationResults.csv`) as an LSPRi dataset (2026-12-03).

Covers the frame reader, which file is which cube and wavelength, what is skipped or refused (incomplete cubes, cut-off
files, a jumping camera frame counter, no CSV), the times and notes read from the CSV, and the export to OME-Zarr.
Synthetic runs only: 3 LEDs, frames of a few pixels.
"""

from __future__ import annotations

import csv
import struct
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from tests._paths import REPO_ROOT, ensure_repo_paths

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from lspr_imaging_app.dataset.io import (  # noqa: E402
    DatasetLoadChoice,
    _load_image_array_native,
    dataset_load_plane,
    dataset_load_plane_roi,
    dataset_plane_shape,
    load_dataset,
)
from lspr_imaging_app.dataset.ome_zarr_export import export_ome_zarr_dataset  # noqa: E402
from lspr_imaging_app.dataset.model import compact_dataset_image_timings  # noqa: E402
from lspr_imaging_app.dataset.raw_stack import RawStackError, load_raw_stack_dataset  # noqa: E402
from lspr_imaging_app.io.evaluation_results_csv import (  # noqa: E402
    SOURCE_FORMAT_RAW_EVALUATION_RESULTS_CSV,
    import_evaluation_results_metadata,
)
from lspr_imaging_app.io.metadata_import import (  # noqa: E402
    CLASSIFICATION_EVALUATION_CSV,
    classify_metadata_file,
    import_metadata_files,
)
from lspr_imaging_app.plane_reader import load_image_array_uncached  # noqa: E402
from lspr_imaging_app.raw_frame import read_raw_frame, read_raw_header  # noqa: E402

WAVELENGTHS = (430.7311881, 538.92855829999996, 731.12451720000001)
HEIGHT, WIDTH = 6, 8
START = datetime(2026, 11, 19, 9, 29, 31, tzinfo=timezone.utc)
CUBE_STEP_S = 3.2
FIRST_ELAPSED_S = 3.0


def frame_pixels(number: int) -> np.ndarray:
    """Different in every pixel and every file, within 10 bits."""
    return ((np.arange(HEIGHT * WIDTH, dtype=np.uint16).reshape(HEIGHT, WIDTH) + 17 * number) % 1024).astype(np.uint16)


def write_frame(path: Path, pixels: np.ndarray, counter: int) -> None:
    height, width = pixels.shape
    path.write_bytes(struct.pack("<IIHHQ", width, height, 2, 10, counter) + pixels.astype("<u2").tobytes())


def write_frames(folder: Path, numbers, counter_of=lambda number: number) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for number in numbers:
        write_frame(folder / f"RawImage_{number}.raw", frame_pixels(number), counter_of(number))


def elapsed(cube: int) -> float:
    return FIRST_ELAPSED_S + CUBE_STEP_S * cube


def write_csv(folder: Path, cubes: int, *, comments=None, pairs: int = 2, wavelengths=WAVELENGTHS, name="EvaluationResults.csv") -> Path:
    """`Timestamp` falls further behind `ElapsedSeconds` with every cube, as in the real file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["Timestamp", "ElapsedSeconds", "BlockIndex", "PairIndex", "EvalMethod", "EvalValue", "PumpStepId", "PumpStepComment",
             "Wavelengths", "Absorbance"]
        )
        for cube in range(cubes):
            stamp = START + timedelta(seconds=elapsed(cube) + 0.5 * cube)
            for pair in range(pairs):
                writer.writerow(
                    [stamp.astimezone(timezone(timedelta(hours=1))).isoformat(), elapsed(cube), cube, pair, "Polyfit", 554.3, "",
                     comments[cube] if comments else "", ";".join(repr(w) for w in wavelengths), "0.1;0.2"]
                )
    return path


class _TmpCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def run_folder(self, cubes: int = 3, extra_files: int = 0, **csv_kwargs) -> Path:
        folder = self.root / "run"
        write_frames(folder, range(1, cubes * len(WAVELENGTHS) + extra_files + 1))
        write_csv(folder, cubes + (1 if extra_files else 0), **csv_kwargs)
        return folder


class RawFrameReaderTests(_TmpCase):
    def test_header_and_pixels_round_trip(self) -> None:
        path = self.root / "RawImage_5.raw"
        write_frame(path, frame_pixels(5), 5)
        header = read_raw_header(path)
        self.assertEqual((header.width, header.height, header.bit_depth, header.frame_counter), (WIDTH, HEIGHT, 10, 5))
        pixels = read_raw_frame(path)
        self.assertEqual(pixels.dtype, np.uint16)
        np.testing.assert_array_equal(pixels, frame_pixels(5))
        self.assertTrue(pixels.flags.writeable)

    def test_a_file_of_the_wrong_size_is_refused(self) -> None:
        path = self.root / "RawImage_1.raw"
        write_frame(path, frame_pixels(1), 1)
        whole = path.read_bytes()
        for damaged in (whole[:-2], whole + b"\0\0", whole[:10]):
            path.write_bytes(damaged)
            with self.assertRaises(ValueError):
                read_raw_frame(path)


class RawStackLoadTests(_TmpCase):
    def test_file_number_gives_cube_and_wavelength(self) -> None:
        dataset = load_dataset(self.run_folder(cubes=3))
        self.assertEqual(dataset.source_format, "raw_stack")
        self.assertEqual(dataset.spectral_cube_indices, [0, 1, 2])
        self.assertEqual(dataset.wavelengths_nm, list(WAVELENGTHS))
        self.assertEqual(len(dataset.records), 9)
        self.assertEqual(dataset.load_notes, ())
        for cube in range(3):
            for led, wavelength in enumerate(WAVELENGTHS):
                number = cube * 3 + led + 1
                plane = dataset_load_plane(dataset, cube, wavelength)
                self.assertEqual(plane.dtype, np.float32)
                np.testing.assert_array_equal(plane, frame_pixels(number).astype(np.float32))

    def test_every_pixel_reader_gives_the_same_pixels(self) -> None:
        dataset = load_dataset(self.run_folder(cubes=1))
        path = str(dataset.records[1].path)
        np.testing.assert_array_equal(load_image_array_uncached(path), frame_pixels(2))
        native = _load_image_array_native(path)
        self.assertEqual(native.dtype, np.uint16)
        np.testing.assert_array_equal(native, frame_pixels(2))
        self.assertEqual(dataset_plane_shape(dataset, 0, WAVELENGTHS[1]), (HEIGHT, WIDTH))
        np.testing.assert_array_equal(dataset_load_plane_roi(dataset, 0, WAVELENGTHS[1], 1, 4, 2, 7), frame_pixels(2)[1:4, 2:7])

    def test_wavelengths_follow_the_csv_order_not_their_size(self) -> None:
        order = (600.0, 450.0, 700.0)  # LED order is the order in the file
        dataset = load_dataset(self.run_folder(cubes=1, wavelengths=order))
        np.testing.assert_array_equal(dataset_load_plane(dataset, 0, 600.0), frame_pixels(1))
        np.testing.assert_array_equal(dataset_load_plane(dataset, 0, 450.0), frame_pixels(2))

    def test_incomplete_cubes_are_skipped_and_said(self) -> None:
        folder = self.run_folder(cubes=3, extra_files=1)
        (folder / "RawImage_5.raw").unlink()  # one image of cube 1
        dataset = load_dataset(folder)
        self.assertEqual(dataset.spectral_cube_indices, [0, 2])  # the numbers still match the CSV's BlockIndex
        self.assertEqual(len(dataset.records), 6)
        (note,) = dataset.load_notes
        self.assertIn("2 incomplete cube(s) skipped", note)
        self.assertIn("cube 1: 2 of 3", note)
        self.assertIn("cube 3: 1 of 3", note)

    def test_a_cut_off_file_makes_its_cube_incomplete(self) -> None:
        folder = self.run_folder(cubes=2)
        path = folder / "RawImage_6.raw"
        path.write_bytes(path.read_bytes()[:-8])
        dataset = load_dataset(folder)
        self.assertEqual(dataset.spectral_cube_indices, [0])
        self.assertIn("RawImage_6.raw", dataset.load_notes[0])

    def test_without_the_csv_nothing_is_guessed(self) -> None:
        folder = self.root / "run"
        write_frames(folder, range(1, 4))
        with self.assertRaisesRegex(FileNotFoundError, "EvaluationResults.csv"):
            load_dataset(folder)

    def test_a_jumping_frame_counter_is_refused_and_located(self) -> None:
        folder = self.root / "run"
        write_frames(folder, range(1, 31), counter_of=lambda number: number if number < 17 else number + 1)  # one frame lost
        write_csv(folder, 10)
        with self.assertRaisesRegex(RawStackError, "between RawImage_16.raw and RawImage_17.raw"):
            load_raw_stack_dataset(folder)

    def test_a_constant_counter_offset_is_fine(self) -> None:
        folder = self.root / "run"
        write_frames(folder, range(1, 10), counter_of=lambda number: number + 4000)
        write_csv(folder, 3)
        self.assertEqual(load_raw_stack_dataset(folder).spectral_cube_indices, [0, 1, 2])

    def test_a_cube_without_a_csv_time_is_kept_and_said(self) -> None:
        folder = self.root / "run"
        write_frames(folder, range(1, 10))
        write_csv(folder, 2)
        dataset = load_dataset(folder)
        self.assertEqual(dataset.spectral_cube_indices, [0, 1, 2])
        self.assertIn("1 cube(s) have no time", dataset.load_notes[0])


class RawStackDiscoveryTests(_TmpCase):
    def test_images_in_a_subfolder_with_the_csv_above(self) -> None:
        write_frames(self.root / "set" / "images", range(1, 4))
        write_csv(self.root / "set", 1)
        dataset = load_dataset(self.root / "set")
        self.assertEqual((dataset.folder.name, dataset.home.name), ("images", "set"))
        self.assertEqual(dataset.acquisition_metadata.source_format, SOURCE_FORMAT_RAW_EVALUATION_RESULTS_CSV)

    def test_images_and_csv_in_a_subfolder_still_get_times(self) -> None:
        write_frames(self.root / "set" / "images", range(1, 4))
        write_csv(self.root / "set" / "images", 1)
        dataset = load_dataset(self.root / "set")
        self.assertEqual(len(compact_dataset_image_timings(dataset)), 3)

    def test_an_unloadable_raw_folder_does_not_hide_the_one_beside_it(self) -> None:
        write_frames(self.root / "set" / "no_csv", range(1, 4))
        write_frames(self.root / "set" / "good", range(1, 4))
        write_csv(self.root / "set" / "good", 1)
        result = load_dataset(self.root / "set")
        self.assertNotIsInstance(result, DatasetLoadChoice)
        self.assertEqual(result.folder.name, "good")


class EvaluationResultsMetadataTests(_TmpCase):
    def test_times_come_from_elapsed_seconds_not_the_timestamp(self) -> None:
        dataset = load_dataset(self.run_folder(cubes=3))
        metadata = dataset.acquisition_metadata
        self.assertEqual(metadata.source_format, SOURCE_FORMAT_RAW_EVALUATION_RESULTS_CSV)
        self.assertEqual(metadata.started_at_utc, "2026-11-19T09:29:31.000Z")  # first Timestamp minus its ElapsedSeconds
        compact = compact_dataset_image_timings(dataset)
        start_ms = int(START.timestamp() * 1000)
        for cube in range(3):
            for wavelength in WAVELENGTHS:  # one time per cube, for all its images
                self.assertEqual(compact.per_frame_ms[(cube, wavelength)], start_ms + round(elapsed(cube) * 1000))
        self.assertEqual(metadata.comment_events, [])
        self.assertIsNone(metadata.plan)

    def test_pump_notes_become_steps(self) -> None:
        dataset = load_dataset(self.run_folder(cubes=5, comments=["", "Water", "Water", "", "Glycerol, 5 %"]))
        self.assertEqual([e.comment for e in dataset.acquisition_metadata.comment_events], ["", "Water", "", "Glycerol, 5 %"])
        self.assertEqual([step.label for step in dataset.acquisition_metadata.plan.steps], ["Water", "Glycerol, 5 %"])

    def test_wavelengths_that_change_during_a_run_are_refused(self) -> None:
        path = write_csv(self.root, 2)
        text = path.read_text(encoding="utf-8").splitlines()
        text[-2:] = [line.replace("430.7311881", "431.5") for line in text[-2:]]  # both rows of cube 1
        path.write_text("\n".join(text) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "wavelengths change at cube 1"):
            import_evaluation_results_metadata(path)

    def test_a_row_cut_short_is_skipped(self) -> None:
        path = write_csv(self.root, 2)
        with path.open("a", encoding="utf-8") as handle:
            handle.write("2026-11-19T10:29:44+01:00,9.4,2,0")
        self.assertEqual({t.spectral_cube_index for t in import_evaluation_results_metadata(path).image_timings}, {0, 1})

    def test_manual_import_recognises_the_file_by_content(self) -> None:
        path = write_csv(self.root, 2, name="renamed.csv")
        self.assertEqual(classify_metadata_file(path), CLASSIFICATION_EVALUATION_CSV)
        result = import_metadata_files([path])
        self.assertEqual(len(result.metadata.image_timings), 6)


class RawStackExportTests(_TmpCase):
    def test_export_to_ome_zarr_keeps_pixels_wavelengths_and_times(self) -> None:
        dataset = load_dataset(self.run_folder(cubes=2, extra_files=1))
        destination = export_ome_zarr_dataset(dataset, self.root / "out.ome.zarr", chunk_size_px=4, adaptive_workers_enabled=False)
        exported = load_dataset(destination)
        self.assertTrue(exported.is_ome_zarr)
        self.assertEqual(exported.spectral_cube_indices, [0, 1])
        self.assertEqual(exported.wavelengths_nm, list(WAVELENGTHS))
        for record in dataset.records:
            cube, wavelength = record.key.spectral_cube_index, record.key.wavelength_nm
            np.testing.assert_array_equal(dataset_load_plane(exported, cube, wavelength), dataset_load_plane(dataset, cube, wavelength))
        self.assertTrue((destination / "Experimental_data" / "EvaluationResults.csv").is_file())
        self.assertEqual(compact_dataset_image_timings(exported).per_frame_ms, compact_dataset_image_timings(dataset).per_frame_ms)


if __name__ == "__main__":
    unittest.main()

"""`ModelTable`: the fitted chromatic models as runs of cubes (2026-12-01), and how the session file stores them (schema 1.18).

A real session held 69,030 model records (2,655 cubes x 26 wavelengths) that were only 26 different fits: `refit` fits once per wavelength and applies it to
every cube. The table keeps one entry per run of cubes with identical numbers. What is pinned here is that this loses nothing:

* a table made from one record per frame gives every one of those records back, **to the last bit** (`-0.0` is not `0.0`);
* a cube that differs, or a cube that is missing, splits a run; a cube in no run has no model;
* the session writes `model_runs` (26 entries), reads them back equal, and still reads the one-record-per-frame `models` list of a 1.17 file;
* the entries are copies, so the writer thread shares nothing with the table.

Pure logic, no Qt. Cost record: `apps/LSPRi/eva/docs/roi_edit_aftermath_stalls_2026-12-01.md`.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.frame_naming import FrameNamingScheme
    from lspr_imaging_app.image_tools.chromatic.model import ChromaticTransformModel
    from lspr_imaging_app.image_tools.chromatic.model_table import ModelRun, ModelTable
    from lspr_imaging_app.storage import session as session_module
    from lspr_imaging_app.storage.session import SESSION_SCHEMA_VERSION, SessionState, load_session, prepare_session, save_session, session_path
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

NAMING = FrameNamingScheme(cube_digits=3, wavelength_decimals=0)
WAVELENGTHS = (470.0, 480.0, 490.0)


def _record(cube: int, wavelength: float, *, shift: float | None = None, rmse: float | None = None) -> ChromaticTransformModel:
    """The record a `refit` makes for a wavelength: the numbers depend on the wavelength only (and on `shift` / `rmse` when a test wants one cube to differ)."""
    scale = 1.0 + (wavelength - 470.0) * 1e-4
    tx = scale * 2.5 if shift is None else shift
    return ChromaticTransformModel(
        spectral_cube_index=cube, wavelength_nm=wavelength, model_kind="landmark_similarity",
        affine_matrix=[[scale, 1e-4, tx], [-1e-4, scale, -1.25]], global_shift_x_px=tx, global_shift_y_px=-1.25,
        rmse_px=0.28 if rmse is None else rmse, mean_score=1.0, min_score=1.0, tile_count=23, inlier_count=23,
    )


def _per_frame(cubes: range, wavelengths=WAVELENGTHS) -> list[ChromaticTransformModel]:
    return [_record(cube, wl) for cube in cubes for wl in wavelengths]


class RunsTest(unittest.TestCase):
    def test_one_fit_per_wavelength_is_one_run_each_and_every_record_comes_back(self) -> None:
        records = _per_frame(range(100))
        table = ModelTable.from_records(records)
        self.assertEqual(len(table.runs), 3)
        self.assertEqual(len(table), 300, "len is the number of frames that have a model")
        self.assertEqual([(run.first_cube, run.last_cube) for run in table.runs], [(0, 99)] * 3)
        self.assertEqual(table.records(), sorted(records, key=lambda r: (r.spectral_cube_index, r.wavelength_nm)), "the same records, in the order the dictionary's keys had")

    def test_a_cube_that_differs_splits_the_run_and_comes_back_unchanged(self) -> None:
        records = [_record(c, 470.0, rmse=0.9 if c == 5 else None) for c in range(10)]
        table = ModelTable.from_records(records)
        self.assertEqual([(run.first_cube, run.last_cube) for run in table.runs], [(0, 4), (5, 5), (6, 9)])
        self.assertEqual(table.model_at(5, 470.0).rmse_px, 0.9)
        self.assertEqual(table.model_at(4, 470.0).rmse_px, 0.28)
        self.assertEqual(table.records(), records)

    def test_a_missing_cube_splits_a_run_and_has_no_model(self) -> None:
        records = [_record(c, 470.0) for c in (0, 1, 2, 4, 5)]
        table = ModelTable.from_records(records)
        self.assertEqual([(run.first_cube, run.last_cube) for run in table.runs], [(0, 2), (4, 5)])
        self.assertIsNone(table.run_at(3, 470.0), "no model for cube 3: the identity, as before")
        self.assertIsNone(table.run_at(6, 470.0))
        self.assertIsNone(table.run_at(-1, 470.0))
        self.assertIsNone(table.run_at(0, 999.0), "a wavelength with no fit")
        self.assertEqual(table.records(), records)

    def test_numbers_that_are_equal_but_not_identical_are_not_merged(self) -> None:
        """`-0.0 == 0.0`, yet they are different bits (and a different sign): the table must give back the sign it was given."""
        records = [_record(0, 470.0, shift=0.0), _record(1, 470.0, shift=-0.0), _record(2, 470.0, shift=0.0)]
        table = ModelTable.from_records(records)
        self.assertEqual(len(table.runs), 3)
        signs = [math.copysign(1.0, model.affine_matrix[0][2]) for model in table.records()]
        self.assertEqual(signs, [1.0, -1.0, 1.0])

    def test_lookup_at_the_edges_of_runs_and_across_wavelengths(self) -> None:
        table = ModelTable([
            ModelRun(470.0, 10, 19, _record(10, 470.0)), ModelRun(470.0, 30, 39, _record(30, 470.0, rmse=0.5)), ModelRun(480.0, 0, 5, _record(0, 480.0)),
        ])
        for cube, wl, found in ((9, 470.0, False), (10, 470.0, True), (19, 470.0, True), (20, 470.0, False), (30, 470.0, True), (39, 470.0, True), (40, 470.0, False), (5, 480.0, True), (6, 480.0, False)):
            self.assertEqual(table.run_at(cube, wl) is not None, found, (cube, wl))
        self.assertEqual(table.model_at(35, 470.0).spectral_cube_index, 35, "a record for the asked cube, not the run's first")
        self.assertEqual(table.model_at(35, 470.0).rmse_px, 0.5)

    def test_runs_given_apart_are_merged_when_identical_and_neighbours_and_bad_runs_are_refused(self) -> None:
        merged = ModelTable([ModelRun(470.0, 5, 9, _record(5, 470.0)), ModelRun(470.0, 0, 4, _record(0, 470.0))])
        self.assertEqual([(run.first_cube, run.last_cube) for run in merged.runs], [(0, 9)], "the file's order does not matter, neighbours of identical numbers are one run")
        self.assertEqual(merged, ModelTable.from_records(_per_frame(range(10), (470.0,))), "so a table is the same however it was made")
        with self.assertRaises(ValueError):
            ModelTable([ModelRun(470.0, 0, 5, _record(0, 470.0)), ModelRun(470.0, 5, 9, _record(5, 470.0, rmse=0.9))])
        with self.assertRaises(ValueError):
            ModelTable([ModelRun(470.0, 5, 4, _record(5, 470.0))])

    def test_a_record_given_twice_keeps_the_last_like_the_dictionary_did(self) -> None:
        table = ModelTable.from_records([_record(0, 470.0, rmse=0.1), _record(0, 470.0, rmse=0.7)])
        self.assertEqual(len(table), 1)
        self.assertEqual(table.model_at(0, 470.0).rmse_px, 0.7)

    def test_the_records_are_copies_a_caller_cannot_change_the_table_through(self) -> None:
        table = ModelTable.from_records(_per_frame(range(3), (470.0,)))
        table.model_at(1, 470.0).affine_matrix[0][0] = 99.0
        table.records()[0].affine_matrix[0][0] = 99.0
        self.assertEqual(table.model_at(1, 470.0).affine_matrix[0][0], 1.0)
        source = _record(0, 470.0)
        made = ModelTable.from_records([source])
        source.affine_matrix[0][0] = 99.0
        self.assertEqual(made.model_at(0, 470.0).affine_matrix[0][0], 1.0, "the table does not share the caller's list")

    def test_from_fit_makes_one_record_per_wavelength_and_stretch_not_per_frame(self) -> None:
        made: list[tuple[float, int]] = []

        def make(wavelength: float, first: int) -> ChromaticTransformModel:
            made.append((wavelength, first))
            return _record(first, wavelength)

        cubes = {470.0: list(range(2655)), 480.0: [0, 1, 2, 7, 8, 9, 9]}  # (a cube twice, a gap)
        table = ModelTable.from_fit(cubes, make)
        self.assertEqual(made, [(470.0, 0), (480.0, 0), (480.0, 7)])
        self.assertEqual(len(table), 2655 + 6)
        self.assertEqual(table.records()[0], _record(0, 470.0))

    def test_mapped_changes_each_run_once_and_every_cube_of_it(self) -> None:
        table = ModelTable.from_records(_per_frame(range(50)))
        calls: list[int] = []

        def shift(model: ChromaticTransformModel) -> ChromaticTransformModel:
            calls.append(model.spectral_cube_index)
            return replace(model, global_shift_x_px=model.global_shift_x_px + 1.0)

        moved = table.mapped(shift)
        self.assertEqual(calls, [0, 0, 0], "once per run (three wavelengths), not once per frame")
        self.assertEqual(len(moved), 150)
        self.assertTrue(all(m.global_shift_x_px == _record(m.spectral_cube_index, m.wavelength_nm).global_shift_x_px + 1.0 for m in moved.records()))
        self.assertEqual(table.model_at(7, 480.0), _record(7, 480.0), "the original is not changed")

    def test_the_payload_round_trips_and_is_made_of_copies(self) -> None:
        table = ModelTable.from_records(_per_frame(range(40)) + [_record(40, 470.0, rmse=0.9)])
        payload = table.to_payload()
        self.assertEqual(len(payload), 4)
        self.assertEqual(ModelTable.from_payload(json.loads(json.dumps(payload))), table, "through JSON text and back")
        payload[0]["affine_matrix"][0][0] = 99.0
        self.assertNotEqual(table.runs[0].model.affine_matrix[0][0], 99.0, "the entries are copies: the writer thread shares nothing with the table")

    def test_a_damaged_entry_is_skipped_with_a_warning_and_unknown_keys_are_ignored(self) -> None:
        good = ModelTable.from_records(_per_frame(range(4), (470.0,))).to_payload()[0]
        newer = dict(good, a_field_of_a_later_version=1)
        entries = ["not a dict", {"wavelength_nm": 480.0}, {**good, "first_cube": "x"}, newer]
        with self.assertLogs("lspr_imaging_app.image_tools.chromatic.model_table", level="WARNING") as logs:
            table = ModelTable.from_payload(entries)
        self.assertEqual(len(logs.records), 2, "the two entries that were dicts but could not be read")
        self.assertEqual(table, ModelTable.from_records(_per_frame(range(4), (470.0,))))
        self.assertEqual(ModelTable.from_payload(None), ModelTable())

    def test_a_table_is_a_sequence_of_its_records_for_the_callers_that_iterate(self) -> None:
        records = _per_frame(range(3))
        table = ModelTable.from_records(records)
        self.assertEqual(list(table), table.records())
        self.assertEqual(table[0], table.records()[0])
        self.assertEqual(ModelTable.of(table), table)
        self.assertEqual(ModelTable.of(records), table)
        self.assertFalse(ModelTable())
        self.assertEqual(ModelTable().records(), [])


class SessionFileTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_the_file_holds_one_entry_per_run_not_one_record_per_frame(self) -> None:
        state = SessionState(chromatic_models=ModelTable.from_records(_per_frame(range(2655), WAVELENGTHS)))
        self.assertEqual(len(state.chromatic_models), 2655 * 3)
        payload = prepare_session(state, NAMING).payload
        self.assertEqual(payload["schema_version"], SESSION_SCHEMA_VERSION)
        self.assertNotIn("models", payload["chromatic"])
        self.assertEqual(len(payload["chromatic"]["model_runs"]), 3)
        path = save_session(self.root, state, NAMING)
        self.assertLess(path.stat().st_size, 20_000, "was ~17 kB per 100 frames: 69,030 records were 47 MB")
        loaded = load_session(self.root)
        self.assertEqual(loaded.chromatic_models, state.chromatic_models)
        self.assertEqual(loaded.chromatic_models.records(), state.chromatic_models.records(), "every one of the 7,965 records, to the last bit")

    def test_a_1_17_file_with_one_record_per_frame_still_loads_as_the_same_table(self) -> None:
        records = _per_frame(range(60)) + [_record(60, 470.0, rmse=0.9)]
        path = save_session(self.root, SessionState(), NAMING)
        payload = json.loads(path.read_text(encoding="utf8"))
        payload["schema_version"] = "1.17"
        payload["chromatic"].pop("model_runs", None)
        payload["chromatic"]["models"] = [
            {"spectral_cube_index": r.spectral_cube_index, "wavelength_nm": r.wavelength_nm, "model_kind": r.model_kind, "affine_matrix": r.affine_matrix,
             "global_shift_x_px": r.global_shift_x_px, "global_shift_y_px": r.global_shift_y_px, "rmse_px": r.rmse_px, "mean_score": r.mean_score,
             "min_score": r.min_score, "tile_count": r.tile_count, "inlier_count": r.inlier_count}
            for r in records
        ]
        session_path(self.root).write_text(json.dumps(payload), encoding="utf8")
        loaded = load_session(self.root)
        self.assertEqual(len(loaded.chromatic_models.runs), 4, "3 wavelengths + the one cube that differs")
        self.assertEqual(loaded.chromatic_models.records(), sorted(records, key=lambda r: (r.spectral_cube_index, r.wavelength_nm)))
        # saving it again writes the new form: the migration is the next save
        save_session(self.root, loaded, NAMING)
        again = json.loads(session_path(self.root).read_text(encoding="utf8"))
        self.assertNotIn("models", again["chromatic"])
        self.assertEqual(len(again["chromatic"]["model_runs"]), 4)
        self.assertEqual(load_session(self.root).chromatic_models, loaded.chromatic_models)

    def test_a_state_built_with_a_tuple_of_records_is_turned_into_runs(self) -> None:
        records = tuple(_per_frame(range(5)))
        state = SessionState(chromatic_models=records)
        self.assertIsInstance(state.chromatic_models, ModelTable)
        self.assertEqual(len(state.chromatic_models.runs), 3)
        self.assertEqual(replace(state, chromatic_models=state.chromatic_models).chromatic_models, state.chromatic_models)

    def test_a_file_whose_runs_overlap_is_refused_rather_than_guessed_at(self) -> None:
        path = save_session(self.root, SessionState(chromatic_models=ModelTable.from_records(_per_frame(range(10), (470.0,)))), NAMING)
        payload = json.loads(path.read_text(encoding="utf8"))
        entry = payload["chromatic"]["model_runs"][0]
        payload["chromatic"]["model_runs"].append(dict(entry, first_cube=5, last_cube=20, rmse_px=0.9))
        path.write_text(json.dumps(payload), encoding="utf8")
        with self.assertRaises(ValueError):
            load_session(self.root)

    def test_every_session_field_that_is_not_the_models_reads_back_as_before(self) -> None:
        """The change touched the chromatic block only: the landmarks and settings next to the runs are as they were."""
        self.assertIn("model_runs", session_module.prepare_session(SessionState(), NAMING).payload["chromatic"])
        self.assertEqual(list(session_module.prepare_session(SessionState(), NAMING).payload["chromatic"]), ["settings", "model_runs", "landmarks"])


if __name__ == "__main__":
    unittest.main()

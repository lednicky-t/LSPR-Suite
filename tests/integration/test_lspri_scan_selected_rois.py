"""A scan limited to selected ROIs, and a scan file that keeps its numbers when the ROI list changes (2026-12-04, maintainer request).

The numbers are always checked against a full scan of the same inputs made from scratch: a limited run and a carried cell must be bit for bit
what that full scan gives. Real `ScanTask` and scan file, synthetic TIFF cubes (the fixture of `test_lspri_analysis_scan_task.py`).
Design: apps/LSPRi/eva/docs/scan_selection_and_carry_2026-12-04.md.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from tests._paths import ensure_repo_paths

ensure_repo_paths()

from tests.integration import test_lspri_analysis_scan_task as base  # noqa: E402
from lspr_imaging_app.analysis import scan_store  # noqa: E402
from lspr_imaging_app.analysis.scan_scope import roi_scope  # noqa: E402
from lspr_imaging_app.analysis.scan_store import BACKUP_NAME  # noqa: E402
from lspr_imaging_app.domain.roi_model import AreaRoi  # noqa: E402
from lspr_imaging_app.domain.roi_shapes import Border, Circle  # noqa: E402
from lspr_imaging_app.image_tools.background.model import BackgroundSettings  # noqa: E402

CUBES = base.CUBES


def _roi(roi_id: int, x: float, y: float) -> AreaRoi:
    return AreaRoi(roi_id, x, y, Circle(10.0), border=Border.from_ring_diameters(10.0, 14.0, 20.0))


class _Fixture(base.ScanTaskTests):
    """The scan-task fixture with background removal off, so a ROI's numbers depend on its own neighbourhood only."""

    def setUp(self) -> None:
        super().setUp()
        self.background = BackgroundSettings()
        self.path = Path(self.tmp.name) / self.id().rsplit(".", 1)[-1] / "analysis" / "scan.h5"

    def scan(self, **kwargs):
        self.finished.clear()
        self.completed.clear()
        self._run(store_path=self.path, processes=1, **kwargs)
        self.assertEqual(self.failed, [])
        return self.completed[-1]

    def stored(self):
        return scan_store.read_scan(self.path)

    def assert_rows_equal_a_full_scan(self, rows) -> None:
        stored, full = self.stored(), self._expected()
        rows = list(rows)
        for method in stored.values:
            self.assertTrue(np.array_equal(stored.values[method][:, rows], base.as_stored(full.values[method][:, rows]), equal_nan=True), method)
        self.assertTrue(np.array_equal(stored.std[:, rows], base.as_stored(full.std[:, rows]), equal_nan=True), "std")
        for name in ("n_valid", "n_nominal", "n_masked"):
            self.assertTrue(np.array_equal(getattr(stored, name)[:, rows], getattr(full, name)[:, rows]), name)


# the base class's own tests run in its own file, not again here
for _name in [n for n in dir(base.ScanTaskTests) if n.startswith("test_")]:
    setattr(_Fixture, _name, None)


class SelectedRoiScanTests(_Fixture):
    def test_a_first_scan_of_selected_rois_computes_only_those_and_a_later_update_fills_the_rest(self) -> None:
        summary = self.scan(roi_ids={2, 5})
        self.assertEqual((summary.selected, summary.rois_scanned), (2, 2))
        computed = self.stored().cell_hash != 0
        self.assertTrue(computed[:, [1, 4]].all())
        self.assertFalse(computed[:, [0, 2, 3, 5, 6, 7]].any())
        self.assert_rows_equal_a_full_scan([1, 4])
        summary = self.scan()
        self.assertEqual((summary.selected, summary.cubes), (0, CUBES))  # 6 of 8 ROIs are missing: each cube is computed whole
        self.assertTrue((self.stored().cell_hash != 0).all())
        self.assert_rows_equal_a_full_scan(range(8))

    def test_update_leaves_a_stale_roi_outside_the_selection_alone(self) -> None:
        self.scan()
        before = self.stored()
        self.rois = base._rois()
        self.rois[0].center_x += 1.5
        self.rois[5].center_x += 1.5
        summary = self.scan(roi_ids={1})
        self.assertEqual(summary.rois_scanned, 1)
        after = self.stored()
        self.assert_rows_equal_a_full_scan([0])
        self.assertTrue(np.array_equal(after.values["mean"][:, 5], before.values["mean"][:, 5], equal_nan=True))  # old numbers
        self.assertTrue(np.array_equal(after.cell_hash[:, 5], before.cell_hash[:, 5]))  # and still marked as made from the old position
        summary = self.scan(roi_ids={1})
        self.assertEqual((summary.cubes, summary.selected), (0, 1))
        self.assertEqual(self.scan().rois_scanned, 1)  # ROI 6 was still out of date
        self.assert_rows_equal_a_full_scan(range(8))

    def test_complete_scan_recomputes_the_selected_rois_in_every_cube_and_writes_no_other_row(self) -> None:
        self.scan()
        import h5py

        with h5py.File(self.path, "r+") as f:  # spoil every stored number: only what the run writes becomes right again
            f["processed/scan/value/mean"][...] = -1.0
        for selection in ({3}, {1, 2, 3, 4, 5, 6}):  # computed alone, and cut out of a whole cube
            summary = self.scan(roi_ids=selection, only_stale=False)
            self.assertEqual(summary.cubes, CUBES)
            rows = sorted(i - 1 for i in selection)
            self.assert_rows_equal_a_full_scan(rows)
            self.assertTrue((self.stored().values["mean"][:, [6, 7]] == -1.0).all())

    def test_a_selection_of_rois_that_do_not_exist_is_refused(self) -> None:
        self._run(store_path=self.path, processes=1, roi_ids={99})
        self.assertIn("selected ROIs", self.failed[0])


class RoiListChangeTests(_Fixture):
    def test_adding_a_roi_scans_only_the_new_one(self) -> None:
        self.scan()
        self.rois = base._rois() + [_roi(9, 95.0, 66.0)]
        summary = self.scan()
        self.assertTrue(summary.file_rewritten)
        self.assertEqual((summary.carried_cells, summary.rois_scanned), (8 * CUBES, 1))
        self.assertTrue(self.path.with_name(BACKUP_NAME).is_file())
        self.assert_rows_equal_a_full_scan(range(9))

    def test_deleting_a_roi_renumbers_the_rest_and_nothing_is_scanned_again(self) -> None:
        self.scan()
        survivors = [r for r in base._rois() if r.area_roi_id != 3]
        self.rois = [_roi(i + 1, r.center_x, r.center_y) for i, r in enumerate(survivors)]
        summary = self.scan()
        self.assertEqual((summary.cubes, summary.carried_cells, summary.file_rewritten), (0, 7 * CUBES, True))
        self.assertEqual(self.stored().roi_ids, tuple(range(1, 8)))
        self.assert_rows_equal_a_full_scan(range(7))

    def test_swapping_two_roi_numbers_moves_their_numbers_with_them(self) -> None:
        self.scan()
        rois = base._rois()
        first, second = rois[0], rois[6]
        self.rois = [_roi(1, second.center_x, second.center_y), *rois[1:6], _roi(7, first.center_x, first.center_y), rois[7]]
        summary = self.scan(roi_ids={2})  # even a run that looks at another ROI must not leave numbers under the wrong one
        self.assertTrue(summary.file_rewritten)
        self.assert_rows_equal_a_full_scan(range(8))

    def test_a_selected_scan_after_adding_a_roi_keeps_the_others(self) -> None:
        self.scan()
        self.rois = base._rois() + [_roi(9, 95.0, 66.0)]
        summary = self.scan(roi_ids={9})
        self.assertEqual((summary.rois_scanned, summary.selected), (1, 1))
        self.assert_rows_equal_a_full_scan(range(9))

    def test_with_background_that_cuts_out_the_rois_nothing_is_carried_and_a_selected_scan_reads_them_all_again(self) -> None:
        self.background = BackgroundSettings(flatten_background_enabled=True, flatten_background_sigma_px=10.0, flatten_background_binning=2)
        self.assertTrue(self.background.flatten_background_exclude_area_rois)
        self.scan()
        self.rois = base._rois() + [_roi(9, 95.0, 66.0)]
        summary = self.scan(roi_ids={9})
        self.assertEqual((summary.carried_cells, summary.file_rewritten), (0, True))
        self.assertEqual((summary.selected, summary.neighbours, summary.rois_scanned), (1, 8, 9))  # every ROI depends on every ROI
        self.assert_rows_equal_a_full_scan(range(9))


class CubeLimitedScanTests(_Fixture):
    """``compute_cubes`` (the scan following the Range): only those cubes are read, and the file still covers every cube."""

    def test_only_the_chosen_cubes_are_computed_and_a_later_update_fills_the_rest(self) -> None:
        summary = self.scan(compute_cubes={1})
        self.assertEqual((summary.cubes, summary.limited_cubes, summary.cubes_current), (1, 1, 0))
        computed = (self.stored().cell_hash != 0).all(axis=1)
        self.assertEqual(computed.tolist(), [i == 1 for i in range(CUBES)])
        summary = self.scan(compute_cubes={1})
        self.assertEqual((summary.cubes, summary.limited_cubes, summary.cubes_current), (0, 1, 1))
        self.assertEqual(self.scan().cubes, CUBES - 1)
        self.assert_rows_equal_a_full_scan(range(8))

    def test_a_limited_complete_scan_writes_no_other_cube(self) -> None:
        self.scan()
        import h5py

        with h5py.File(self.path, "r+") as f:
            f["processed/scan/value/mean"][...] = -1.0
        summary = self.scan(compute_cubes={0, 2}, only_stale=False, roi_ids={3})
        self.assertEqual((summary.cubes, summary.limited_cubes, summary.selected), (2, 2, 1))
        values = self.stored().values["mean"]
        self.assertTrue((values[[0, 2], 2] != -1.0).all())
        written = np.zeros(values.shape[:2], dtype=bool)
        written[[0, 2], 2] = True
        self.assertTrue((values[~written] == -1.0).all())

    def test_after_adding_a_roi_the_cubes_outside_the_range_keep_their_numbers(self) -> None:
        self.scan()
        self.rois = base._rois() + [_roi(9, 95.0, 66.0)]
        summary = self.scan(compute_cubes={1})
        self.assertEqual((summary.carried_cells, summary.cubes, summary.file_rewritten), (8 * CUBES, 1, True))
        computed = self.stored().cell_hash != 0
        self.assertTrue(computed[:, :8].all())
        self.assertEqual(computed[:, 8].tolist(), [i == 1 for i in range(CUBES)])
        self.assertEqual(self.scan().cubes, CUBES - 1)
        self.assert_rows_equal_a_full_scan(range(9))

    def test_a_range_without_any_cube_of_the_dataset_is_refused(self) -> None:
        self._run(store_path=self.path, processes=1, compute_cubes={999})
        self.assertIn("No cube in the range", self.failed[0])


def _moved(roi_index: int, x: float, y: float | None = None) -> list:
    """The fixture's ROIs (on a 25 x 24 px grid, out of reach of each other) with one of them elsewhere."""
    rois = base._rois()
    rois[roi_index] = _roi(rois[roi_index].area_roi_id, x, rois[roi_index].center_y if y is None else y)
    return rois


class AffectedNeighbourTests(_Fixture):
    """A selected scan also reads the ROIs whose ring the selected ones' edit reached (``scan_neighbours``)."""

    def assert_everything_current(self) -> None:
        summary = self.scan()
        self.assertEqual(summary.cubes, 0, "something was left out of date")
        self.assert_rows_equal_a_full_scan(range(len(self.rois)))

    def test_a_roi_moved_onto_a_neighbour_and_away_again_takes_the_neighbour_along(self) -> None:
        self.scan()
        self.rois = _moved(0, 30.0)  # ROI 1 into reach of ROI 2's ring
        summary = self.scan(roi_ids={1})
        self.assertEqual((summary.selected, summary.neighbours, summary.rois_scanned), (1, 1, 2))
        self.assert_everything_current()
        self.rois = base._rois()  # back: ROI 2's ring is out of reach now, but the file remembers where ROI 1 was
        summary = self.scan(roi_ids={1})
        self.assertEqual((summary.neighbours, summary.rois_scanned), (1, 2))
        self.assert_everything_current()

    def test_a_complete_scan_of_the_selection_takes_the_neighbour_too(self) -> None:
        self.scan()
        self.rois = _moved(0, 30.0)
        summary = self.scan(roi_ids={1}, only_stale=False)
        self.assertEqual((summary.neighbours, summary.rois_scanned, summary.cubes), (1, 2, CUBES))
        self.assert_everything_current()

    def test_a_roi_added_between_two_others_takes_both_along(self) -> None:
        self.scan()
        self.rois = base._rois() + [_roi(9, 80.0, 18.0)]  # between ROI 3 and ROI 4
        summary = self.scan(roi_ids={9})
        self.assertEqual((summary.selected, summary.neighbours, summary.rois_scanned), (1, 2, 3))
        self.assert_everything_current()

    def test_a_neighbour_that_was_never_scanned_is_not_filled_in(self) -> None:
        self.rois = _moved(0, 30.0)
        summary = self.scan(roi_ids={1})
        self.assertEqual((summary.neighbours, summary.rois_scanned), (0, 1))
        self.assertFalse((self.stored().cell_hash[:, 1:] != 0).any())

    def test_nothing_is_added_when_the_selection_itself_is_current(self) -> None:
        self.scan()
        self.rois = _moved(1, 55.0)  # ROI 2 into reach of ROI 3: neither is selected
        summary = self.scan(roi_ids={8})
        self.assertEqual((summary.cubes, summary.neighbours), (0, 0))

    def test_neighbours_stay_inside_the_cube_range(self) -> None:
        self.scan()
        self.rois = _moved(0, 30.0)
        summary = self.scan(roi_ids={1}, compute_cubes={1})
        self.assertEqual((summary.cubes, summary.neighbours), (1, 1))
        self.assertEqual(self.scan(roi_ids={1}).cubes, CUBES - 1)
        self.assert_everything_current()


class RoiStalenessTests(unittest.TestCase):
    def test_a_question_about_some_rois_sees_only_their_columns(self) -> None:
        cells = np.array([[True, False], [False, False], [False, True]])
        marks = scan_store.RoiStaleness((4, 5, 6), (1, 2), cells, frozenset({4, 5, 6}))
        self.assertEqual((marks.cubes((1,)), marks.cubes((2,)), marks.cubes(), marks.cubes(())), ({4}, {6}, {4, 6}, set()))
        self.assertEqual(marks.cubes((1, 9)), {4, 5, 6})  # a ROI the setup does not have: nothing can be vouched for
        nothing = scan_store.RoiStaleness((), (), np.zeros((0, 0), dtype=bool), frozenset({4, 5}))  # the axes differ
        self.assertEqual((nothing.cubes(), nothing.cubes((1,))), ({4, 5}, {4, 5}))

    @staticmethod
    def _column_by_column(marks: scan_store.RoiStaleness, roi_ids) -> frozenset[int]:
        """The plain definition the lookups must give: the rows where any asked column is set; every cube for an unknown ROI."""
        wanted = {int(i) for i in roi_ids}
        if not wanted <= set(marks.roi_ids):
            return marks.every_cube
        columns = [k for k, roi_id in enumerate(marks.roi_ids) if roi_id in wanted]
        return frozenset(marks.cube_indices[p] for p in np.flatnonzero(marks.cells[:, columns].any(axis=1)))

    def test_the_lookups_give_the_column_by_column_answer(self) -> None:
        """2026-12-27: `cubes` and `out_of_date_in` answer from lookups built with the answer (a question cost the setup's size before: 0.7-2.3 s
        for the Spectra of 2,000 ROIs). Random small setups, with ROIs the setup does not have, and cubes outside it."""
        rng = np.random.default_rng(7)
        for _ in range(200):
            n_cube, n_roi = int(rng.integers(0, 6)), int(rng.integers(0, 6))
            cubes = tuple(int(c) for c in rng.choice(50, n_cube, replace=False))
            rois = tuple(int(r) for r in rng.choice(np.arange(1, 20), n_roi, replace=False))
            marks = scan_store.RoiStaleness(cubes, rois, rng.random((n_cube, n_roi)) < rng.random(), frozenset(cubes) | {60, 61})
            for _ in range(10):
                asked = [int(i) for i in rng.choice(np.arange(1, 22), int(rng.integers(0, 5)))]
                self.assertEqual(marks.cubes(asked), self._column_by_column(marks, asked))
                for cube in (*marks.every_cube, 99):
                    expected = frozenset(i for i in asked if cube in self._column_by_column(marks, (i,)))
                    self.assertEqual(marks.out_of_date_in(cube, asked), expected)

    def test_the_answer_travels_from_the_check_process_with_its_lookups(self) -> None:
        import pickle

        cells = np.array([[True, False, False], [False, False, True]])
        back = pickle.loads(pickle.dumps(scan_store.RoiStaleness((4, 5), (1, 2, 3), cells, frozenset({4, 5}))))
        self.assertEqual((back.cubes((1,)), back.cubes((2,)), back.cubes((3, 1)), back.out_of_date_in(5, (1, 2, 3))), ({4}, set(), {4, 5}, {3}))


class StaleRoisTests(unittest.TestCase):
    """`ScanResultsModule.stale_rois` answers all ROIs in one pass: the same as asking `is_cube_current` about each ROI alone."""

    def setUp(self) -> None:
        from PyQt6.QtCore import QCoreApplication

        from lspr_imaging_app.analysis.scan_results import ScanResultsModule

        self.app = QCoreApplication.instance() or QCoreApplication([])
        self.results = ScanResultsModule(lambda: None)
        self.results._file = object()  # a file is open (the answer below stands for its check)

    def _one_by_one(self, cube: int, roi_ids) -> tuple[int, ...]:
        return tuple(int(i) for i in roi_ids if self.results.is_cube_current(cube, (i,)) is False)

    def test_a_sample_is_out_of_date_through_its_linked_reference_roi(self) -> None:
        cells = np.array([[False, False, True, False], [False, True, False, False]])  # cube 4: ROI 3 (a reference ROI); cube 5: ROI 2
        self.results._stale_rois = scan_store.RoiStaleness((4, 5), (1, 2, 3, 4), cells, frozenset({4, 5}))
        self.results._stale = self.results._stale_rois.cubes()
        self.results._links = {1: (3,), 2: (3,)}
        for cube in (4, 5, 6):
            for asked in ((1, 2, 3, 4), (4, 1), (9, 4), ()):
                self.assertEqual(self.results.stale_rois(cube, asked), self._one_by_one(cube, asked), (cube, asked))
        self.assertEqual(self.results.stale_rois(4, (1, 2, 3, 4)), (1, 2, 3))

    def test_without_a_roi_by_roi_answer_or_any_answer(self) -> None:
        self.results._stale, self.results._stale_rois = frozenset({4}), None  # only the whole-cube answer
        self.assertEqual((self.results.stale_rois(4, (1, 2)), self.results.stale_rois(5, (1, 2))), ((1, 2), ()))
        self.assertEqual(self.results.stale_rois(4, (2, 1)), self._one_by_one(4, (2, 1)))
        self.results._stale = None  # not known yet: nothing is said to be out of date
        self.assertEqual(self.results.stale_rois(4, (1, 2)), ())


class RoiScopeTests(unittest.TestCase):
    def test_nothing_selected_or_only_vanished_ids_means_every_roi(self) -> None:
        for selection in ((), (42,)):
            self.assertIsNone(roi_scope(selection, (1, 2, 3), lambda i: ()).roi_ids)

    def test_a_selected_sample_brings_its_linked_references(self) -> None:
        scope = roi_scope({1, 3}, (1, 2, 3, 4), {1: (4,), 3: (4,)}.__getitem__)
        self.assertEqual((scope.roi_ids, scope.selected, scope.added_references), (frozenset({1, 3, 4}), 2, 1))


class SelectedScanMessageTests(unittest.TestCase):
    def test_already_current_says_for_the_selection_after_a_selected_update(self) -> None:
        """Audit 2026-12-17 S2: the cubes left alone were current for the selected ROIs, not necessarily for every ROI."""
        from lspr_imaging_app.analysis.scan_task import ScanSummary, ScanTask, _Outcome

        task = ScanTask()
        def text(selected: int) -> str:
            summary = ScanSummary(cubes=2, frames=4, rois=8, wavelengths=3, seconds=1.0, frames_per_second=4.0, workers=0, mode="explicit",
                                  cubes_current=5, rois_scanned=2, selected=selected)
            return task._on_result(_Outcome(None, None, summary))[0]
        self.assertIn("5 cubes were already current for the selection", text(2))
        self.assertIn("5 cubes were already current", text(0))
        self.assertNotIn("for the selection", text(0))
        task.deleteLater()


if __name__ == "__main__":
    unittest.main()

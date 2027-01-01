"""The scan file's staleness check in its worker process (`analysis/scan_check_process.py`, 2026-12-01).

Pinned: the packed snapshot comes back as equal tables (keys and values); the check gives the same answer in a real worker process as on a
thread; a process that cannot be used leaves the check to the thread (with one WARNING), never without an answer. Since 2027-01-01: the cell
hashes are the ones existing files were stamped with (the faster loop changed no bit); cubes with no cell of the current recipe are out of
date without hashing, with the full comparison's answer; the previous-formula pass runs only where it can find a stamp.
"""

from __future__ import annotations

import hashlib
import pickle
import sys
import unittest
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis.scan_check_process import CheckProcess, PackedSnapshot, StoredHashes, check_staleness
    from lspr_imaging_app.analysis import scan_fingerprint
    from lspr_imaging_app.analysis.scan_fingerprint import (
        cell_hashes, previous_formula_is_the_same, recipe_digest, recipe_of, stamped_by_previous_formula,
    )
    from lspr_imaging_app.analysis.scan_store import recipes_in_rows
    from lspr_imaging_app.analysis.scan_jobs import ScanSource, _mask_ref, build_scan_plan, take_snapshot
    from lspr_imaging_app.image_tools.mask.model import MaskChange
    from tests.unit.test_lspri_rewrite_scan_jobs import H, W, _Fake, _rois
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402


def _source() -> ScanSource:
    """Four cubes, a dark frame, a ROI timeline (cube 2 moved), a persistent mask at (0, 500) on every frame of cubes 0-1, an individual one at (3, 510)."""
    app = _Fake({c: [0.0, 500.0, 510.0, 520.0] for c in range(4)}, timeline=True, rois_by_cube={2: _rois(shift=1.5)})
    app.affines[(1, 510.0)] = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, -0.25]])
    rng = np.random.default_rng(5)
    shared = MaskChange((0, 500.0), "persistent", rng.random((H, W)) > 0.9)
    single = MaskChange((3, 510.0), "individual", rng.random((H, W)) > 0.7)

    def resolve(cube, wl):
        if cube <= 1:
            return _mask_ref(shared)
        return _mask_ref(single) if (cube, wl) == (3, 510.0) else None

    return ScanSource(**{**app.source().__dict__, "resolve_mask": resolve, "frame_times_ms": lambda: {(c, w): 1000 * c + int(w) for c in range(4) for w in (500.0, 510.0, 520.0)}})


def _stored_with_cube_1_changed(snapshot) -> StoredHashes:
    plan = build_scan_plan(snapshot.source(), resolve_masks=False)
    hashes = cell_hashes(plan).copy()
    hashes[1, 0] ^= np.uint64(1)  # cube 1 was computed from other inputs
    return StoredHashes(tuple(plan.dataset_cubes), tuple(plan.roi_ids), tuple(plan.wavelength_axis_nm), hashes)


class PackedSnapshotTest(unittest.TestCase):
    def test_the_tables_come_back_equal_after_pickling(self) -> None:
        snap = take_snapshot(_source())
        back = pickle.loads(pickle.dumps(PackedSnapshot.of(snap))).unpack()
        for name in ("spectral", "paths", "masks", "times", "wavelengths", "rois_by_cube"):
            self.assertEqual(getattr(back, name), getattr(snap, name), name)
            self.assertEqual(list(getattr(back, name)), list(getattr(snap, name)), f"{name}: key order")
        for name in ("affines", "warps"):
            ours, theirs = getattr(snap, name), getattr(back, name)
            self.assertEqual(list(theirs), list(ours), name)
            for key in ours:
                np.testing.assert_array_equal(theirs[key], ours[key])
        self.assertEqual((back.chosen, back.dataset_cubes, back.timeline, back.shared_rois), (snap.chosen, snap.dataset_cubes, snap.timeline, snap.shared_rois))

    def test_the_check_of_a_packed_snapshot_answers_as_the_snapshot(self) -> None:
        snap = take_snapshot(_source())
        stored = _stored_with_cube_1_changed(snap)
        here = check_staleness(snap, stored)
        packed = check_staleness(pickle.loads(pickle.dumps(PackedSnapshot.of(snap))).unpack(), stored)
        self.assertEqual((packed.stale, packed.reason), (here.stale, here.reason))
        self.assertEqual(here.stale, frozenset({1}))


def _digest(hashes: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(hashes, dtype="<u8").tobytes(), digest_size=16).hexdigest()


class CellHashFormulaTest(unittest.TestCase):
    def test_the_hashes_are_the_ones_existing_files_were_stamped_with(self) -> None:
        # Made with the one-cell-at-a-time loop before 2027-01-01: a change here would make every stored cell out of date.
        plan = build_scan_plan(take_snapshot(_source()).source(), resolve_masks=False)
        self.assertEqual(_digest(cell_hashes(plan)), "cf56360621d647eaec1ab0f50196e083")
        self.assertEqual(_digest(cell_hashes(plan, local_masks=False)), "d5a9f2f2c8164af48e83488fe33ed828")
        self.assertEqual(int(cell_hashes(plan)[0, 0]), 16861051690756919939)

    def test_hashing_some_cubes_gives_their_rows_and_zeros_elsewhere(self) -> None:
        plan = build_scan_plan(take_snapshot(_source()).source(), resolve_masks=False)
        full, some = cell_hashes(plan), cell_hashes(plan, cubes=[3, 1])
        np.testing.assert_array_equal(some[[1, 3]], full[[1, 3]])
        self.assertTrue(np.all(some[[0, 2]] == 0))
        self.assertTrue(np.all(cell_hashes(plan, cubes=[]) == 0))


class RecipeSkipTest(unittest.TestCase):
    """A cube whose stored cells were all made with another recipe is out of date without hashing; the answer is the full comparison's."""

    def _stored(self, snapshot, recipe_of_row, digests) -> StoredHashes:
        plan = build_scan_plan(snapshot.source(), resolve_masks=False)
        hashes = cell_hashes(plan).copy()
        ids = np.repeat(np.asarray(recipe_of_row, dtype=np.int32)[:, None], hashes.shape[1], axis=1)
        hashes[ids != 1] ^= np.uint64(1)  # made with another recipe: another stamp
        hashes[1, 0] ^= np.uint64(1)  # and cube 1 from other inputs
        return StoredHashes(tuple(plan.dataset_cubes), tuple(plan.roi_ids), tuple(plan.wavelength_axis_nm), hashes, recipes_in_rows(ids), digests)

    def _current(self, snapshot) -> str:
        return recipe_digest(recipe_of(build_scan_plan(snapshot.source(), resolve_masks=False).settings)).hex()

    def test_cubes_of_another_recipe_are_not_hashed(self) -> None:
        snap = take_snapshot(_source())
        stored = self._stored(snap, [1, 1, 2, 2], {1: self._current(snap), 2: "ab" * 16})
        outcome = check_staleness(snap, stored)
        plain = check_staleness(snap, StoredHashes(stored.cube_indices, stored.roi_ids, stored.wavelength_nm, stored.cell_hash))
        self.assertEqual((outcome.hashed_cubes, plain.hashed_cubes), (2, 4))
        self.assertEqual((outcome.stale, outcome.reason), (plain.stale, plain.reason))
        self.assertEqual(outcome.stale, frozenset({1, 2, 3}))
        np.testing.assert_array_equal(outcome.rois.cells, plain.rois.cells)

    def test_every_cube_of_another_recipe_hashes_nothing(self) -> None:
        snap = take_snapshot(_source())
        stored = self._stored(snap, [2, 2, 2, 2], {2: "ab" * 16})
        outcome = check_staleness(snap, stored)
        self.assertEqual(outcome.hashed_cubes, 0)
        self.assertEqual(outcome.stale, frozenset({0, 1, 2, 3}))
        self.assertTrue(outcome.rois.cells.all())

    def test_a_recipe_whose_digest_is_not_known_is_hashed(self) -> None:
        snap = take_snapshot(_source())
        stored = self._stored(snap, [1, 1, 1, 1], {})
        outcome = check_staleness(snap, stored)
        self.assertEqual(outcome.hashed_cubes, 4)
        self.assertEqual(outcome.stale, frozenset({1}))

    def test_the_recipes_travel_to_the_process(self) -> None:
        snap = take_snapshot(_source())
        stored = self._stored(snap, [1, 1, 2, 2], {1: self._current(snap), 2: "ab" * 16})
        process = CheckProcess()
        try:
            outcome, where = process.run(snap, stored)
        finally:
            process.shutdown()
        self.assertEqual((where, outcome.hashed_cubes, outcome.stale), ("process", 2, frozenset({1, 2, 3})))


class PreviousFormulaPassTest(unittest.TestCase):
    def test_no_second_pass_when_the_two_formulas_agree(self) -> None:
        no_masks = ScanSource(**{**_source().__dict__, "resolve_mask": lambda c, w: None})
        plan = build_scan_plan(take_snapshot(no_masks).source(), resolve_masks=False)
        self.assertTrue(previous_formula_is_the_same(plan))
        current = cell_hashes(plan)
        np.testing.assert_array_equal(cell_hashes(plan, local_masks=False), current)
        stored = current ^ np.uint64(1)
        with mock.patch.object(scan_fingerprint, "cell_hashes", wraps=scan_fingerprint.cell_hashes) as spy:
            found = stamped_by_previous_formula(stored, current, plan)
        self.assertFalse(found.any())
        spy.assert_not_called()

    def test_old_stamps_are_looked_for_only_in_cubes_with_a_differing_stamp(self) -> None:
        plan = build_scan_plan(take_snapshot(_source()).source(), resolve_masks=False)
        self.assertFalse(previous_formula_is_the_same(plan))
        current, old = cell_hashes(plan), cell_hashes(plan, local_masks=False)
        stored = current.copy()
        stored[0] = old[0]  # cube 0: stamped with the previous formula
        stored[3, 2] ^= np.uint64(1)  # cube 3: one cell from other inputs
        with mock.patch.object(scan_fingerprint, "cell_hashes", wraps=scan_fingerprint.cell_hashes) as spy:
            found = stamped_by_previous_formula(stored, current, plan)
        differs = (stored != current) & (stored != 0)
        np.testing.assert_array_equal(found, differs & (stored == old))
        self.assertEqual(sorted(spy.call_args.kwargs["cubes"].tolist()), [0, 3])
        self.assertTrue(found[0][differs[0]].all())
        self.assertFalse(found[3].any())


class CheckProcessTest(unittest.TestCase):
    def test_a_real_worker_process_gives_the_threads_answer(self) -> None:
        snap = take_snapshot(_source())
        stored = _stored_with_cube_1_changed(snap)
        process = CheckProcess()
        try:
            outcome, where = process.run(snap, stored)
        finally:
            process.shutdown()
        self.assertEqual(where, "process")
        self.assertEqual((outcome.stale, outcome.reason), (frozenset({1}), ""))

    def test_a_process_that_cannot_be_used_leaves_the_check_to_the_thread(self) -> None:
        snap = take_snapshot(_source())
        stored = _stored_with_cube_1_changed(snap)
        process = CheckProcess()
        process.shutdown()
        with self.assertLogs("lspr_imaging_app.analysis.scan_check_process", level="WARNING"):
            outcome, where = process.run(snap, stored)
        self.assertEqual(where, "thread")
        self.assertEqual(outcome.stale, frozenset({1}))

    def test_a_setup_with_nothing_to_compare_raises_as_on_the_thread(self) -> None:
        snap = take_snapshot(ScanSource(**{**_source().__dict__, "rois": lambda: [], "rois_at": lambda c: [], "has_timeline": lambda: False}))
        stored = StoredHashes((0, 1, 2, 3), (), (500.0, 510.0, 520.0), np.zeros((4, 0), np.uint64))
        process = CheckProcess()
        try:
            with self.assertRaises(ValueError):
                process.run(snap, stored)
        finally:
            process.shutdown()


if __name__ == "__main__":
    unittest.main()

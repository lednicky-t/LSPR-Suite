"""The scan file's staleness check in its worker process (`analysis/scan_check_process.py`, 2026-12-01).

Pinned: the packed snapshot comes back as equal tables (keys and values); the check gives the same answer in a real worker process as on a
thread; a process that cannot be used leaves the check to the thread (with one WARNING), never without an answer.
"""

from __future__ import annotations

import pickle
import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis.scan_check_process import CheckProcess, PackedSnapshot, StoredHashes, check_staleness
    from lspr_imaging_app.analysis.scan_fingerprint import cell_hashes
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

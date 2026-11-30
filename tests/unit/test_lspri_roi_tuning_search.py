"""The compass search of ROI position tuning (`analysis/roi_tuning_search.py`): the walk of one ROI and the loop over all ROIs, with the scan and the fits stubbed.

The stubbed evaluator is an analytic bowl per ROI (the real surfaces measured 2026-11-30 were smooth single-peaked bowls), so what is tested is the search logic: it finds the
peak, never leaves the range limit, tries far fewer positions than a lattice, gives every ROI its own path, and stops when asked.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from tests._paths import ensure_repo_paths

ensure_repo_paths()

from lspr_imaging_app.analysis.roi_tuning_search import CompassSettings, CompassWalk, run_compass_search  # noqa: E402
from lspr_imaging_app.progress import Cancelled  # noqa: E402


def bowl(peak: tuple[float, float]):
    return lambda cell: -((cell[0] - peak[0]) ** 2 + (cell[1] - peak[1]) ** 2)


def walk_to_the_end(settings: CompassSettings, value) -> tuple[CompassWalk, dict]:
    """Run one walk, the caller's role played here: evaluate what is asked, name the best of everything seen."""
    walk, seen, best = CompassWalk(settings), {}, None
    for _ in range(100):
        cells = walk.next_positions(best)
        if not cells and walk.done:
            break
        seen.update({c: value(c) for c in cells})
        best = max(seen, key=lambda c: (seen[c], -abs(c[0]) - abs(c[1])))
    return walk, seen


class SettingsTests(unittest.TestCase):
    def test_stages_halve_from_the_start_factor_down_to_the_finest_step(self) -> None:
        self.assertEqual(CompassSettings().stages, (4, 2, 1))
        self.assertEqual(CompassSettings(start_factor=1).stages, (1,))
        self.assertEqual(CompassSettings(finest_step_px=0.5, max_range_px=8.0).limit, 16)

    def test_the_first_block_is_about_four_pixels_whatever_the_pitch(self) -> None:
        for pitch, steps_px in ((1.0, (4, 2, 1)), (2.0, (4, 2)), (0.5, (4, 2, 1, 0.5)), (4.0, (4,)), (3.0, (3,)), (8.0, (8,))):
            with self.subTest(pitch=pitch):
                settings = CompassSettings.for_pitch(pitch, max_range_px=32.0)
                self.assertEqual(tuple(s * settings.finest_step_px for s in settings.stages), steps_px)

    def test_a_step_larger_than_the_range_is_left_out_so_the_first_block_has_nine_positions(self) -> None:
        self.assertEqual(CompassSettings(max_range_px=3.0).stages, (2, 1))
        self.assertEqual(len(CompassWalk(CompassSettings(max_range_px=3.0)).next_positions(None)), 9)
        self.assertEqual(CompassSettings(max_range_px=1.0).stages, (1,))

    def test_a_bad_setting_is_refused(self) -> None:
        for bad in (dict(finest_step_px=0.0), dict(finest_step_px=float("nan")), dict(start_factor=3), dict(start_factor=0), dict(max_range_px=0.5)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CompassSettings(**bad)

    def test_offsets_are_in_pixels_of_the_finest_step(self) -> None:
        self.assertEqual(CompassSettings(finest_step_px=0.5).offset_px((3, -2)), (1.5, -1.0))


class WalkTests(unittest.TestCase):
    def test_the_first_block_is_the_3x3_around_the_centre_at_the_start_step_nearest_first(self) -> None:
        cells = CompassWalk(CompassSettings()).next_positions(None)
        self.assertEqual(len(cells), 9)
        self.assertEqual(cells[0], (0, 0))
        self.assertEqual(set(cells), {(x, y) for x in (-4, 0, 4) for y in (-4, 0, 4)})

    def test_it_finds_the_peak_of_a_bowl_on_the_finest_grid(self) -> None:
        for peak in ((0, 0), (3, -2), (-7, 5), (1, 1), (9, 0)):
            with self.subTest(peak=peak):
                walk, seen = walk_to_the_end(CompassSettings(), bowl(peak))
                best = max(seen, key=seen.get)
                self.assertEqual(best, peak)
                self.assertLess(len(seen), 81, "a search must try far fewer positions than the 9 x 9 lattice that covers the same +-8 px")

    def test_no_position_is_asked_twice(self) -> None:
        walk, seen = CompassWalk(CompassSettings()), set()
        best = None
        for _ in range(100):
            cells = walk.next_positions(best)
            if not cells:
                break
            self.assertFalse(seen & set(cells))
            seen.update(cells)
            best = (3, -2) if len(seen) > 20 else min(seen, key=lambda c: abs(c[0] - 3) + abs(c[1] + 2))
        self.assertTrue(walk.done)

    def test_a_peak_beyond_the_range_stops_at_the_limit(self) -> None:
        settings = CompassSettings(max_range_px=6.0)
        walk, seen = walk_to_the_end(settings, bowl((20, 0)))
        best = max(seen, key=seen.get)
        self.assertEqual(best, (6, 0))
        self.assertTrue(all(abs(c[0]) <= 6 and abs(c[1]) <= 6 for c in seen))

    def test_no_best_ends_the_walk(self) -> None:
        walk = CompassWalk(CompassSettings())
        walk.next_positions(None)
        self.assertEqual(walk.next_positions(None), [])
        self.assertTrue(walk.done)

    def test_a_walk_cannot_circle_for_ever(self) -> None:
        settings = CompassSettings(max_moves_per_stage=2)
        walk, seen = CompassWalk(settings), {}
        best = None
        for _ in range(60):
            cells = walk.next_positions(best)
            if not cells:
                break
            seen.update({c: c[0] for c in cells})  # a ramp: always better to the right
            best = max(seen, key=lambda c: c[0])
        self.assertTrue(walk.done)


def stub_search(peaks: list[tuple[float, float]], settings: CompassSettings, cancelled=None):
    """run_compass_search over ROIs whose objective is a bowl each; ``scan`` records what was asked."""
    n_rois, n_cubes, n_wl = len(peaks), 2, 3
    asked: list[np.ndarray] = []
    actives: list[np.ndarray] = []

    def value(offset, roi):  # the objective of ROI ``roi`` at an offset in px
        cell = (offset[0] / settings.finest_step_px, offset[1] / settings.finest_step_px)
        return bowl(peaks[roi])(cell)

    def scan(offsets, pass_number, progress, active):
        asked.append(offsets.copy())
        actives.append(active.copy())
        shape = (len(offsets), n_cubes, n_rois, n_wl, 2)
        mean = np.zeros(shape)
        for k in range(len(offsets)):
            for i in range(n_rois):
                mean[k, :, i] = value(offsets[k, i], i)  # the scan-level numbers carry the objective, so the stub can read it back
        return SimpleNamespace(mean=mean, std=mean * 0.0, n_valid=np.ones(shape, np.uint32), n_nominal=np.ones(shape, np.uint32), n_masked=np.zeros(shape, np.uint32),
                               seconds={"reduce": 1.0})

    def traces(scanned, real):
        out = np.full((len(real), n_rois, n_cubes), np.nan)
        out[real] = scanned.mean[:, :, :, 0, 0].transpose(0, 2, 1)[real]
        return out

    def objectives(trace_rows, offsets):
        return SimpleNamespace(values=trace_rows[:, :, 0], offsets=offsets)

    def best(obj):
        values = np.where(np.isfinite(obj.values), obj.values, -np.inf)
        return np.where(np.isfinite(obj.values).any(axis=0), np.argmax(values, axis=0), -1)

    outcome = run_compass_search(n_rois, n_cubes, n_wl, settings, scan=scan, traces=traces, objectives=objectives, best=best, cancelled=cancelled)
    stub_search.actives = actives
    return outcome, asked, best


class SearchLoopTests(unittest.TestCase):
    def test_every_roi_finds_its_own_peak_with_far_fewer_positions_than_a_lattice(self) -> None:
        peaks = [(3, -2), (-6, 4), (0, 0), (8, 8)]
        settings = CompassSettings()
        outcome, asked, best = stub_search(peaks, settings)
        values = np.where(outcome.visited, outcome.traces[:, :, 0], -np.inf)
        found = [tuple(outcome.offsets[int(np.argmax(values[:, i]))]) for i in range(len(peaks))]
        self.assertEqual(found, [tuple(map(float, p)) for p in peaks])
        per_roi = outcome.visited.sum(axis=0)
        self.assertTrue((per_roi < 40).all(), per_roi)  # a 9 x 9 lattice is 81 positions
        self.assertGreaterEqual(outcome.passes, 2)
        self.assertTrue(outcome.visited[np.flatnonzero((outcome.offsets == 0).all(axis=1))[0]].all(), "every ROI is tried at its own centre")

    def test_the_slots_of_one_pass_hold_a_shift_of_its_own_per_roi(self) -> None:
        _, asked, _ = stub_search([(3, -2), (-6, 4)], CompassSettings())
        first = asked[0]
        self.assertEqual(first.shape, (9, 2, 2))
        self.assertTrue(np.array_equal(first[:, 0], first[:, 1]))  # the first block is the same for every ROI ...
        self.assertTrue(any(not np.array_equal(a[:, 0], a[:, 1]) for a in asked[1:]))  # ... and then they part

    def test_a_roi_that_is_done_idles_at_its_own_centre_and_its_spare_numbers_are_dropped(self) -> None:
        outcome, asked, _ = stub_search([(0, 0), (8, 8)], CompassSettings())
        self.assertGreater(len(asked), 3)
        idle = np.all(asked[-1][:, 0] == 0, axis=1)
        self.assertTrue(idle.all())  # ROI 0 (peak at its centre) is finished long before ROI 1: in the last pass it only sits at its centre
        self.assertLess(outcome.visited[:, 0].sum(), outcome.visited[:, 1].sum())
        self.assertTrue(np.isnan(outcome.mean[~outcome.visited[:, 0], :, 0]).all())

    def test_the_scan_is_told_which_rois_still_look_for_positions(self) -> None:
        _, asked, _ = stub_search([(0, 0), (8, 8)], CompassSettings())
        actives = stub_search.actives
        self.assertTrue(actives[0].all())
        self.assertEqual(actives[-1].tolist(), [False, True])  # ROI 0 has finished: it is no longer scanned

    def test_a_peak_beyond_the_limit_is_flagged(self) -> None:
        outcome, _, _ = stub_search([(40, 0), (1, 1)], CompassSettings(max_range_px=8.0))
        self.assertEqual(outcome.at_limit.tolist(), [True, False])

    def test_stopping_raises_cancelled(self) -> None:
        with self.assertRaises(Cancelled):
            stub_search([(3, 3)], CompassSettings(), cancelled=lambda: True)

    def test_busy_time_is_added_over_the_passes(self) -> None:
        outcome, asked, _ = stub_search([(3, 3)], CompassSettings())
        self.assertEqual(outcome.busy["reduce"], float(len(asked)))


if __name__ == "__main__":
    unittest.main()

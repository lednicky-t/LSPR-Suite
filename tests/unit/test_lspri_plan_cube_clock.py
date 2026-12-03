"""Experiment steps on a dataset without image timestamps: counted in cubes (``plan/clock.py``, 2026-12-03). Pure."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "LSPRi" / "eva" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages" / "lspr_core" / "src"))

from lspr_core import ImagingPlan, ImagingPlanStep
from lspr_imaging_app.analysis.step_stats import StepWindow, assign_cubes, step_statistics
from lspr_imaging_app.plan import batch_edit, edits
from lspr_imaging_app.plan.clock import PlanClock, cube_position
from lspr_imaging_app.plan.state import AddedStep, PlanEditsState

CUBES = tuple(range(10))
CLOCK = PlanClock.counting_cubes(CUBES)
GRID = np.array([cube_position(c) for c in range(11)], dtype=np.float64)  # the cube starts and the end of the data
T0 = 1_700_000_000_000


def _state_with_step(first: int, end: int) -> PlanEditsState:
    return PlanEditsState(added=(AddedStep(1, cube_position(first), cube_position(end), "H2O", by_cube=True),), next_uid=2)


def _steps(state: PlanEditsState, clock: PlanClock = CLOCK):
    return edits.apply_edits(None, state, clock).steps


class CubeClockTest(unittest.TestCase):
    def test_a_step_holds_exactly_the_cubes_from_its_start_up_to_its_end(self) -> None:
        membership = assign_cubes(_steps(_state_with_step(3, 7)), *CLOCK.spans(CUBES))
        self.assertEqual(np.flatnonzero(membership.used[0]).tolist(), [3, 4, 5, 6])
        self.assertFalse(membership.partial.any())

    def test_a_first_step_is_started_split_and_merged_in_whole_cubes(self) -> None:
        state, first = edits.add_step_at((), PlanEditsState(), cube_position(2), GRID, min_length_ms=1000, by_cube=True)
        state, second = edits.add_step_at(_steps(state), state, cube_position(6), GRID, min_length_ms=1000, by_cube=True)
        steps = _steps(state)
        self.assertEqual([(s.start_unix_ms, s.end_unix_ms, s.by_cube) for s in steps], [(2000, 6000, True), (6000, 10000, True)])
        state, _ref = edits.split_step(steps, state, cube_position(4), GRID, min_length_ms=1000)
        self.assertEqual([s.duration_text for s in _steps(state)], ["2 cubes", "2 cubes", "4 cubes"])
        state = edits.unify(_steps(state), state, [0, 1, 2])
        self.assertEqual([s.duration_text for s in _steps(state)], ["8 cubes"])
        self.assertTrue(np.isnan(_steps(state)[0].duration_s))  # never a number of seconds

    def test_it_is_saved_as_cube_numbers_and_comes_back(self) -> None:
        payload = _state_with_step(3, 7).to_payload()
        self.assertEqual(payload["added"], [{"uid": 1, "start_cube": 3, "end_cube": 7, "label": "H2O"}])
        self.assertEqual(PlanEditsState.from_payload(payload), _state_with_step(3, 7))

    def test_timestamps_added_later_place_it_on_the_same_cubes_and_an_edit_saves_it_in_time(self) -> None:
        starts = [T0 + 5000 * c for c in CUBES]
        timed = PlanClock.timed(CUBES, starts, starts[-1] + 4001)
        state = _state_with_step(3, 10)  # to the end of the data
        step = _steps(state, timed)[0]
        self.assertEqual((step.start_unix_ms, step.end_unix_ms, step.by_cube), (starts[3], starts[-1] + 4001, False))
        self.assertEqual(state.added[0].by_cube, True)  # reading it changes nothing
        edited = edits.set_label(state, step, "EG")
        self.assertEqual(edited.added[0], AddedStep(1, starts[3], starts[-1] + 4001, "EG"))
        self.assertIs(edits.set_label(state, step, "H2O"), state)  # no change, nothing rewritten

    def test_a_step_placed_in_time_is_not_shown_without_timestamps_and_is_not_lost(self) -> None:
        state = PlanEditsState(added=(AddedStep(1, T0, T0 + 5000),), next_uid=2)
        applied = edits.apply_edits(None, state, CLOCK)
        self.assertEqual(applied.steps, ())
        self.assertIn("no image timestamps", applied.warnings[0])
        self.assertEqual(state.to_payload()["added"][0]["start_unix_ms"], T0)

    def test_measured_steps_are_left_out_on_the_cube_clock(self) -> None:
        plan = ImagingPlan(steps=[ImagingPlanStep(step=1, label="a", start_unix_ms=T0, end_unix_ms=T0 + 5000)])
        applied = edits.apply_edits(plan, _state_with_step(0, 4), CLOCK)
        self.assertEqual([s.is_added for s in applied.steps], [True])
        self.assertEqual(len(applied.warnings), 1)

    def test_the_drift_slope_is_per_cube_and_the_noise_is_what_a_fit_in_seconds_gives(self) -> None:
        values = (600.0 + 0.5 * np.arange(10) + np.array([0.0, 0.1, -0.1, 0.0, 0.1, -0.1, 0.0, 0.1, -0.1, 0.0]))[None, :]
        by_cube = step_statistics([1], values, assign_cubes(_steps(_state_with_step(0, 10)), *CLOCK.spans(CUBES)))
        starts = np.array([T0 + 5000 * c for c in CUBES], dtype=np.float64)
        timed_clock = PlanClock.timed(CUBES, starts, int(starts[-1]) + 5000)
        timed = step_statistics([1], values, assign_cubes(_steps(_state_with_step(0, 10), timed_clock), starts, starts + 4000))
        self.assertEqual((by_cube.slope_unit, timed.slope_unit), ("cube", "s"))
        self.assertAlmostEqual(by_cube.slope[0, 0], timed.slope[0, 0] * 5.0, places=9)  # one cube = 5 s here
        self.assertAlmostEqual(by_cube.noise[0, 0], timed.noise[0, 0], places=9)

    def test_seconds_are_refused_on_the_cube_clock(self) -> None:
        steps = _steps(_state_with_step(0, 8))
        with self.assertRaises(ValueError):
            assign_cubes(steps, *CLOCK.spans(CUBES), StepWindow(skip_start_s=2.0))
        with self.assertRaises(ValueError):
            batch_edit.plan_batch(steps, [0], batch_edit.BatchSpec(batch_edit.KIND_SHRINK, batch_edit.UNIT_TIME, 2.0), GRID, 1000)
        shrunk = batch_edit.plan_batch(steps, [0], batch_edit.BatchSpec(batch_edit.KIND_SHRINK, batch_edit.UNIT_PERCENT, 50.0), GRID, 1000)
        self.assertEqual([(c.start_unix_ms, c.end_unix_ms) for c in shrunk.changes], [(2000, 6000)])


if __name__ == "__main__":
    unittest.main()

"""Tests for the Sensorgram's helper process (`analysis/trace_pool.py`, 2026-10-24). The process is really started (Windows "spawn"), so this file takes a
few seconds; no Qt, no files. Pinned: the traces from the process equal the in-thread ones; progress and cancel; a fit error is raised to the caller, not
swallowed; a process that cannot be used falls back to computing in the calling thread, with a WARNING, and gives up for the session after a second failure;
a helper that dies is reported with its exit code; every run logs its stage times (``sensorgram.trace_run``), and asking for the times changes no trace."""

from __future__ import annotations

import logging
import os
import re
import sys
import time
import unittest
from concurrent.futures import BrokenExecutor
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_core.perf import PerfPreferences, PerfRuntime, SystemProfile, set_runtime
    from lspr_imaging_app.analysis import trace_pool
    from lspr_imaging_app.analysis.lbl_fit import END_ALL, LblFitOptions, fit_many
    from lspr_imaging_app.analysis.settings import MetricSettings
    from lspr_imaging_app.analysis.trace_fit import TraceInput, trace_from_input, traces_from_inputs
    from tests.unit.test_lspri_analysis_trace_fit import make_input
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402


def jobs(n: int = 5) -> list[tuple[int, TraceInput]]:
    return [(roi_id, make_input(n_cube=12, seed=roi_id)) for roi_id in range(1, n + 1)]


class TracePoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pool = trace_pool.TracePool()
        cls.pool.warm_up()  # the process starts once for the whole class

    @classmethod
    def tearDownClass(cls) -> None:
        cls.pool.shutdown()

    def test_the_process_gives_the_same_traces_as_this_thread(self) -> None:
        metric = MetricSettings(poly_order=4, fit_wl_min=500.0, fit_wl_max=680.0, metric_key="centroid")
        work = jobs()
        done, was_cancelled = self.pool.run(work, "absorbance", metric)
        self.assertFalse(was_cancelled)
        self.assertEqual(sorted(done), [roi_id for roi_id, _ in work])
        for roi_id, data in work:
            np.testing.assert_array_equal(done[roi_id], trace_from_input(data, "absorbance", metric))

    def test_the_template_shift_gives_the_same_traces_from_the_process(self) -> None:
        """Each ROI reaches the process whole (its reference cubes are part of its trace) and with its cube numbers, so the reference range of the settings means the same there."""
        from tests.unit.test_lspri_analysis_template_shift import make_input as template_input

        metric = MetricSettings(fit_method="template", template_first_cube=102, template_last_cube=106)
        work = [(roi_id, template_input(np.r_[np.zeros(8), np.linspace(0.0, 6.0, 12)], noise=0.0005, seed=roi_id, cube_offset=100)) for roi_id in range(1, 4)]
        with mock.patch.object(trace_pool, "TASK_ROWS", 20):  # one ROI per task
            done, was_cancelled = self.pool.run(work, "absorbance", metric)
        self.assertFalse(was_cancelled)
        for roi_id, data in work:
            np.testing.assert_array_equal(done[roi_id], trace_from_input(data, "absorbance", metric))
            self.assertTrue(np.all(np.isfinite(done[roi_id])))

    def test_a_run_in_the_process_logs_the_time_outside_the_fits(self) -> None:
        """`setup_ms` / `send_*` / `back_*` / `payload_mb` say where wall time that is not fitting goes; the clock stamps of the worker are not logged."""
        work = jobs(4)
        with mock.patch.object(trace_pool, "TASK_ROWS", 24), self.assertLogs(trace_pool.logger, logging.DEBUG) as logs:  # two ROIs per task: two tasks
            self.pool.run(work, "absorbance", MetricSettings())
        line = next(line for line in logs.output if "sensorgram.trace_run" in line)
        self.assertIn("where=process", line)
        for key in ("setup_ms=", "send_ms=", "send_max_ms=", "back_ms=", "back_max_ms=", "payload_mb=", "tasks=2 ", "pickle_one_ms=", "pickle_one_mb="):
            self.assertIn(key, line)
        self.assertNotIn("_recv", line)
        self.assertNotIn("_done", line)

    def test_the_payload_is_the_bytes_of_the_arrays_sent(self) -> None:
        chunk = jobs(2)
        expected = sum(v.nbytes for _id, data in chunk for v in (data.wavelengths, data.sample, data.reference, data.usable, data.scanned))
        expected += sum(v.nbytes for _id, data in chunk for v in (data.cube_indices, data.band, data.passband) if v is not None)
        self.assertEqual(trace_pool._payload_bytes(chunk), expected)

    def test_transfer_times_are_never_negative_and_stamps_are_not_summed(self) -> None:
        stage = {"send_ms": 0.0, "send_max_ms": 0.0, "back_ms": 0.0, "back_max_ms": 0.0, "payload_mb": 0.0, "tasks": 0.0}
        trace_pool._note_transfer(stage, 100.0, {"_recv": 100.5, "_done": 101.0}, 101.25)
        trace_pool._note_transfer(stage, 100.0, {"_recv": 99.0, "_done": 101.0}, 100.0)  # clocks that disagree: 0, not negative
        self.assertAlmostEqual(stage["send_ms"], 500.0)
        self.assertAlmostEqual(stage["back_ms"], 250.0)
        self.assertEqual(stage["tasks"], 2.0)
        total: dict[str, float] = {}
        trace_pool._add_timings(total, {"fit_ms": 2.0, "_recv": 5.0})
        trace_pool._add_timings(total, {"fit_ms": 3.0, "_recv": 6.0})
        self.assertEqual(total, {"fit_ms": 5.0})

    def test_progress_is_reported_per_task_of_several_rois(self) -> None:
        seen: list[tuple[int, int]] = []
        with mock.patch.object(trace_pool, "TASK_ROWS", 24):  # 12 cubes per ROI: two ROIs per task
            done, _ = self.pool.run(jobs(5), "absorbance", MetricSettings(), progress=lambda d, total: seen.append((d, total)))
        self.assertEqual(seen, [(2, 5), (4, 5), (5, 5)])
        self.assertEqual(len(done), 5)

    def test_the_task_size_does_not_change_the_traces(self) -> None:
        work = jobs(5)
        metric = MetricSettings(fit_method="gaussian")
        whole, _ = self.pool.run(work, "absorbance", metric)
        with mock.patch.object(trace_pool, "TASK_ROWS", 12):  # one ROI per task
            single, _ = self.pool.run(work, "absorbance", metric)
        for roi_id, _data in work:
            np.testing.assert_array_equal(whole[roi_id], single[roi_id])

    def test_a_run_logs_where_the_time_went(self) -> None:
        with self.assertLogs(trace_pool.logger, logging.DEBUG) as logs:
            self.pool.run(jobs(3), "absorbance", MetricSettings())
        line = next(line for line in logs.output if "sensorgram.trace_run" in line)
        for field in ("where=process", "rois=3", "cubes=12", "wall_ms=", "prep_ms=", "fit_ms=", "per_cube_ms=", "redo_cubes="):
            self.assertIn(field, line)

    def test_no_jobs_is_nothing(self) -> None:
        self.assertEqual(self.pool.run([], "absorbance", MetricSettings()), ({}, False))

    def test_cancel_returns_what_was_finished(self) -> None:
        work = dict(jobs(20))
        with mock.patch.object(trace_pool, "TASK_ROWS", 12):  # 20 tasks of one ROI
            done, was_cancelled = self.pool.run(list(work.items()), "absorbance", MetricSettings(), cancelled=lambda: True)  # at the first look
        self.assertTrue(was_cancelled)
        self.assertLess(len(done), 20)
        for roi_id, trace in done.items():  # whatever finished is complete and right
            np.testing.assert_array_equal(trace, trace_from_input(work[roi_id], "absorbance", MetricSettings()))

    def test_an_error_inside_a_fit_reaches_the_caller(self) -> None:
        good = make_input(n_cube=4)
        broken = TraceInput(good.wavelengths[:5], good.sample, good.reference, good.usable, good.scanned)  # shapes that do not fit together
        with self.assertRaises(Exception):
            self.pool.run([(1, broken)], "absorbance", MetricSettings())
        done, _ = self.pool.run(jobs(2), "absorbance", MetricSettings())  # and the process is still usable
        self.assertEqual(len(done), 2)

    # -- run_batches: one function over batches (the LbL fit) --

    @staticmethod
    def _lbl_batches() -> list[tuple]:
        options = LblFitOptions(end_rule=END_ALL)
        k = np.arange(20.0) - 2
        series = [(roi_id, 700 + np.where(k >= 0, roi_id * (1 - np.exp(-k / 4.0)), 0.0), np.full(20, 0.01)) for roi_id in range(1, 7)]
        return [(series[:3], options), (series[3:], options)]

    def test_batches_in_the_process_equal_this_thread_in_order(self) -> None:
        batches = self._lbl_batches()
        progress: list[tuple[int, int]] = []
        results, was_cancelled = self.pool.run_batches(fit_many, batches, progress=lambda d, t: progress.append((d, t)))
        self.assertFalse(was_cancelled)
        self.assertEqual(results, [fit_many(*b) for b in batches])
        self.assertEqual(progress, [(1, 2), (2, 2)])

    def test_batches_cancelled_and_errors_reach_the_caller(self) -> None:
        results, was_cancelled = self.pool.run_batches(fit_many, self._lbl_batches(), cancelled=lambda: True)
        self.assertTrue(was_cancelled)
        self.assertEqual(results, [])
        with self.assertRaises(ValueError):
            self.pool.run_batches(fit_many, [([(1, [1.0, 2.0], [1.0])], LblFitOptions())])  # means and sems of different lengths
        self.assertEqual(self.pool.run_batches(fit_many, []), ([], False))

    def test_batches_fall_back_to_this_thread_with_a_warning(self) -> None:
        pool = trace_pool.TracePool()
        self.addCleanup(pool.shutdown)
        with mock.patch.object(pool, "_get", side_effect=BrokenExecutor("no process")), self.assertLogs(trace_pool.logger, logging.WARNING) as logs:
            results, _ = pool.run_batches(fit_many, self._lbl_batches(), event="lbl_fit.run")
        self.assertEqual(results, [fit_many(*b) for b in self._lbl_batches()])
        self.assertIn("lbl_fit.run_fallback", "\n".join(logs.output))


GIB = 1024**3


class FanOutTests(unittest.TestCase):
    """The fits fan out over several processes (2026-11-26) with the count from `lspr_core.perf`. Pinned: the traces are identical at Fixed 1, Fixed 3 and Standard (the tasks do not
    depend on the count), a short run stays on one process (extra ones must be paid back), the memory limit holds, tuning on a simulated machine changes no trace, cancel keeps what
    finished, and the extra processes are released after idle. Real processes (Windows "spawn"), so this class takes some seconds."""

    def setUp(self) -> None:
        previous = set_runtime(None)
        self.addCleanup(set_runtime, previous)
        patch_rows = mock.patch.object(trace_pool, "TASK_ROWS", 12)  # 12 cubes per ROI: one ROI per task
        patch_rows.start()
        self.addCleanup(patch_rows.stop)
        self.work = jobs(8)
        self.metric = MetricSettings(fit_method="gaussian")

    def _pool(self, preferences: PerfPreferences, *, cores: int = 8, free_gib: float = 8.0) -> "trace_pool.TracePool":
        machine = SystemProfile(cores, max(cores // 2, 1), 16 * GIB, int(free_gib * GIB), None, "test")
        set_runtime(PerfRuntime(preferences, probe=lambda: machine))
        pool = trace_pool.TracePool()
        self.addCleanup(pool.shutdown)
        return pool

    def _run(self, pool: "trace_pool.TracePool", **kwargs):
        with self.assertLogs(trace_pool.logger, logging.DEBUG) as logs:
            done, was_cancelled = pool.run(self.work, "absorbance", self.metric, **kwargs)
        line = next(line for line in logs.output if "sensorgram.trace_run" in line)
        return done, was_cancelled, int(re.search(r"workers=(\d+)", line).group(1)), logs.output

    def _same(self, done) -> None:
        """Every ROI's trace is that of this thread to rounding: the helpers' Gaussian fit is the compiled solver (2026-12-01), this thread's the numpy one (<= ~1e-7 nm apart)."""
        self.assertEqual(sorted(done), [roi_id for roi_id, _ in self.work])
        for roi_id, data in self.work:
            np.testing.assert_allclose(done[roi_id], trace_from_input(data, "absorbance", self.metric), rtol=0.0, atol=1.0e-5)

    def test_one_three_and_standard_workers_give_identical_traces(self) -> None:
        with mock.patch.object(trace_pool, "_EXTRA_WORKER_PAYBACK_S", 0.0):  # these tasks are tiny: let every allowed process work
            used, traces = {}, {}
            for name, preferences in (
                ("one", PerfPreferences(mode="manual", manual_workers=1)),
                ("three", PerfPreferences(mode="manual", manual_workers=3)),
                ("standard", PerfPreferences()),  # 4 logical cores: every core but one = 3
            ):
                pool = self._pool(preferences, cores=4)
                done, was_cancelled, used[name], _ = self._run(pool)
                self.assertFalse(was_cancelled)
                self._same(done)
                traces[name] = done
        self.assertEqual(used, {"one": 1, "three": 3, "standard": 3})
        for name in ("three", "standard"):  # the property this test is about: the same traces at any worker count, bit for bit
            for roi_id in traces["one"]:
                np.testing.assert_array_equal(traces[name][roi_id], traces["one"][roi_id], err_msg=name)

    def test_a_short_run_stays_on_one_process_whatever_is_allowed(self) -> None:
        """The tasks are far shorter than the ~1-2 s a new process costs to start, so Fixed 3 does not start any (the default payback rule)."""
        pool = self._pool(PerfPreferences(mode="manual", manual_workers=3), cores=4)
        done, _, workers, _ = self._run(pool)
        self.assertEqual(workers, 1)
        self.assertEqual(pool._alive(pool._executor), 1)
        self._same(done)

    def test_almost_no_free_memory_gives_a_pool_of_one(self) -> None:
        with mock.patch.object(trace_pool, "_EXTRA_WORKER_PAYBACK_S", 0.0):
            pool = self._pool(PerfPreferences(), free_gib=0.2)
            done, _, workers, _ = self._run(pool)
        self.assertEqual((pool._pool_size, workers), (1, 1))
        self._same(done)

    def test_tuning_on_a_simulated_machine_changes_no_trace_and_says_what_it_did(self) -> None:
        with mock.patch.object(trace_pool, "_EXTRA_WORKER_PAYBACK_S", 0.0):
            pool = self._pool(PerfPreferences(mode="auto"), cores=4)
            done, _, workers, output = self._run(pool)
        self._same(done)
        self.assertGreaterEqual(workers, 1)
        report = next(line for line in output if "perf.run" in line)
        self.assertIn("task=sensorgram.fits", report)
        self.assertIn("mode=fixed", report)  # 8 tasks are far too few to pay back a search

    def test_cancel_keeps_what_finished_with_several_workers(self) -> None:
        with mock.patch.object(trace_pool, "_EXTRA_WORKER_PAYBACK_S", 0.0):
            pool = self._pool(PerfPreferences(mode="manual", manual_workers=3), cores=4)
            seen: list[int] = []
            done, was_cancelled, _, _ = self._run(pool, cancelled=lambda: len(seen) >= 2, progress=lambda d, total: seen.append(d))
        self.assertTrue(was_cancelled)
        self.assertGreaterEqual(len(done), 2)
        self.assertLess(len(done), 8)
        for roi_id, trace in done.items():
            np.testing.assert_allclose(trace, trace_from_input(dict(self.work)[roi_id], "absorbance", self.metric), rtol=0.0, atol=1.0e-5)  # (the helpers' compiled Gaussian solver: ~1e-7 nm from the numpy one)

    def test_the_extra_processes_are_released_after_idle_and_the_pool_still_works(self) -> None:
        with mock.patch.object(trace_pool, "_EXTRA_WORKER_PAYBACK_S", 0.0), mock.patch.object(trace_pool, "_IDLE_SHRINK_S", 0.3):
            pool = self._pool(PerfPreferences(mode="manual", manual_workers=3), cores=4)
            done, _, workers, _ = self._run(pool)
            self.assertEqual(workers, 3)
            deadline = time.monotonic() + 40.0
            while time.monotonic() < deadline:  # the timer replaces the pool by one warm process (which takes a moment to start)
                executor = pool._executor
                if executor is not None and pool._alive(executor) == 1 and pool._shrink_timer is None:
                    break
                time.sleep(0.2)
            self.assertEqual(pool._alive(pool._executor), 1)
            again, _, _, _ = self._run(pool)
        self._same(again)

    def test_a_run_that_starts_cancels_the_pending_release(self) -> None:
        with mock.patch.object(trace_pool, "_EXTRA_WORKER_PAYBACK_S", 0.0), mock.patch.object(trace_pool, "_IDLE_SHRINK_S", 600.0):
            pool = self._pool(PerfPreferences(mode="manual", manual_workers=3), cores=4)
            self._run(pool)
            first = pool._shrink_timer
            self.assertIsNotNone(first)
            self._run(pool)
            self.assertIsNot(pool._shrink_timer, first)  # the first timer was cancelled, a new one set
            self.assertTrue(first.finished.is_set())  # `Timer.cancel` sets it
        pool.shutdown()
        self.assertIsNone(pool._shrink_timer)


class GilProbeTests(unittest.TestCase):
    def test_the_summary_of_the_lags(self) -> None:
        self.assertEqual(trace_pool._summarize_lags([]), {})
        summary = trace_pool._summarize_lags([float(v) for v in range(1, 101)])  # 1..100 ms
        self.assertEqual(summary["gil_samples"], 100.0)
        self.assertEqual(summary["gil_lag_max_ms"], 100.0)
        self.assertEqual(summary["gil_stalls"], 50.0)  # 51..100 are later than 50 ms
        self.assertNotIn("gil_lag_mean_ms", summary)  # the mean only measured the system timer (see `_GilProbe`)

    def test_a_thread_hogging_the_interpreter_lock_shows_as_lag(self) -> None:
        """A thread that never lets go (a pure Python loop) makes the sleeping probe thread wait for its switch interval each time it wakes."""
        import threading

        stop = threading.Event()

        def hog() -> None:
            n = 0
            while not stop.is_set():
                n += 1

        thread = threading.Thread(target=hog, daemon=True)
        probe = trace_pool._GilProbe()
        thread.start()
        probe.start()
        time.sleep(0.4)
        summary = probe.stop()
        stop.set()
        thread.join()
        self.assertGreater(summary["gil_samples"], 3)
        self.assertGreater(summary["gil_lag_max_ms"], 1.0)  # the default switch interval is 5 ms; 1 ms leaves a wide margin for a fast machine

    def test_a_probe_stopped_at_once_does_not_raise(self) -> None:
        probe = trace_pool._GilProbe()
        probe.start()
        self.assertIsInstance(probe.stop(), dict)


class TaskSizeTests(unittest.TestCase):
    def test_a_real_sized_scan_goes_in_tasks_of_several_rois(self) -> None:
        """2655 cubes per ROI (the size of the 2026-11-26 measurements) -> 4 ROIs per task, not one message per ROI (see ``TASK_ROWS``)."""
        work = [(roi_id, make_input(n_cube=2655, seed=roi_id)) for roi_id in range(1, 11)]
        sizes = [len(chunk) for chunk in trace_pool._chunks(work)]
        self.assertEqual(sizes, [4, 4, 2])

    def test_tasks_keep_every_roi_once_in_order(self) -> None:
        work = jobs(7)
        with mock.patch.object(trace_pool, "TASK_ROWS", 24):  # 12 cubes per ROI: two per task
            flat = [roi_id for chunk in trace_pool._chunks(work) for roi_id, _ in chunk]
        self.assertEqual(flat, [roi_id for roi_id, _ in work])

    def test_a_roi_longer_than_a_task_still_gets_a_task_of_its_own(self) -> None:
        with mock.patch.object(trace_pool, "TASK_ROWS", 5):
            self.assertEqual([len(chunk) for chunk in trace_pool._chunks(jobs(3))], [1, 1, 1])


class TimingTests(unittest.TestCase):
    def test_asking_for_the_stage_times_changes_no_trace(self) -> None:
        work = [make_input(n_cube=12, seed=seed) for seed in range(1, 4)]
        metric = MetricSettings(poly_order=4)
        timings: dict[str, float] = {}
        timed = traces_from_inputs(work, "absorbance", metric, timings)
        plain = traces_from_inputs(work, "absorbance", metric)
        for a, b in zip(timed, plain):
            np.testing.assert_array_equal(a, b)
        self.assertGreater(timings["fit_ms"], 0.0)
        self.assertGreaterEqual(timings["prep_ms"], 0.0)
        self.assertGreaterEqual(timings["batches"], 1)

    def test_the_no_fit_metric_is_batched_too(self) -> None:
        """Since 2026-11-02 the "no fit" metric is read off the points in batches (`trace_fit._points_group`), not one cube at a time."""
        timings: dict[str, float] = {}
        traces_from_inputs([make_input(n_cube=12)], "absorbance", MetricSettings(fit_method="none"), timings)
        self.assertEqual(timings["per_cube_cubes"], 0)
        self.assertGreaterEqual(timings["batches"], 1)


class FallbackTests(unittest.TestCase):
    def test_a_process_that_cannot_be_used_falls_back_to_this_thread_with_a_warning(self) -> None:
        pool = trace_pool.TracePool()
        work = jobs(3)
        metric = MetricSettings()
        with mock.patch.object(pool, "_get", side_effect=BrokenExecutor("no process")), self.assertLogs(trace_pool.logger, logging.WARNING) as logs:
            done, was_cancelled = pool.run(work, "absorbance", metric)
        self.assertFalse(was_cancelled)
        for roi_id, data in work:
            np.testing.assert_array_equal(done[roi_id], trace_from_input(data, "absorbance", metric))
        self.assertTrue(any("sensorgram.pool_fallback" in line for line in logs.output))

    def test_the_run_in_this_thread_says_how_much_of_the_wall_time_it_computed(self) -> None:
        pool = trace_pool.TracePool()
        with mock.patch.object(pool, "_get", side_effect=BrokenExecutor("no process")), self.assertLogs(trace_pool.logger, logging.DEBUG) as logs:
            pool.run(jobs(3), "absorbance", MetricSettings())
        line = next(line for line in logs.output if "sensorgram.trace_run" in line)
        self.assertIn("where=thread", line)
        self.assertIn("cpu_ms=", line)

    def test_a_helper_that_dies_is_reported_with_its_exit_code(self) -> None:
        pool = trace_pool.TracePool()
        executor = pool._get()
        try:
            with self.assertRaises(BrokenExecutor):
                executor.submit(os._exit, -1073741819).result(timeout=60.0)  # what a Windows access violation looks like to the parent
            self.assertEqual(pool._exit_report(executor)["exit_codes"], "0xc0000005")
        finally:
            pool.shutdown()

    def test_the_exit_report_of_nothing_never_raises(self) -> None:
        self.assertEqual(trace_pool.TracePool()._exit_report(None), {"exit_codes": "unknown"})


    def test_after_two_failures_the_process_is_not_tried_again(self) -> None:
        pool = trace_pool.TracePool()
        with mock.patch.object(pool, "_get", side_effect=OSError("cannot start")), self.assertLogs(trace_pool.logger, logging.WARNING):
            pool.run(jobs(1), "absorbance", MetricSettings())
            pool.run(jobs(1), "absorbance", MetricSettings())
        self.assertIsNone(pool._get())  # gave up for this session
        done, _ = pool.run(jobs(2), "absorbance", MetricSettings())  # still answers, in this thread
        self.assertEqual(len(done), 2)

    def test_cancel_also_works_in_the_fallback(self) -> None:
        pool = trace_pool.TracePool()
        with mock.patch.object(pool, "_get", side_effect=BrokenExecutor("no process")), self.assertLogs(trace_pool.logger, logging.WARNING):
            done, was_cancelled = pool.run(jobs(5), "absorbance", MetricSettings(), cancelled=lambda: True)
        self.assertTrue(was_cancelled)
        self.assertEqual(done, {})

    def test_a_pool_that_was_shut_down_answers_in_this_thread(self) -> None:
        pool = trace_pool.TracePool()
        pool.shutdown()
        with self.assertLogs(trace_pool.logger, logging.WARNING):
            done, _ = pool.run(jobs(2), "absorbance", MetricSettings())
        self.assertEqual(len(done), 2)


def _stored_scan(n_cube: int = 10, n_roi: int = 4):
    """A small scan with a band that shifts over the cubes (as in the template-shift tests)."""
    from lspr_imaging_app.analysis.display_scan import display_scan_of
    from lspr_imaging_app.analysis.scan_store import StoredScan
    from tests.unit.test_lspri_analysis_template_shift import WL, band

    rng = np.random.default_rng(5)
    shifts = np.r_[np.zeros(5), np.linspace(0.0, 6.0, n_cube - 5)]
    mean = np.zeros((n_cube, n_roi, WL.size, 2))
    for r in range(n_roi):
        a = band(WL[None, :], 580.0 + shifts[:, None] * (1 + 0.2 * r)) * (1 + 0.1 * r) + rng.normal(0.0, 0.002, (n_cube, WL.size))
        mean[:, r, :, 1] = 1000.0
        mean[:, r, :, 0] = 1000.0 * 10.0 ** (-a)
    shape = (n_cube, n_roi, WL.size, 2)
    return display_scan_of(StoredScan(
        path=None, attrs={}, cube_indices=tuple(range(n_cube)), roi_ids=tuple(range(1, n_roi + 1)), wavelength_nm=tuple(WL),
        acquired_at_unix_ms=np.zeros(n_cube), values={"mean": mean}, std=np.full(shape, 5.0), n_valid=np.full(shape, 100, dtype=np.int32),
        n_nominal=np.full(shape, 110, dtype=np.int32), n_masked=np.zeros(shape, dtype=np.int32), cell_hash=np.ones((n_cube, n_roi), dtype=np.uint64),
        recipe_id=np.zeros((n_cube, n_roi), dtype=np.int32), layout_id=np.zeros((n_cube, n_roi), dtype=np.int32),
    ))


def _assert_same_spectra(case: unittest.TestCase, got, want, *, tolerance: float = 0.0) -> None:
    """The spectra of the helper process and of this thread. ``tolerance`` 0: the same bits. A Gaussian fit in the helper runs the compiled solver (2026-12-01) and in this thread the numpy one: the same
    spectra converge and the numbers agree to ~1e-7 nm, so those are compared with a tolerance."""
    case.assertEqual(len(got), len(want))
    for a, b in zip(got, want):
        fields = ("roi_id", "note", "n_missing", "metric_wavelength_nm", "metric_value", "shift_nm", "scale", "tilt")
        for field in fields:
            x, y = getattr(a, field), getattr(b, field)
            if tolerance and isinstance(x, float) and isinstance(y, float):
                case.assertAlmostEqual(x, y, delta=tolerance, msg=field)
            else:
                case.assertEqual(x, y, field)
        for name in ("wavelengths_nm", "values", "errors", "fit_wavelengths_nm", "fit_values"):
            x, y = getattr(a, name), getattr(b, name)
            if tolerance and x is not None and y is not None:
                np.testing.assert_allclose(x, y, rtol=0.0, atol=tolerance, err_msg=name)
            else:
                np.testing.assert_array_equal(x, y, err_msg=name)


class SpectraInProcessTests(unittest.TestCase):
    """The Spectra panel's fits in the helper process (2026-11-02): the same numbers as in the thread, bit for bit; the cached reference spectra
    (template shift) change nothing; a pool that is not started yet or busy with a Sensorgram run answers in the calling thread."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pool = trace_pool.TracePool()
        cls.pool.warm_up()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.pool.shutdown()

    def test_the_process_and_the_template_cache_give_the_same_spectra(self) -> None:
        from lspr_imaging_app.analysis.scan_view import SpectraRequest, compute_spectra
        from tests.unit.test_lspri_analysis_template_shift import TEMPLATE_METRIC

        stored = _stored_scan()
        metrics = (
            MetricSettings(fit_method="polynomial", poly_order=4, metric_key="maximum"),
            MetricSettings(fit_method="gaussian", metric_key="centroid"),
            TEMPLATE_METRIC,
        )
        for metric in metrics:
            templates: dict = {}
            for cube in (0, 3, 7, 9):
                request = SpectraRequest((1, 2, 3, 4, 99), cube, "absorbance", metric)  # 99: not in the file (a note, no fit)
                want = compute_spectra(stored, request)
                got = compute_spectra(stored, request, templates=templates, fit_runner=self.pool.run_spectra)
                _assert_same_spectra(self, got, want, tolerance=1.0e-6 if metric.fit_method == "gaussian" else 0.0)  # (the helper's Gaussian fit is the compiled one)
            if metric.uses_template:
                self.assertEqual(len(templates), 4)  # built once per ROI, reused for the other cubes

    def test_a_busy_or_unstarted_pool_answers_in_this_thread(self) -> None:
        from lspr_imaging_app.analysis.scan_view import SpectraRequest, compute_spectra

        stored = _stored_scan()
        request = SpectraRequest((1, 2), 6, "absorbance", MetricSettings(fit_method="polynomial", poly_order=3))
        want = compute_spectra(stored, request)
        fresh = trace_pool.TracePool()
        try:
            with mock.patch.object(fresh, "warm_up"):  # not started: no wait for the process, computed here
                _assert_same_spectra(self, compute_spectra(stored, request, fit_runner=fresh.run_spectra), want)
        finally:
            fresh.shutdown()
        self.pool._trace_runs += 1  # a Sensorgram run in progress
        try:
            with mock.patch.object(trace_pool.ProcessPoolExecutor, "submit", side_effect=AssertionError("must not use the process")):
                _assert_same_spectra(self, compute_spectra(stored, request, fit_runner=self.pool.run_spectra), want)
        finally:
            self.pool._trace_runs -= 1


def shared_jobs(n: int = 5, digest: str = "scan-1", n_cube: int = 12) -> list[tuple[int, TraceInput]]:
    """Inputs that carry a scan digest, as the app's runs do (``scan_trace.trace_input(fingerprint=True)``): the ones that go through shared memory."""
    import dataclasses

    return [(roi_id, dataclasses.replace(make_input(n_cube=n_cube, seed=roi_id), scan_digest=digest, cube_indices=np.arange(n_cube, dtype=np.int64))) for roi_id in range(1, n + 1)]


class SharedInputsTests(unittest.TestCase):
    """2026-12-01: the ROI inputs of a scan are copied into shared memory once and the helpers read them in place."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pool = trace_pool.TracePool()
        cls.pool.warm_up()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.pool.shutdown()

    def setUp(self) -> None:
        self.pool._shared.release()

    def run_logged(self, work, metric=None):
        with self.assertLogs(trace_pool.logger, logging.DEBUG) as logs:
            done, cancelled = self.pool.run(work, "absorbance", metric or MetricSettings(poly_order=4, metric_key="centroid"))
        self.assertFalse(cancelled)
        return done, next(line for line in logs.output if "sensorgram.trace_run" in line)

    def test_the_traces_from_shared_memory_equal_the_in_thread_ones(self) -> None:
        work = shared_jobs()
        metric = MetricSettings(poly_order=4, metric_key="centroid")
        done, line = self.run_logged(work, metric)
        self.assertRegex(line, r"shared=1 ")
        self.assertRegex(line, r"payload_mb=0 ")  # nothing was pickled
        for roi_id, data in work:
            np.testing.assert_array_equal(done[roi_id], trace_from_input(data, "absorbance", metric))

    def test_the_second_run_copies_nothing_and_a_new_roi_only_itself(self) -> None:
        work = shared_jobs(4)
        self.run_logged(work)
        self.assertGreater(self.pool._shared.held_bytes(), 0)
        names = self.pool._shared.names()
        _done, _second = self.run_logged(work)
        self.assertEqual(self.pool._shared.names(), names)
        self.assertEqual(self.pool._shared.published_bytes, 0)  # nothing copied again
        extra = shared_jobs(5)  # the same four ROIs and one more
        self.run_logged(extra)
        self.assertEqual(len(self.pool._shared.names()), len(names) + 1)  # one new block, the old one kept
        self.assertGreater(self.pool._shared.published_bytes, 0)
        self.assertLess(self.pool._shared.published_bytes, self.pool._shared.held_bytes())  # only the new ROI was copied

    def test_another_scan_releases_the_blocks_of_the_old_one(self) -> None:
        self.run_logged(shared_jobs(3, "scan-1"))
        old = self.pool._shared.names()
        done, _line = self.run_logged(shared_jobs(3, "scan-2"))
        self.assertTrue(set(old).isdisjoint(self.pool._shared.names()))
        self.assertEqual(sorted(done), [1, 2, 3])

    def test_inputs_without_a_digest_are_sent_pickled(self) -> None:
        work = jobs(3)  # no scan digest
        metric = MetricSettings()
        done, line = self.run_logged(work, metric)
        self.assertRegex(line, r"shared=0 ")
        self.assertEqual(self.pool._shared.held_bytes(), 0)
        for roi_id, data in work:
            np.testing.assert_array_equal(done[roi_id], trace_from_input(data, "absorbance", metric))

    def test_shared_memory_that_cannot_be_made_falls_back_to_pickling_with_a_warning(self) -> None:
        work = shared_jobs(3)
        metric = MetricSettings()
        with mock.patch.object(trace_pool.shared_memory, "SharedMemory", side_effect=OSError("no memory")), self.assertLogs(trace_pool.logger, logging.DEBUG) as logs:
            done, cancelled = self.pool.run(work, "absorbance", metric)
        self.assertFalse(cancelled)
        self.assertTrue(any("sensorgram.shared_unavailable" in line and "WARNING" in line for line in logs.output), logs.output)
        for roi_id, data in work:
            np.testing.assert_array_equal(done[roi_id], trace_from_input(data, "absorbance", metric))

    def test_over_the_limit_the_inputs_are_pickled(self) -> None:
        with mock.patch.object(trace_pool, "SHARED_LIMIT_BYTES", 1000):
            done, line = self.run_logged(shared_jobs(3))
        self.assertRegex(line, r"shared=0 ")
        self.assertEqual(sorted(done), [1, 2, 3])

    def test_the_helper_gets_read_only_views_of_the_same_numbers(self) -> None:
        work = shared_jobs(2)
        shared = trace_pool.SharedInputs()
        try:
            described = shared.describe(work)
            self.assertIsNotNone(described)
            for roi_id, data in work:
                view = trace_pool._shared_input(described[roi_id])
                for field in ("sample", "reference", "usable", "scanned", "cube_indices"):
                    np.testing.assert_array_equal(getattr(view, field), getattr(data, field))
                self.assertFalse(view.sample.flags.writeable)
                with self.assertRaises(ValueError):
                    view.sample[0, 0] = 1.0
                np.testing.assert_array_equal(view.wavelengths, data.wavelengths)
                self.assertEqual(view.scan_digest, data.scan_digest)
                del view
        finally:
            trace_pool._forget_blocks(())
            shared.release()

    def test_nothing_is_kept_after_shutdown(self) -> None:
        pool = trace_pool.TracePool()
        try:
            pool.run(shared_jobs(2), "absorbance", MetricSettings())
            self.assertGreater(pool._shared.held_bytes(), 0)
        finally:
            pool.shutdown()
        self.assertEqual(pool._shared.held_bytes(), 0)


if __name__ == "__main__":
    unittest.main()

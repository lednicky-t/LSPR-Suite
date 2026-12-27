"""Tests for the many-runs log report (`lspr_imaging_app.applog.report`, ``python -m lspr_imaging_app.applog report``).

Synthetic records only (no Qt, no app): grouping of stalls by function, the asleep filter, slow events matched with the Python stall
they overlap, the before / after split per run, and the command line over a folder of JSON Lines files.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.applog import __main__ as applog_cli
    from lspr_imaging_app.applog import report
    from lspr_imaging_app.applog.entry import LogEntry
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)


def _stall(t: float, ms: float, where: str, samples: int | None = None, watch_gap_ms: float = 100.0) -> LogEntry:
    samples = samples if samples is not None else max(int(ms / 100), 1)
    fields = {"dur_ms": ms, "samples": samples, "where": where, "stack": where, "threads": "-", "watch_gap_ms": watch_gap_ms}
    return LogEntry(seq=0, t=t, mono=t, level=10, logger="x", message="", thread="MainThread", event="gui.stall", fields=fields)


def _slow(t: float, gap_ms: float, qt_event: str, receiver: str, caller: str, cpu_ms: float | None = None) -> LogEntry:
    fields = {"gap_ms": gap_ms, "cpu_ms": gap_ms if cpu_ms is None else cpu_ms, "qt_event": qt_event, "receiver": receiver,
              "next_qt_event": "Timer", "caller": caller}
    return LogEntry(seq=0, t=t, mono=t, level=10, logger="x", message="", thread="MainThread", event="gui.slow_event", fields=fields)


def _timed(t: float, event: str, ms: float) -> LogEntry:
    return LogEntry(seq=0, t=t, mono=t, level=10, logger="x", message="", thread="MainThread", event=event, dur_ms=ms)


def _run(session: str, *entries: LogEntry) -> report.Run:
    return report.Run(session=session, version="test", seconds=60.0, entries=list(entries))


class KeyTest(unittest.TestCase):
    def test_place_key_drops_the_line_number(self) -> None:
        self.assertEqual(report.place_key("panels.roi_table.model.RoiTreeModel.parent:808"), "panels.roi_table.model.RoiTreeModel.parent")
        self.assertEqual(report.place_key("plan.x.<locals>.<genexpr>:179"), "plan.x.<locals>.<genexpr>")

    def test_caller_key_names_the_innermost_application_frame_or_the_event_loop(self) -> None:
        caller = "lspr_imaging_app.panels.sensorgram.points_toggle.PointsToggle.set_capped:41 < lspr_imaging_app.panels.x.y:3"
        self.assertEqual(report.caller_key(caller), "panels.sensorgram.points_toggle.PointsToggle.set_capped")
        self.assertEqual(report.caller_key("-"), "event loop")
        self.assertEqual(report.caller_key(""), "event loop")
        self.assertEqual(report.caller_key("lspr_imaging_app.app_rewrite.main:1189 < __main__.run:24"), "event loop")


class BuildReportTest(unittest.TestCase):
    def test_stalls_are_grouped_by_function_across_runs(self) -> None:
        runs = [
            _run("20261201-100000-1", _stall(10.0, 500, "a.b.f:10"), _stall(20.0, 700, "a.b.f:12")),
            _run("20261202-100000-2", _stall(10.0, 400, "a.b.f:10"), _stall(11.0, 900, "c.g:5")),
        ]
        built = report.build_report(runs)
        self.assertEqual(sorted(built.stalls), ["a.b.f", "c.g"])
        group = built.stalls["a.b.f"]
        self.assertEqual(group.times, [500, 700, 400])
        self.assertEqual(group.sessions, {"20261201-100000-1", "20261202-100000-2"})
        self.assertAlmostEqual(group.total, 1600)

    def test_a_stall_the_watchdog_hardly_looked_at_is_the_computer_asleep_and_left_out(self) -> None:
        asleep = _stall(50_000.0, 38_904_125, "app_rewrite.main:1185", samples=1)
        long_real = _stall(100.0, 61_196, "panels.x.redraw:264", samples=530)  # a real minute-long freeze: ~9 looks a second
        built = report.build_report([_run("20261201-100000-1", asleep, long_real)])
        self.assertEqual(list(built.stalls), ["panels.x.redraw"])
        self.assertEqual(built.asleep, [("20261201-100000-1", 38_904_125)])
        self.assertTrue(report.is_asleep(120_000, 5))
        self.assertFalse(report.is_asleep(5_000, 1))  # short and starved (interpreter lock held elsewhere): real
        self.assertFalse(report.is_asleep(120_000, None))

    def test_a_slow_event_overlapping_a_python_stall_names_that_stall(self) -> None:
        # The stall ran 9.9-10.7 s in RoiStaleness.cubes; the tooltip event "took" 10.0-10.6 s only because nothing else was delivered.
        entries = [
            _stall(10.7, 800, "analysis.scan_store.RoiStaleness.cubes:429"),
            _slow(10.6, 600, "ToolTipChange", "PointsToggle", "lspr_imaging_app.panels.sensorgram.points_toggle.PointsToggle.set_capped:41"),
            _stall(30.5, 500, "app_rewrite.main:1189"),  # Qt's own work: not a Python suspect
            _slow(30.4, 400, "Paint", "QProgressBar 'bar'", "-", cpu_ms=0),
        ]
        built = report.build_report([_run("20261201-100000-1", *entries)])
        tooltip = built.slow_events["ToolTipChange on PointsToggle from panels.sensorgram.points_toggle.PointsToggle.set_capped"]
        self.assertEqual(tooltip.in_stall, 1)
        self.assertEqual(dict(tooltip.stall_places), {"analysis.scan_store.RoiStaleness.cubes": 1})
        paint = built.slow_events["Paint on QProgressBar from event loop"]  # (the object name is dropped: one row per class)
        self.assertEqual(paint.in_stall, 0)
        self.assertEqual(paint.cpu_percent(), 0.0)

    def test_timed_sections_are_collected_by_event(self) -> None:
        built = report.build_report([_run("20261201-100000-1", _timed(1.0, "sensorgram.draw", 800), _timed(2.0, "sensorgram.draw", 200))])
        group = built.timings["sensorgram.draw"]
        self.assertEqual(group.times, [800, 200])
        self.assertEqual(group.percentile(0.5), 200)
        self.assertEqual(group.percentile(0.95), 800)


def _interaction(t: float, target: str, settled_ms: float, response_ms: float) -> LogEntry:
    fields = {"kind": "press", "target": target, "count": 1, "response_ms": response_ms, "settled_ms": settled_ms, "busy_ms": settled_ms,
              "stretches": 1, "longest_ms": settled_ms, "ended": "settled"}
    return LogEntry(seq=0, t=t, mono=t, level=10, logger="x", message="", thread="MainThread", event="gui.interaction", fields=fields)


def _drag(t: float, target: str, move_p95_ms: float, moves_per_s: float, drop_ms: float) -> LogEntry:
    fields = {"target": target, "dur_ms": 1000, "moves": 30, "moves_per_s": moves_per_s, "move_p50_ms": 10, "move_p95_ms": move_p95_ms,
              "move_max_ms": move_p95_ms, "drop_ms": drop_ms}
    return LogEntry(seq=0, t=t, mono=t, level=10, logger="x", message="", thread="MainThread", event="gui.drag", fields=fields)


class InteractionsTest(unittest.TestCase):
    def test_interactions_rank_by_the_time_over_the_instant_target(self) -> None:
        runs = [_run("20261227-100000-1",
                     *[_interaction(float(i), "ROIs > RoiTreeView", 180, 30) for i in range(10)],  # often, 80 ms over each: 0.8 s
                     _interaction(20.0, "Sensorgram > QToolButton 'Points'", 600, 600),  # once, 0.5 s over
                     _interaction(21.0, "Image > ImageView", 90, 90))]  # instant: nothing over
        text = report.report_text(runs, top=10)
        section = text.split("INTERACTIONS", 1)[1].split("DRAGS", 1)[0]
        rows = [line.strip() for line in section.splitlines()[2:] if line.strip()]
        self.assertTrue(rows[0].startswith("press ROIs > RoiTreeView"), rows)
        self.assertTrue(rows[1].startswith("press Sensorgram > QToolButton 'Points'"), rows)
        self.assertEqual(rows[0].split()[-7:], ["10", "1", "0.8", "180", "180", "180", "30"])  # n, runs, over s, p50, p95, max, first p50
        built = report.build_report(runs)
        self.assertAlmostEqual(built.interactions["press Image > ImageView"].over_target, 0.0)

    def test_inputs_during_continuous_work_are_judged_by_their_worst_single_wait(self) -> None:
        def during(t: float, target: str, **fields: object) -> LogEntry:
            entry = _interaction(t, target, 9000, 5)
            entry.fields.update(fields)  # type: ignore[union-attr]
            return entry

        runs = [_run("20261227-100000-1",
                     during(1.0, "Image > Play speed", ended="capped", longest_ms=211),  # measured to the cap
                     during(2.0, "Image > Reference ROIs", ended="next input", stretches=141, response_ms=581, longest_ms=581),  # a stream, old record
                     during(3.0, "Image > Labels", busy_before=19, settled_ms=300, stretches=2, longest_ms=40),  # Play was running before it
                     _interaction(4.0, "ROIs > Lock", 2200, 1))]  # a real slow click: stays in the main list
        built = report.build_report(runs)
        self.assertEqual(list(built.interactions), ["press ROIs > Lock"])
        self.assertEqual(built.busy_interactions["press Image > Play speed"].times, [211])
        self.assertEqual(built.busy_interactions["press Image > Reference ROIs"].times, [581])
        self.assertEqual(built.busy_interactions["press Image > Labels"].times, [40])
        text = report.report_text(runs, top=10)
        self.assertIn("INPUTS DURING CONTINUOUS WORK", text)
        self.assertFalse(report.during_continuous_work({"settled_ms": 2200, "stretches": 8, "ended": "settled", "busy_before": 0}))

    def test_drags_show_the_rate_and_slowest_move(self) -> None:
        built = report.build_report([_run("20261227-100000-1", _drag(1.0, "Image > ImageView", 40, 50, 120), _drag(5.0, "Image > ImageView", 90, 20, 300))])
        group = built.drags["Image > ImageView"]
        self.assertEqual(group.times, [40, 90])
        self.assertEqual(group.second, [50, 20])
        text = "\n".join(report._drags_text(built, top=5, details=False))
        self.assertIn("Image > ImageView", text)
        self.assertEqual(text.splitlines()[-1].split()[-5:], ["2", "1", "20", "90", "300"])  # n, runs, median moves/s, slowest p95, longest drop

    def test_split_compares_the_typical_answer_of_inputs_seen_on_both_sides(self) -> None:
        runs = [_run("20261226-100000-1", _interaction(1.0, "Sensorgram > Points", 600, 600), _interaction(2.0, "Sensorgram > Points", 640, 600)),
                _run("20261228-100000-2", _interaction(1.0, "Sensorgram > Points", 120, 100))]
        text = report.split_text(runs, "20261227", top=10)
        row = next(line for line in text if line.strip().startswith("press Sensorgram > Points"))
        self.assertEqual(row.split()[-3:], ["600", "120", "-80%"])


class SplitTest(unittest.TestCase):
    def test_time_is_per_run_counting_runs_without_the_stall(self) -> None:
        runs = [
            _run("20261226-100000-1", _stall(5.0, 1000, "x.slow:1")),
            _run("20261226-110000-2"),  # the stall did not happen here: still a run of the "before" half
            _run("20261227-150000-3", _stall(5.0, 400, "x.slow:1")),
        ]
        text = report.split_text(runs, "20261227-1400", top=10)
        self.assertIn("2 runs before, 1 after", text[0])
        row = next(line for line in text if line.strip().startswith("x.slow"))
        self.assertEqual(row.split()[1:], ["500", "400", "-20%"])

    def test_a_side_without_runs_says_so(self) -> None:
        text = report.split_text([_run("20261226-100000-1")], "20261227", top=10)
        self.assertIn("nothing to compare", text[-1])


class CommandLineTest(unittest.TestCase):
    def _write_log(self, folder: Path, session: str, records: list[dict]) -> None:
        lines = [json.dumps({"schema": "lspri-log/1", "session": session, "version": "LSPR Imaging test", "started": 100.0})]
        lines += [json.dumps(record) for record in records]
        (folder / f"lspri-{session}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_report_over_a_folder_and_last(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stall = {"t": 110.0, "mono": 1.0, "lvl": "DEBUG", "log": "x", "msg": "", "thr": "MainThread", "ev": "gui.stall",
                     "f": {"dur_ms": 900, "samples": 9, "where": "plan.bar_model.section_levels_per_step:189", "stack": "-", "watch_gap_ms": 120}}
            self._write_log(folder, "20261226-100000-1", [stall])
            self._write_log(folder, "20261227-100000-2", [])
            (folder / "notes.txt").write_text("not a log", encoding="utf-8")
            self.assertEqual([path.name for path in report.log_files([folder])],
                             ["lspri-20261226-100000-1.jsonl", "lspri-20261227-100000-2.jsonl"])

            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(applog_cli.main(["report", str(folder)]), 0)
            text = out.getvalue()
            self.assertIn("2 runs", text)
            self.assertIn("plan.bar_model.section_levels_per_step", text)
            self.assertIn("none recorded (start the app with LSPR_EVENT_TIMING=1", text)

            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(applog_cli.main(["report", str(folder), "--last", "1"]), 0)
            self.assertIn("1 runs", out.getvalue())
            self.assertNotIn("section_levels_per_step", out.getvalue())

    def test_no_logs_is_an_error_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(applog_cli.main(["report", tmp]), 1)
            self.assertIn("no log files", out.getvalue())


if __name__ == "__main__":
    unittest.main()

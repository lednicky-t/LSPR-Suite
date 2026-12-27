"""`applog.input_timing.InputTiming`: one `gui.interaction` per user input (input -> window done), one `gui.drag` per drag, and the last
input that stall records name (`applog.last_input`). No Qt: the busy stretches and waits are fed by hand with a fake clock (seconds)."""

from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.applog import last_input
    from lspr_imaging_app.applog.input_timing import KEY, PRESS, WHEEL, InputTiming
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class _Recorder:
    def __init__(self) -> None:
        self.records: list[tuple[str, dict]] = []

    def __call__(self, event: str, **fields: object) -> None:
        self.records.append((event, fields))

    def of(self, event: str) -> list[dict]:
        return [fields for name, fields in self.records if name == event]


class _Loop:
    """A fake GUI thread: `busy(start, end)` = one stretch of events between two waits."""

    def __init__(self, timing: InputTiming) -> None:
        self.timing = timing

    def busy(self, start: float, end: float) -> None:
        self.timing.event(start)
        self.timing.idle(end)

    def beats(self, start: float, end: float, every: float = 0.05) -> None:
        """The stall watchdog's beat timer: a 0.1 ms stretch every 50 ms (never part of an input)."""
        t = start
        while t < end:
            self.busy(t, t + 0.0001)
            t += every


class InteractionTest(unittest.TestCase):
    def setUp(self) -> None:
        last_input.clear()
        self.addCleanup(last_input.clear)
        self.recorder = _Recorder()
        self.timing = InputTiming(report=self.recorder)
        self.loop = _Loop(self.timing)

    def test_a_click_answered_at_once_then_a_coalesced_redraw_is_one_interaction(self) -> None:
        self.timing.event(10.0)
        self.timing.input(PRESS, "Sensorgram > QToolButton 'Points'", 10.0)
        self.timing.idle(10.040)  # the handler: 40 ms
        self.loop.beats(10.05, 10.13)
        self.loop.busy(10.140, 10.400)  # the panel's 100 ms timer fires its redraw: 260 ms, 100 ms after the handler ended
        self.loop.beats(10.45, 11.0)  # nothing else: settled once 0.3 s pass
        [record] = self.recorder.of("gui.interaction")
        self.assertEqual(record["kind"], PRESS)
        self.assertEqual(record["target"], "Sensorgram > QToolButton 'Points'")
        self.assertEqual(record["response_ms"], 40)
        self.assertEqual(record["settled_ms"], 400)
        self.assertEqual(record["busy_ms"], 300)
        self.assertEqual(record["stretches"], 2)
        self.assertEqual(record["longest_ms"], 260)
        self.assertEqual(record["ended"], "settled")

    def test_work_long_after_the_input_is_not_its_own(self) -> None:
        self.timing.event(10.0)
        self.timing.input(PRESS, "x", 10.0)
        self.timing.idle(10.010)
        self.loop.beats(10.05, 10.6)
        self.loop.busy(10.7, 11.5)  # 0.69 s after: a scan result arriving, not the click's answer
        [record] = self.recorder.of("gui.interaction")
        self.assertEqual((record["settled_ms"], record["busy_ms"], record["stretches"]), (10, 10, 1))

    def test_one_long_handler_is_the_response(self) -> None:
        self.timing.event(5.0)
        self.timing.input(KEY, "Ctrl+Z in ROIs > RoiTreeView", 5.0)
        self.timing.idle(6.2)  # 1.2 s inside the handler
        self.loop.beats(6.25, 7.0)
        [record] = self.recorder.of("gui.interaction")
        self.assertEqual((record["response_ms"], record["settled_ms"]), (1200, 1200))

    def test_the_stretch_holding_the_input_counts_from_the_input_only(self) -> None:
        self.timing.event(5.0)  # the stretch began with other events
        self.timing.input(PRESS, "x", 5.5)
        self.timing.idle(5.6)
        self.loop.beats(5.65, 6.2)
        [record] = self.recorder.of("gui.interaction")
        self.assertEqual((record["response_ms"], record["busy_ms"]), (100, 100))

    def test_the_next_input_closes_the_open_one(self) -> None:
        self.timing.event(1.0)
        self.timing.input(PRESS, "a", 1.0)
        self.timing.idle(1.05)
        self.timing.event(1.1)
        self.timing.input(PRESS, "b", 1.1)
        self.timing.idle(1.12)
        self.loop.beats(1.15, 1.6)
        first, second = self.recorder.of("gui.interaction")
        self.assertEqual((first["target"], first["ended"], first["settled_ms"]), ("a", "next input", 50))
        self.assertEqual((second["target"], second["ended"]), ("b", "settled"))

    def test_auto_repeat_and_wheel_runs_are_one_interaction(self) -> None:
        for step in range(5):
            t = 1.0 + step * 0.03
            self.timing.event(t)
            self.timing.input(WHEEL, "Image > ImageView", t, repeat=True)
            self.timing.idle(t + 0.02)
        self.loop.beats(1.2, 1.8)
        [record] = self.recorder.of("gui.interaction")
        self.assertEqual(record["count"], 5)
        self.assertEqual(record["settled_ms"], 140)  # 1.0 -> 1.14

    def test_work_that_never_lets_go_is_capped(self) -> None:
        timing = InputTiming(report=self.recorder, max_s=1.0)
        loop = _Loop(timing)
        timing.event(0.0)
        timing.input(PRESS, "Play", 0.0)
        timing.idle(0.01)
        for frame in range(40):  # Play: a 20 ms frame every 50 ms
            loop.busy(0.05 + frame * 0.05, 0.07 + frame * 0.05)
        [record] = self.recorder.of("gui.interaction")
        self.assertEqual(record["ended"], "capped")
        self.assertEqual(record["settled_ms"], 1020)  # the last stretch that began within the cap (1.00 s) counts to its end

    def test_busy_before_counts_the_work_in_the_second_before_the_input(self) -> None:
        for frame in range(30):  # Play: a 20 ms frame every 50 ms, 0.0 - 1.5 s
            self.loop.busy(frame * 0.05, frame * 0.05 + 0.02)
        self.timing.event(1.5)
        self.timing.input(PRESS, "Image > Play", 1.5)
        self.timing.idle(1.51)
        self.loop.beats(1.55, 2.0)
        self.loop.busy(4.0, 4.01)  # one stretch, 2 s before the next input: a quiet app
        self.timing.event(6.0)
        self.timing.input(PRESS, "Image > Zoom", 6.0)
        self.timing.idle(6.02)
        self.loop.beats(6.05, 6.5)
        play, zoom = self.recorder.of("gui.interaction")
        self.assertEqual(play["busy_before"], 20)  # frames ending within 0.5 - 1.5 s; the beats (0.1 ms) never count
        self.assertEqual(zoom["busy_before"], 0)

    def test_the_input_becomes_the_last_input(self) -> None:
        self.timing.event(3.0)
        self.timing.input(PRESS, "ROIs > RoiTreeView", 3.0)
        self.assertEqual(last_input.describe(3.25), "press ROIs > RoiTreeView (250 ms before)")


class DragTest(unittest.TestCase):
    def setUp(self) -> None:
        last_input.clear()
        self.addCleanup(last_input.clear)
        self.recorder = _Recorder()
        self.timing = InputTiming(report=self.recorder)

    def test_a_drag_reports_its_moves_and_how_long_each_waited(self) -> None:
        self.timing.event(0.0)
        self.timing.input(PRESS, "Image > ImageView", 0.0)
        self.timing.press("Image > ImageView", 0.0)
        self.timing.idle(0.01)
        t = 0.02
        for answer in (0.01, 0.01, 0.03, 0.08):  # four moves, each answered after `answer` s
            self.timing.event(t)
            self.timing.move(t)
            self.timing.idle(t + answer)
            t += answer + 0.01
        self.timing.event(t)
        self.timing.release(t)
        self.timing.idle(t + 0.2)  # the drop: 200 ms
        [drag] = self.recorder.of("gui.drag")
        self.assertEqual(drag["target"], "Image > ImageView")
        self.assertEqual(drag["moves"], 4)
        self.assertEqual(drag["move_p50_ms"], 10)
        self.assertEqual(drag["move_max_ms"], 80)
        self.assertEqual(drag["drop_ms"], 200)
        self.assertEqual(drag["dur_ms"], round(t * 1000))
        self.assertAlmostEqual(drag["moves_per_s"], round(4 / t, 1))

    def test_a_click_without_moves_is_not_a_drag(self) -> None:
        self.timing.event(0.0)
        self.timing.input(PRESS, "x", 0.0)
        self.timing.press("x", 0.0)
        self.timing.release(0.05)
        self.timing.idle(0.06)
        self.timing.move(0.1)  # a hover after the release
        self.assertEqual(self.recorder.of("gui.drag"), [])


if __name__ == "__main__":
    unittest.main()

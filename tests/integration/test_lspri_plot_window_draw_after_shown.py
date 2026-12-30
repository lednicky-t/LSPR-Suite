"""The floating LbL and S_bulk plot windows draw their plot after they are on the screen, never inside `show()`, and once per opening
(`panels/sensorgram/draw_after_shown.py`, `docs/lbl_window_ghost_frame_2026-12-30.md`)."""

from __future__ import annotations

import sys
import unittest

from PyQt6 import QtWidgets
from PyQt6.QtCore import QCoreApplication, QEvent

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

try:
    from lspr_imaging_app.panels.sensorgram.bulk_plot import BulkPlotWindow
    from lspr_imaging_app.panels.sensorgram.lbl_plot import LblPlotWindow
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

WINDOWS = ((LblPlotWindow, "lbl"), (BulkPlotWindow, "s_bulk"))


def _settle() -> None:
    for _ in range(10):
        QCoreApplication.processEvents()


def _counting(window) -> list[str]:
    """Record each redraw of `window` (the real redraw still runs)."""
    calls: list[str] = []
    real = window.redraw

    def counted() -> None:
        calls.append("draw")
        real()

    window.redraw = counted
    return calls


class DrawAfterShownTests(unittest.TestCase):
    def _for_each_window(self, check) -> None:
        for window_class, name in WINDOWS:
            window = window_class()
            try:
                with self.subTest(window=name):
                    check(window)
            finally:
                window.hide()
                window.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_show_does_not_draw_and_the_first_paint_is_followed_by_one_draw(self) -> None:
        def check(window) -> None:
            draws = _counting(window)
            window.show()
            self.assertEqual(draws, [])  # nothing heavy inside show(): the window comes up with its last picture
            _settle()
            self.assertEqual(draws, ["draw"])  # drawn once, after it was painted
            _settle()
            self.assertEqual(draws, ["draw"])

        self._for_each_window(check)

    def test_hidden_before_its_first_paint_draws_nothing(self) -> None:
        def check(window) -> None:
            draws = _counting(window)
            window.show()
            window.hide()
            _settle()
            self.assertEqual(draws, [])

        self._for_each_window(check)

    def test_every_opening_draws_again(self) -> None:
        def check(window) -> None:
            draws = _counting(window)
            window.show()
            _settle()
            window.hide()
            window.show()
            _settle()
            self.assertEqual(draws, ["draw", "draw"])

        self._for_each_window(check)

    def test_the_owner_hands_the_lines_on_screen_and_the_window_does_not_draw_a_second_time(self) -> None:
        """As `floating_plots._wire_window` does: `on_screen` -> the owner's update -> `set_lines`, which draws. One draw per opening, not two."""

        def check(window) -> None:
            draws = _counting(window)
            asked: list[bool] = []

            def owner_update() -> None:
                asked.append(True)
                window.set_lines([], y_label="Δλ (nm)", note="Nothing is drawn on the Sensorgram.")

            window.on_screen.connect(owner_update)
            window.show()
            self.assertEqual((asked, draws), ([], []))
            _settle()
            self.assertEqual((asked, draws), ([True], ["draw"]))
            self.assertTrue(window.status.text().startswith("Nothing is drawn on the Sensorgram."), window.status.text())  # the owner's lines (none, with its note)

        self._for_each_window(check)


if __name__ == "__main__":
    unittest.main()

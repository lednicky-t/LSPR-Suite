"""A click on a greyed-out ribbon button shows its tooltip (the reason) next to the pointer (2026-11-29, `panels/disabled_click_hint.py`).

The press is sent to the button as a real mouse event (never by screen coordinate); the tooltip call is replaced by a recorder, nothing is drawn.
"""

from __future__ import annotations

import sys
import unittest
from unittest import mock

from PyQt6 import QtWidgets
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

try:
    from lspr_imaging_app.panels import disabled_click_hint as hint
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


def press(button: QtWidgets.QWidget, which: Qt.MouseButton = Qt.MouseButton.LeftButton) -> None:
    """A mouse press on `button`, the event a user's click starts with."""
    point = QPointF(button.width() / 2, button.height() / 2)
    event = QMouseEvent(QEvent.Type.MouseButtonPress, point, button.mapToGlobal(point), which, which, Qt.KeyboardModifier.NoModifier)
    QtWidgets.QApplication.sendEvent(button, event)


class DisabledClickHintTest(unittest.TestCase):
    def setUp(self) -> None:
        self.host = QtWidgets.QWidget()
        self.off = QtWidgets.QToolButton(self.host)
        self.off.setToolTip("Needs two steps next to each other.")
        self.off.setEnabled(False)
        self.on = QtWidgets.QToolButton(self.host)
        self.on.setToolTip("Does the thing.")
        self.silent = QtWidgets.QToolButton(self.host)  # greyed out and says nothing
        self.silent.setEnabled(False)
        self.clicked: list[str] = []
        self.off.clicked.connect(lambda: self.clicked.append("off"))
        self.on.clicked.connect(lambda: self.clicked.append("on"))
        self.assertEqual(hint.explain_disabled_buttons(self.host), 3)

    def tearDown(self) -> None:
        self.host.deleteLater()

    def test_a_click_on_a_greyed_button_shows_its_tooltip_and_does_nothing_else(self) -> None:
        with mock.patch.object(hint, "QToolTip") as tip:
            press(self.off)
        tip.showText.assert_called_once()
        self.assertEqual(tip.showText.call_args.args[1], "Needs two steps next to each other.")
        self.assertEqual(tip.showText.call_args.args[4], hint.FLASH_MS)  # a few seconds, then it goes
        self.assertFalse(self.off.isEnabled())  # still greyed out
        self.assertEqual(self.clicked, [])  # and it did not act

    def test_a_working_button_a_silent_one_and_the_right_button_show_nothing(self) -> None:
        with mock.patch.object(hint, "QToolTip") as tip:
            press(self.on)
            press(self.silent)
            press(self.off, Qt.MouseButton.RightButton)
        tip.showText.assert_not_called()

    def test_calling_it_again_adds_no_second_tooltip(self) -> None:
        hint.explain_disabled_buttons(self.host)
        with mock.patch.object(hint, "QToolTip") as tip:
            press(self.off)
        self.assertEqual(tip.showText.call_count, 1)


if __name__ == "__main__":
    unittest.main()

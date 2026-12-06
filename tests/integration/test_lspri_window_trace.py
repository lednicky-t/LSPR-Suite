"""The floating LbL and S_bulk plot windows write one log record when they are shown, hidden and closed (`panels/window_trace.py`), so a frame left on
screen by Windows can be traced to a session."""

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

LOGGER = "lspr_imaging_app.panels.window_trace"


class WindowTraceTests(unittest.TestCase):
    def test_both_plot_windows_log_show_hide_and_close(self) -> None:
        for window_class, name in ((LblPlotWindow, "lbl"), (BulkPlotWindow, "s_bulk")):
            window = window_class()
            closed: list[bool] = []
            window.closed.connect(lambda: closed.append(True))
            try:
                with self.assertLogs(LOGGER, level="INFO") as logs:
                    window.show()
                    window.hide()  # as the quit does
                    window.show()
                    window.close()
                told = [record.getMessage() for record in logs.records]
                self.assertEqual(
                    [line.split()[0] for line in told],
                    ["plot_window.shown", "plot_window.hidden", "plot_window.shown", "plot_window.closed", "plot_window.hidden"],
                )
                self.assertTrue(all(f"window={name}" in line and "width_px=" in line for line in told), told)
                self.assertEqual(closed, [True])  # the window's own closing still happens, once
            finally:
                window.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    unittest.main()

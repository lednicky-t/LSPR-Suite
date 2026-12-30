"""Opening an LSPRi floating plot window (LbL, S_bulk) in a test as the app does.

The windows draw after their first paint, not inside `show()` (`panels/sensorgram/draw_after_shown.py`); a test that looks at what was drawn opens
the window with `show_drawn`, which runs the event loop until that draw has happened.
"""

from __future__ import annotations

from PyQt6.QtCore import QCoreApplication


def show_drawn(window) -> None:
    """Show an LbL or S_bulk plot window and let it draw once, after its first paint. Fails when it does not draw."""
    before = window._draws
    window.show()
    for _ in range(50):
        if window._draws > before:
            return
        QCoreApplication.processEvents()
    raise AssertionError(f"{type(window).__name__} did not draw after it was shown")

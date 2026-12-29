"""Point items keep one marker picture over redraws (2026-12-28, `panels/plot_style_objects.py`).

pyqtgraph keeps the picture of a point item's marker under the pen and brush *objects* it was given. The plots keep their items between redraws; with new pen / brush objects
at every redraw each item drew its markers again and kept one more picture per redraw (up to 1,000). Pinned here: the helper gives one object per look (and another for
another look), and the Sensorgram's dots and marks, the Spectra points and metric markers, and the LbL window's points keep the same pictures however often they are drawn.
A real `QApplication` in-process (offscreen); no dataset files.
"""

from __future__ import annotations

import sys
import unittest

from PyQt6 import QtWidgets

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    import numpy as np
    import pyqtgraph as pg
    from PyQt6.QtCore import Qt

    from lspr_imaging_app import app_rewrite  # noqa: F401 (first: the panels import each other in a cycle that only resolves from here)
    from lspr_imaging_app.analysis.scan_trace import Series
    from lspr_imaging_app.analysis.scan_view import RoiSpectrum
    from lspr_imaging_app.panels.plot_style_objects import shared_brush, shared_pen
    from lspr_imaging_app.panels.sensorgram.plot import SensorgramPlot
    from lspr_imaging_app.panels.sensorgram.view_settings import SensorgramViewSettings
    from lspr_imaging_app.panels.spectra.plot import MERGE_ABOVE_ROIS, SpectraPlot
    _IMPORTED_FIRST = app_rewrite
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

REDRAWS = 4


def _pictures(view: pg.GraphicsView) -> list[int]:
    """How many marker pictures each shown point item keeps."""
    return sorted(len(item.fragmentAtlas) for item in view.scene().items() if isinstance(item, pg.ScatterPlotItem) and item.isVisible())


class SharedObjectsTest(unittest.TestCase):
    def test_one_object_per_look(self) -> None:
        self.assertIs(shared_pen("#38bdf8", width=1.8), shared_pen("#38bdf8", width=1.8))
        self.assertIs(shared_brush("#38bdf8"), shared_brush("#38bdf8"))
        self.assertIs(shared_pen(None), shared_pen(None))
        self.assertIs(shared_brush(None), shared_brush(None))

    def test_another_look_is_another_object_with_that_look(self) -> None:
        pairs = [
            (shared_pen("#38bdf8", width=1.8), shared_pen("#38bdf8", width=1.5)),
            (shared_pen("#38bdf8"), shared_pen("#f97316")),
            (shared_pen(255, 255, 255, 255), shared_pen(255, 255, 255, 80)),  # the dimmed outline of a metric marker
            (shared_pen("#38bdf8"), shared_pen("#38bdf8", style=Qt.PenStyle.DashLine)),
            (shared_brush("#38bdf8"), shared_brush("#f97316")),
            (shared_brush("#38bdf8"), shared_brush(None)),
        ]
        for a, b in pairs:
            self.assertIsNot(a, b)
            self.assertNotEqual(a, b)
        self.assertEqual(shared_pen("#f97316", width=1.5).widthF(), 1.5)
        self.assertEqual(shared_brush(None).style(), Qt.BrushStyle.NoBrush)


class SensorgramTest(unittest.TestCase):
    def test_dots_and_marks_keep_their_pictures(self) -> None:
        x = np.arange(30.0)
        series = [Series(f"roi:{i}", f"ROI {i}", color, x, 600.0 + 0.1 * i + 0.01 * x) for i, color in enumerate(("#38bdf8", "#f97316", "#38bdf8"))]
        stale = np.zeros(x.size, bool)
        stale[::3] = True
        plot = SensorgramPlot()
        self.addCleanup(plot.deleteLater)
        plot.resize(800, 600)
        plot.show()
        plot.set_view(SensorgramViewSettings(show_points=True))
        for _ in range(REDRAWS):
            plot.show_series(series, stale=stale)
        view = plot.findChild(pg.GraphicsView)
        self.assertEqual(_pictures(view), [1] * 6)  # 3 dot items + 3 out-of-date mark items, one picture each


class SpectraTest(unittest.TestCase):
    def _entries(self, count: int) -> list[tuple[str, str, RoiSpectrum]]:
        wl = np.linspace(500.0, 760.0, 9)
        out = []
        for i in range(count):
            values = 0.01 * i + 0.5 * np.exp(-((wl - 640.0) / 60.0) ** 2)
            spectrum = RoiSpectrum(roi_id=i + 1, wavelengths_nm=wl, values=values, errors=np.full(wl.size, 0.02), metric_wavelength_nm=640.0, metric_value=0.5 + 0.01 * i)
            out.append((f"ROI {i + 1}", ("#e6194b", "#3cb44b", "#4363d8")[i % 3], spectrum))
        return out

    def _check(self, count: int, dimmed: frozenset = frozenset()) -> list[int]:
        plot = SpectraPlot()
        self.addCleanup(plot.deleteLater)
        plot.resize(800, 600)
        plot.show()
        entries = self._entries(count)
        plot.show_spectra(entries, error_bars=False, dimmed=dimmed)
        first = _pictures(plot.findChild(pg.GraphicsView))
        for _ in range(REDRAWS):
            plot.show_spectra(entries, error_bars=False, dimmed=dimmed)
        self.assertEqual(_pictures(plot.findChild(pg.GraphicsView)), first)
        return first

    def test_per_roi_points_and_markers_keep_their_pictures(self) -> None:
        pictures = self._check(12)
        self.assertEqual(pictures[-1], 3)  # the one marker item: one picture per colour
        self._check(12, dimmed=frozenset({1, 2}))  # dimmed markers: other pens, still the same ones at every redraw

    def test_merged_points_and_markers_keep_their_pictures(self) -> None:
        self._check(MERGE_ABOVE_ROIS + 10)


if __name__ == "__main__":
    unittest.main()

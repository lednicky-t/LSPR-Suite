"""The Spectra plot says why a ROI has no spectrum (2026-12-19). The status row that used to say it is hidden, so an empty plot gave no reason."""

from __future__ import annotations

import sys
import unittest

from PyQt6 import QtWidgets

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

try:
    import numpy as np

    from lspr_imaging_app import app_rewrite  # noqa: F401 (first: the panels import each other in a cycle that only resolves from here)
    from lspr_imaging_app.analysis.scan_view import RoiSpectrum
    from lspr_imaging_app.panels.spectra.panel import _empty_roi_note, _ignored_note
    from lspr_imaging_app.panels.spectra.plot import SpectraPlot
    _IMPORTED_FIRST = app_rewrite  # (pyflakes ignores noqa: the name is only here so the import above counts as used)
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


def _empty(roi_id: int, note: str) -> RoiSpectrum:
    nothing = np.empty(0)
    return RoiSpectrum(roi_id, nothing, nothing, nothing, note=note)


def _drawn(roi_id: int) -> RoiSpectrum:
    return RoiSpectrum(roi_id, np.array([500.0, 510.0]), np.array([0.1, 0.2]), np.array([0.01, 0.01]))


class EmptyRoiNoteTextTest(unittest.TestCase):
    def test_every_roi_with_a_spectrum_gives_no_note(self) -> None:
        self.assertEqual(_empty_roi_note([_drawn(1), _drawn(2)]), "")

    def test_an_empty_roi_is_named_with_its_reason_and_the_drawn_ones_are_not(self) -> None:
        text = _empty_roi_note([_drawn(1), _empty(1041, "its number changed")])
        self.assertEqual(text, "ROI 1041: its number changed")

    def test_at_most_three_reasons_and_a_count_of_the_rest(self) -> None:
        text = _empty_roi_note([_empty(i, f"why {i}") for i in range(1, 7)])
        self.assertEqual(text.splitlines(), ["ROI 1: why 1", "ROI 2: why 2", "ROI 3: why 3", "(+3 more ROIs without a spectrum)"])

    def test_an_empty_spectrum_without_a_note_says_nothing(self) -> None:
        self.assertEqual(_empty_roi_note([_empty(5, "")]), "")


class IgnoredNoteTest(unittest.TestCase):
    def test_the_plot_says_the_selected_rois_are_ignored_and_how_to_bring_them_back(self) -> None:
        self.assertIn("The selected ROI is ignored", _ignored_note(1))
        self.assertIn("The 3 selected ROIs are ignored", _ignored_note(3))
        self.assertIn("Stop ignoring", _ignored_note(3))


class PlotNoteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.plot = SpectraPlot()
        self.plot.resize(480, 320)
        self.plot.show()
        _APP.processEvents()

    def tearDown(self) -> None:
        self.plot.close()
        self.plot.deleteLater()

    def test_the_note_is_shown_inside_the_plot_and_hidden_again(self) -> None:
        self.plot.set_note("ROI 1041: its number changed")
        self.assertEqual(self.plot.note(), "ROI 1041: its number changed")
        label = self.plot._note
        self.assertTrue(label.isVisible())
        self.assertTrue(self.plot._widget.rect().contains(label.geometry()))  # wholly inside the plot, not cut off
        self.plot.set_note("")
        self.assertFalse(label.isVisible())

    def test_clearing_the_plot_clears_the_note(self) -> None:
        self.plot.set_note("a reason")
        self.plot.clear()
        self.assertEqual(self.plot.note(), "")
        self.assertFalse(self.plot._note.isVisible())

    def test_a_long_reason_wraps_inside_a_narrow_plot(self) -> None:
        self.plot.resize(260, 300)
        _APP.processEvents()
        self.plot.set_note("This ROI's number changed since the scan (ROIs were deleted or renumbered): press Update (Analysis tab).")
        label = self.plot._note
        self.assertLessEqual(label.geometry().right(), self.plot._widget.width())
        self.assertGreater(label.height(), label.fontMetrics().height())  # more than one line


if __name__ == "__main__":
    unittest.main()

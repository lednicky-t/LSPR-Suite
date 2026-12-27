"""Spectra plot with many ROIs: one item per colour on screen, one object per ROI in an SVG export (`panels/spectra/plot.py`).

The pictures are compared as numbers (rendered offscreen into an image, never shown or looked at).
"""

from __future__ import annotations

import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

from PyQt6 import QtWidgets

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

try:
    import numpy as np
    import pyqtgraph as pg
    from PyQt6.QtCore import QSize
    from PyQt6.QtGui import QImage, QPainter

    from lspr_imaging_app import app_rewrite  # noqa: F401 (first: the panels import each other in a cycle that only resolves from here)
    from lspr_imaging_app.analysis.scan_view import RoiSpectrum
    from lspr_imaging_app.panels import plot_export_button as export_module
    from lspr_imaging_app.panels.plot_export_button import PlotExportButton
    from lspr_imaging_app.panels.spectra import plot as plot_module
    from lspr_imaging_app.panels.spectra.plot import MERGE_ABOVE_ROIS, SpectraPlot
    from lspr_imaging_app.panels.svg_layers import write_layered_svg
    _IMPORTED_FIRST = app_rewrite  # (pyflakes ignores noqa: the name is only here so the import above counts as used)
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

SVG = "{http://www.w3.org/2000/svg}"
INKSCAPE = "{http://www.inkscape.org/namespaces/inkscape}"
WL = np.linspace(500.0, 760.0, 9)
FIT_X = np.linspace(500.0, 760.0, 60)
COLOURS = ("#e6194b", "#3cb44b", "#4363d8")


def _entries(count: int, *, gap: float = 1.0, missing: bool = False) -> list[tuple[str, str, RoiSpectrum]]:
    """``count`` ROIs in three colours, each spectrum ``gap`` above the last (1.0: no two touch); ``missing``: a NaN inside every spectrum."""
    out = []
    for i in range(count):
        values = gap * i + 0.5 * np.exp(-((WL - 640.0) / 60.0) ** 2)
        if missing:
            values = values.copy()
            values[4] = np.nan
        spectrum = RoiSpectrum(
            roi_id=i + 1, wavelengths_nm=WL, values=values, errors=np.full(WL.size, 0.02), fit_wavelengths_nm=FIT_X,
            fit_values=gap * i + 0.5 * np.exp(-((FIT_X - 640.0) / 60.0) ** 2), metric_wavelength_nm=640.0, metric_value=gap * i + 0.5,
        )
        out.append((f"ROI {i + 1}", COLOURS[i % 3], spectrum))
    return out


def _picture(plot: SpectraPlot) -> np.ndarray:
    image = QImage(QSize(plot.width(), plot.height()), QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    plot.render(painter)
    painter.end()
    pointer = image.constBits()
    pointer.setsize(image.sizeInBytes())
    return np.frombuffer(pointer, dtype=np.uint8).reshape(image.height(), image.bytesPerLine())[:, : image.width() * 4].copy()


def _assert_same_picture(case: unittest.TestCase, merged: np.ndarray, per_roi: np.ndarray) -> None:
    """The same shapes in the same colours. Not bit for bit: Qt smooths the last pixel of a curve that ends inside a longer path a little
    differently from one that ends its own path, and places a few point symbols a fraction of a pixel apart (seen: 112 of ~60,000 drawn
    pixels at the curves' ends, ~340 at symbols, for 60 ROIs). So: every colour covers the same number of pixels to within 1 %, and the
    pixels that differ are few and each next to a pixel drawn in both pictures."""
    background = merged[0, 0:4]
    pixels_a, pixels_b = merged.reshape(merged.shape[0], -1, 4), per_roi.reshape(per_roi.shape[0], -1, 4)
    drawn_a = np.any(np.abs(pixels_a.astype(int) - background) > 8, axis=2)
    drawn_b = np.any(np.abs(pixels_b.astype(int) - background) > 8, axis=2)
    case.assertGreater(drawn_a.sum(), 5000, "something is drawn")
    for colour in COLOURS:
        bgra = np.array([int(colour[5:7], 16), int(colour[3:5], 16), int(colour[1:3], 16)])
        count_a = int(np.all(np.abs(pixels_a[..., :3].astype(int) - bgra) < 40, axis=2).sum())
        count_b = int(np.all(np.abs(pixels_b[..., :3].astype(int) - bgra) < 40, axis=2).sum())
        case.assertGreater(count_b, 100, colour)
        case.assertLessEqual(abs(count_a - count_b), 0.01 * count_b, f"{colour}: {count_a} vs {count_b} pixels")
    differing = np.any(np.abs(pixels_a.astype(int) - pixels_b.astype(int)) > 8, axis=2)
    case.assertLess(differing.sum(), 0.02 * drawn_b.sum())
    both = drawn_a & drawn_b
    near = both.copy()
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        near |= np.roll(np.roll(both, dy, axis=0), dx, axis=1)
    case.assertFalse(np.any(differing & ~near), "no difference away from what both pictures draw")


def _plot() -> SpectraPlot:
    plot = SpectraPlot()
    plot.resize(700, 1400)
    return plot


class MergedDrawingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.plot = _plot()

    def tearDown(self) -> None:
        self.plot.deleteLater()

    def _shown(self) -> list:
        return [item for item in self.plot._items if item.isVisible()]

    def test_up_to_the_threshold_every_roi_has_its_own_items(self) -> None:
        self.plot.show_spectra(_entries(MERGE_ABOVE_ROIS), error_bars=True)
        self.assertFalse(self.plot._merged)
        self.assertEqual(len(self._shown()), 3 * MERGE_ABOVE_ROIS + 1)  # points, error bars, fit per ROI; one item with every marker

    def test_above_the_threshold_one_item_per_colour_and_kind(self) -> None:
        self.plot.show_spectra(_entries(MERGE_ABOVE_ROIS + 10), error_bars=True)
        self.assertTrue(self.plot._merged)
        kinds = [type(item) for item in self._shown()]
        self.assertEqual(kinds.count(pg.PlotDataItem), 3)
        self.assertEqual(kinds.count(pg.ErrorBarItem), 3)
        self.assertEqual(kinds.count(pg.PlotCurveItem), 3)
        self.assertEqual(kinds.count(pg.ScatterPlotItem), 1)
        marker = self.plot._marker
        self.assertEqual(sorted(int(p) for p in marker.data["data"]), list(range(1, MERGE_ABOVE_ROIS + 11)), "every ROI keeps its clickable marker")

    def test_a_merged_item_holds_its_rois_with_a_gap_between_two(self) -> None:
        entries = _entries(MERGE_ABOVE_ROIS + 10)
        self.plot.show_spectra(entries, error_bars=False)
        red = [s for _n, colour, s in entries if colour == COLOURS[0]]
        points = next(i for i in self._shown() if isinstance(i, pg.PlotDataItem) and i.opts["symbolBrush"].color().name() == COLOURS[0])
        x, y = points.getData()
        self.assertEqual(x.size, len(red) * WL.size + len(red) - 1)
        breaks = np.flatnonzero(np.isnan(y))
        np.testing.assert_array_equal(breaks, np.arange(1, len(red)) * (WL.size + 1) - 1)
        np.testing.assert_array_equal(y[: WL.size], red[0].values)
        self.assertEqual(points.opts["connect"], "finite")

    def test_out_of_date_rois_get_items_of_their_own_drawn_faint(self) -> None:
        entries = _entries(MERGE_ABOVE_ROIS + 10)
        self.plot.show_spectra(entries, error_bars=False, dimmed={1, 4})  # both red
        fits = [i for i in self._shown() if isinstance(i, pg.PlotCurveItem)]
        alphas = sorted(i.opts["pen"].color().alpha() for i in fits)
        self.assertEqual(alphas, [plot_module._DIM_ALPHA, 255, 255, 255])

    def test_the_merged_picture_is_the_per_roi_picture(self) -> None:
        entries = _entries(MERGE_ABOVE_ROIS + 10)
        self.plot.show_spectra(entries, error_bars=True)
        merged = _picture(self.plot)
        with mock.patch.object(plot_module, "MERGE_ABOVE_ROIS", 10**6):
            per_roi_plot = _plot()
            per_roi_plot.show_spectra(entries, error_bars=True)
            self.assertFalse(per_roi_plot._merged)
            per_roi = _picture(per_roi_plot)
            per_roi_plot.deleteLater()
        _assert_same_picture(self, merged, per_roi)  # no two spectra touch, so the order of drawing cannot show

    def test_a_missing_value_leaves_the_same_gap_as_drawn_per_roi(self) -> None:
        entries = _entries(MERGE_ABOVE_ROIS + 10, missing=True)
        self.plot.show_spectra(entries, error_bars=False)
        merged = _picture(self.plot)
        with mock.patch.object(plot_module, "MERGE_ABOVE_ROIS", 10**6):
            per_roi_plot = _plot()
            per_roi_plot.show_spectra(entries, error_bars=False)
            per_roi = _picture(per_roi_plot)
            per_roi_plot.deleteLater()
        _assert_same_picture(self, merged, per_roi)
        x, y = next(i for i in self.plot._items if isinstance(i, pg.PlotDataItem)).getData()
        self.assertEqual(int(np.isnan(y).sum()), 20 + 19, "a gap per missing value and one between two ROIs")

    def test_fewer_rois_again_draws_per_roi_and_hides_the_merged_items(self) -> None:
        self.plot.show_spectra(_entries(MERGE_ABOVE_ROIS + 10), error_bars=False)
        self.plot.show_spectra(_entries(3), error_bars=False)
        self.assertFalse(self.plot._merged)
        self.assertEqual(len(self._shown()), 3 + 3 + 1)
        hidden = [i for i in self.plot.plot_item().getViewBox().addedItems if isinstance(i, pg.PlotDataItem) and not i.isVisible()]
        self.assertGreaterEqual(len(hidden), 3, "the merged items are kept, hidden, for the next time")


class SvgExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.plot = _plot()
        self.entries = _entries(MERGE_ABOVE_ROIS + 10)
        self.plot.show_spectra(self.entries, error_bars=True)
        self.folder = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.plot.deleteLater()
        self.folder.cleanup()

    def _groups(self, path: Path) -> dict[str, list[str]]:
        root = ET.parse(path).getroot()
        layers = {g.get(INKSCAPE + "label"): g for g in root.iter(SVG + "g") if g.get(INKSCAPE + "groupmode") == "layer"}
        return {name: [g.get(INKSCAPE + "label") for g in layers[name]] for name in ("Spectra", "Fits", "Error bars") if name in layers}

    def test_inside_the_scope_every_roi_is_one_named_object_in_the_shared_layers(self) -> None:
        path = Path(self.folder.name) / "spectra.svg"
        with self.plot.drawn_per_roi():
            write_layered_svg(self.plot.plot_item(), path, self.plot.export_parts(), "t")
        names = [name for name, _colour, _s in self.entries]
        groups = self._groups(path)
        for layer in ("Spectra", "Fits", "Error bars"):
            self.assertEqual(sorted(groups[layer]), sorted(names), layer)
        text = path.read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r'inkscape:label="Markers"', text)), 1, "the markers stay one object")

    def test_the_screen_comes_back_as_it_was(self) -> None:
        view_box = self.plot.plot_item().getViewBox()
        view_box.setRange(xRange=(560.0, 700.0), yRange=(3.0, 20.0), padding=0.0)  # the user zoomed in
        view = view_box.viewRange()
        shown = [item for item in self.plot._items if item.isVisible()]
        children = len(view_box.childGroup.childItems())
        before = _picture(self.plot)  # the same item drawn again gives the same pixels: this one is compared bit for bit
        with self.plot.drawn_per_roi():
            self.assertTrue(all(not item.isVisible() for item in shown if item is not self.plot._marker))
            self.assertEqual(view_box.viewRange(), view, "the figure shows what the screen showed")
        self.assertEqual(view_box.viewRange(), view)
        self.assertEqual([item for item in self.plot._items if item.isVisible()], shown)
        self.assertEqual(len(view_box.childGroup.childItems()), children, "the export's per-ROI items are gone, not kept hidden")
        self.assertEqual(self.plot.export_parts()[0].name, f"20 ROIs in {COLOURS[0]}")
        np.testing.assert_array_equal(_picture(self.plot), before)

    def test_the_per_roi_svg_is_the_svg_of_a_plot_drawn_per_roi(self) -> None:
        merged_path, per_roi_path = Path(self.folder.name) / "merged.svg", Path(self.folder.name) / "per_roi.svg"
        with self.plot.drawn_per_roi():
            write_layered_svg(self.plot.plot_item(), merged_path, self.plot.export_parts(), "t")
        with mock.patch.object(plot_module, "MERGE_ABOVE_ROIS", 10**6):
            per_roi_plot = _plot()
            per_roi_plot.show_spectra(self.entries, error_bars=True)
            with per_roi_plot.drawn_per_roi():  # nothing to do: already per ROI
                write_layered_svg(per_roi_plot.plot_item(), per_roi_path, per_roi_plot.export_parts(), "t")
            per_roi_plot.deleteLater()

        def shapes(path: Path) -> list[tuple[str, str]]:
            root = ET.parse(path).getroot()
            return [(e.tag, e.get("d") or e.get("points") or "") for e in root.iter() if e.tag in (SVG + "path", SVG + "polyline")]
        self.assertEqual(shapes(merged_path), shapes(per_roi_path))

    def test_few_rois_need_no_scope_work(self) -> None:
        plot = _plot()
        plot.show_spectra(_entries(4), error_bars=False)
        items = list(plot._items)
        with plot.drawn_per_roi():
            self.assertEqual(list(plot._items), items)
            self.assertTrue(all(item.isVisible() for item in items))
        plot.deleteLater()


class ExportButtonScopeTest(unittest.TestCase):
    def test_only_an_svg_opens_the_svg_scope(self) -> None:
        plot = _plot()
        plot.show_spectra(_entries(3), error_bars=False)
        opened: list[str] = []

        def scope():
            opened.append("svg")
            return plot.drawn_per_roi()
        button = PlotExportButton("spectra", plot.plot_item, None, svg_parts=plot.export_parts, svg_scope=scope)
        with tempfile.TemporaryDirectory() as folder:
            button.save_figure(Path(folder) / "a.png")
            self.assertEqual(opened, [])
            button.save_figure(Path(folder) / "a.svg")
            self.assertEqual(opened, ["svg"])
        with mock.patch.object(export_module._AreaImageExporter, "export"):
            button.copy_figure()
        self.assertEqual(opened, ["svg"])
        button.deleteLater()
        plot.deleteLater()


class LayeredSvgRestoresTest(unittest.TestCase):
    def test_the_grid_has_no_text_and_every_opacity_comes_back(self) -> None:
        plot = _plot()
        plot.plot_item().showGrid(x=True, y=True)
        plot.show_spectra(_entries(3), error_bars=False)
        scene_items = plot.plot_item().scene().items()
        opacities = [item.opacity() for item in scene_items]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.svg"
            write_layered_svg(plot.plot_item(), path, plot.export_parts(), "t")
            root = ET.parse(path).getroot()
        layers = {g.get(INKSCAPE + "label"): g for g in root.iter(SVG + "g") if g.get(INKSCAPE + "groupmode") == "layer"}
        self.assertEqual(list(layers["Grid"].iter(SVG + "text")), [], "the axis titles are drawn with the axes, not with the grid")
        titles = [t.text.strip() for t in root.iter(SVG + "text") if t.text and "Wavelength" in t.text]
        self.assertEqual(titles, ["Wavelength (nm)"])
        self.assertEqual([item.opacity() for item in scene_items], opacities)
        plot.deleteLater()


if __name__ == "__main__":
    unittest.main()

"""`RoiOverlay`'s link lines and the ring fill, drawn the fast way (2026-12-27, `docs/roi_overlay_redraw_speed_2026-12-27.md`), against the plain
construction: one line per (sample, linked reference) pair, NaN between lines, following a change of links; the fill of the rings paints the same
pixels as one polygon per shape, with the shapes that have no extent (a ROI with no ring) left out. A real `QApplication`, never `.exec()`."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pyqtgraph as pg  # noqa: E402
from PyQt6 import QtWidgets  # noqa: E402
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath  # noqa: E402

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from lspr_imaging_app.domain.roi_model import AreaRoi  # noqa: E402
from lspr_imaging_app.domain.roi_shapes import Border, Rectangle  # noqa: E402
from lspr_imaging_app.panels.image.roi_overlay import RoiOverlay, set_fill_outlines  # noqa: E402


def _rois(links: dict[int, tuple[int, ...]]) -> list[AreaRoi]:
    rois = [AreaRoi(i, 20.0 + 15.0 * (i % 8), 20.0 + 15.0 * (i // 8), shape=Rectangle(6.0, 9.0), reference_roi_ids=links.get(i, ())) for i in range(1, 17)]
    return [AreaRoi(i + 100, r.center_x + 5.0, r.center_y + 5.0, shape=Rectangle(3.0, 3.0), border=Border(0.0, 0.0, enabled=False), role="reference") for i, r in enumerate(rois)] + rois


def _plain_links(rois, centers) -> tuple[np.ndarray, np.ndarray]:
    index_of = {roi.area_roi_id: i for i, roi in enumerate(rois)}
    xs, ys = [], []
    for i, roi in enumerate(rois):
        for reference_id in roi.reference_roi_ids:
            j = index_of.get(reference_id)
            if j is not None:
                xs += [centers[i, 0], centers[j, 0], np.nan]
                ys += [centers[i, 1], centers[j, 1], np.nan]
    return np.array(xs[:-1]), np.array(ys[:-1])


def _render(path: QPainterPath) -> np.ndarray:
    image = QImage(200, 200, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(255, 128, 0, 160))
    painter.drawPath(path)
    painter.end()
    return np.frombuffer(image.constBits().asstring(image.sizeInBytes()), dtype=np.uint8).copy()


class LinkLinesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.widget = pg.PlotWidget()
        self.overlay = RoiOverlay(self.widget.getPlotItem())

    def _draw(self, rois, shift: float) -> np.ndarray:
        centers = np.array([[r.center_x + shift, r.center_y - shift] for r in rois])
        affine = np.array([[1.0, 0.0, shift], [0.0, 1.0, -shift]])
        self.overlay.draw(rois, centers, set(), affine, Border(1.0, 2.0))
        return centers

    def _assert_links(self, rois, centers) -> None:
        x, y = self.overlay.link_curve.getData()
        want_x, want_y = _plain_links(rois, centers)
        np.testing.assert_array_equal(x, want_x)
        np.testing.assert_array_equal(y, want_y)

    def test_the_lines_join_each_sample_to_its_linked_references_at_every_frame(self) -> None:
        rois = _rois({1: (101, 102), 2: (102,), 5: (999, 105), 9: (109, 110, 111)})  # 999: a link to a ROI not in the list draws nothing
        for shift in (0.0, 0.7, -1.3):
            self._assert_links(rois, self._draw(rois, shift))

    def test_the_lines_follow_a_change_of_links_and_of_the_roi_list(self) -> None:
        first = _rois({1: (101,), 3: (103,)})
        self._assert_links(first, self._draw(first, 0.0))
        relinked = _rois({1: (102,), 3: (103, 104)})
        self._assert_links(relinked, self._draw(relinked, 0.0))
        fewer = relinked[:20]
        self._assert_links(fewer, self._draw(fewer, 0.4))
        unlinked = _rois({})
        self._draw(unlinked, 0.0)
        self.assertIsNone(self.overlay.link_curve.getData()[0])


class RingFillTest(unittest.TestCase):
    def test_the_fill_paints_what_one_polygon_per_shape_paints(self) -> None:
        rng = np.random.default_rng(4)
        points = 12
        shapes = 30
        xs = rng.uniform(10, 190, (shapes, points))
        ys = rng.uniform(10, 190, (shapes, points))
        xs[::3] = xs[::3, :1]  # every third shape: all its points on one spot (a ROI with no ring)
        ys[::3] = ys[::3, :1]
        gap = np.full((shapes, 1), np.nan)
        flat_x, flat_y = np.hstack((xs, gap)).ravel()[:-1], np.hstack((ys, gap)).ravel()[:-1]
        item = QtWidgets.QGraphicsPathItem()
        set_fill_outlines(item, flat_x, flat_y, points)
        plain = QPainterPath()
        plain.setFillRule(Qt.FillRule.WindingFill)
        for row_x, row_y in zip(xs, ys, strict=True):
            polygon = pg.functions.create_qpolygonf(points)
            vertices = pg.functions.ndarray_from_qpolygonf(polygon)
            vertices[:, 0], vertices[:, 1] = row_x, row_y
            plain.addPolygon(polygon)
        self.assertEqual(item.path().fillRule(), Qt.FillRule.WindingFill)
        np.testing.assert_array_equal(_render(item.path()), _render(plain))
        self.assertEqual(item.path().elementCount(), points * (shapes - len(range(0, shapes, 3))))  # the spots are left out

    def test_nothing_to_fill_gives_an_empty_path(self) -> None:
        item = QtWidgets.QGraphicsPathItem()
        set_fill_outlines(item, np.empty(0), np.empty(0), 0)
        self.assertTrue(item.path().isEmpty())


if __name__ == "__main__":
    unittest.main()

"""The overlay items paint only what reaches the exposed area (2026-12-16, `docs/image_panel_perf_audit_2026-12-16.md` findings 3 and 5).

A repaint of a strip (the crosshair, the readout) or of a zoomed-in view used to loop over every circle and lay out every group label.
Pinned here: culled painting gives **the same bytes** as painting everything under the same clip (Qt clips a partial repaint to the
exposed area anyway, so a skipped circle or label could never have changed a pixel), and the group-label fit is remembered.
"""

from __future__ import annotations

import sys
import unittest

import numpy as np

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    import pyqtgraph as pg
    from PyQt6.QtCore import QRectF, Qt
    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtWidgets import QApplication, QStyleOptionGraphicsItem

    from lspr_imaging_app.panels.image.group_label_overlay import GroupLabelEntry, GroupLabelItem, GroupLabelSettings
    from lspr_imaging_app.panels.image.sample_circles_item import SampleCirclesItem
    from lspr_imaging_app.roi.overlay_geometry import circle_points
except ImportError as error:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(error)
    raise

_APP = QApplication.instance() or QApplication([])

from tests._qt_fonts import load_system_fonts  # noqa: E402

load_system_fonts()


class _Canvas(unittest.TestCase):
    def setUp(self) -> None:
        self.plot = pg.PlotWidget()
        self.plot.resize(800, 500)
        self.plot.setAspectLocked(True)
        self.plot.getPlotItem().vb.setRange(xRange=(0, 400), yRange=(0, 250), padding=0)
        self.plot.show()
        _APP.processEvents()
        self.view = self.plot

    def tearDown(self) -> None:
        self.plot.close()

    def paint(self, item, device_rect: QRectF, *, exposed: QRectF | None) -> bytes:
        """Paint `item` alone into a viewport-sized image, clipped to `device_rect` (viewport pixels), with `exposed` (item
        coordinates) as the option's exposed rectangle, or none at all (= paint everything)."""
        viewport = self.view.viewport()
        image = QImage(viewport.width(), viewport.height(), QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.black)
        painter = QPainter(image)
        painter.setClipRect(device_rect)
        painter.setTransform(item.deviceTransform(self.view.viewportTransform()))
        option = None
        if exposed is not None:
            option = QStyleOptionGraphicsItem()
            option.exposedRect = exposed
        item.paint(painter, option, None)
        painter.end()
        bits = image.constBits()
        bits.setsize(image.sizeInBytes())
        return bytes(bits)

    def blank(self) -> bytes:
        viewport = self.view.viewport()
        image = QImage(viewport.width(), viewport.height(), QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.black)
        bits = image.constBits()
        bits.setsize(image.sizeInBytes())
        return bytes(bits)

    def to_item(self, item, device_rect: QRectF) -> QRectF:
        """The device rectangle in the item's own coordinates (what Qt hands a partial repaint as `exposedRect`)."""
        inverse, _ok = item.deviceTransform(self.view.viewportTransform()).inverted()
        return inverse.mapRect(device_rect)


class SampleCirclesCullingTest(_Canvas):
    def setUp(self) -> None:
        super().setUp()
        rng = np.random.default_rng(3)
        centers = np.column_stack((rng.uniform(0, 400, 300), rng.uniform(0, 250, 300)))
        xs, ys = circle_points(centers, rng.uniform(4, 30, 300), np.eye(3)[:2], n_points=48)
        self.item = SampleCirclesItem(1.5)
        self.item.set_style(0.8, 0.4)
        self.plot.addItem(self.item)
        self.item.set_circles(xs, ys, [f"#{(i * 2654435761) & 0xffffff:06x}" for i in range(300)])

    def test_a_strip_paints_the_same_bytes_with_fewer_circles(self) -> None:
        for strip in (QRectF(400, 0, 3, 500), QRectF(0, 240, 800, 4), QRectF(100, 100, 120, 80), QRectF(0, 0, 800, 500)):
            exposed = self.to_item(self.item, strip)
            culled = self.paint(self.item, strip, exposed=exposed)
            self.assertTrue(culled != self.blank(), f"nothing painted in {strip}: the test would prove nothing")
            self.assertEqual(culled, self.paint(self.item, strip, exposed=None), strip)

    def test_only_the_circles_near_the_strip_are_painted(self) -> None:
        strip = QRectF(400, 0, 3, 500)
        kept = sum(len(v) for v in self.item._groups_to_paint(self._option(self.to_item(self.item, strip))).values())
        self.assertGreater(kept, 0)
        self.assertLess(kept, 300 // 3)

    def test_the_whole_view_exposed_paints_every_circle(self) -> None:
        everything = self.to_item(self.item, QRectF(-50, -50, 900, 600))
        self.assertIs(self.item._groups_to_paint(self._option(everything)), self.item._groups)

    @staticmethod
    def _option(rect: QRectF) -> QStyleOptionGraphicsItem:
        option = QStyleOptionGraphicsItem()
        option.exposedRect = rect
        return option


class GroupLabelCullingTest(_Canvas):
    def setUp(self) -> None:
        super().setUp()
        vb = self.plot.getPlotItem().vb
        self.item = GroupLabelItem(vb)
        settings = GroupLabelSettings(visible=True, angle=45, box_percent=250.0)
        self.item.set_settings(settings)
        names = ("Row A", "A rather long group name that wraps", "Spots", "Reference set 2", "x")
        self.item.set_entries(
            [GroupLabelEntry(names[i % len(names)], 20.0 + 37.0 * (i % 10), 30.0 + 45.0 * (i // 10), 8.0, 8.0, False, 30.0, "#f59e0b") for i in range(40)]
        )

    def test_a_strip_paints_the_same_bytes(self) -> None:
        # Strips through label text: found from where a full paint put ink (so a strip can never miss every label).
        viewport = self.view.viewport()
        full = np.frombuffer(self.paint(self.item, QRectF(0, 0, viewport.width(), viewport.height()), exposed=None), np.uint8)
        ink = full.reshape(viewport.height(), viewport.width(), 4)[:, :, :3].max(axis=2) > 0
        columns, rows = np.flatnonzero(ink.any(axis=0)), np.flatnonzero(ink.any(axis=1))
        x, y = float(columns[len(columns) // 2]), float(rows[len(rows) // 3])
        for strip in (QRectF(x, 0, 3, 500), QRectF(float(columns[5]), 0, 3, 500), QRectF(0, y, 800, 4), QRectF(x - 60, y - 60, 120, 120)):
            exposed = self.to_item(self.item, strip)
            culled = self.paint(self.item, strip, exposed=exposed)
            self.assertTrue(culled != self.blank(), f"nothing painted in {strip}: the test would prove nothing")
            self.assertEqual(culled, self.paint(self.item, strip, exposed=None), strip)

    def test_the_fit_is_remembered_and_gives_the_same_result(self) -> None:
        full = QRectF(0, 0, 800, 500)
        first = self.paint(self.item, full, exposed=None)
        fits = len(self.item._fits)
        self.assertGreater(fits, 0)
        self.assertEqual(self.paint(self.item, full, exposed=None), first, "a repaint from the remembered fits looks the same")
        self.assertEqual(len(self.item._fits), fits, "no new fit at a repaint of the same zoom")
        font, lines = GroupLabelItem._fit("A rather long group name that wraps", 60.0, 6.0)
        self.assertEqual(self.item._fitted("A rather long group name that wraps", 60.0, 6.0)[:2][1], lines)
        self.assertEqual(self.item._fitted("A rather long group name that wraps", 60.0, 6.0)[0].pointSizeF(), font.pointSizeF())


if __name__ == "__main__":
    unittest.main()

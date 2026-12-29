"""The ROI overlay's layer cache (`panels/image/overlay_cache.py`, 2026-10-14, testing10 analysis).

One cached picture of the overlay per overlay state; the same wavelength shows the same overlay in every cube. These tests pin:
- what the cache is allowed to change on screen (a measured, bounded pixel difference),
- when it hits, when it must not (a changed epoch, a changed view, `invalidate`),
- its memory policy (admit until full, never evict: a cycle of 27 states with a smaller LRU would get no hits at all).

Real classes (`pg.PlotWidget`, `RoiOverlay`, `RoiToolbox`) on the offscreen platform; a real paint (`grab`) with an image underneath.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402
from lspr_imaging_app.domain.roi_shapes import Border

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    import pyqtgraph as pg
    from PyQt6.QtWidgets import QApplication

    from lspr_imaging_app.panels.image.overlay_cache import OverlayLayers, budget_bytes_from_environment
    from lspr_imaging_app.panels.image.roi_overlay import RoiOverlay
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.undo import undo_manager
except ImportError as error:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(error)
    raise

_APP = QApplication.instance() or QApplication([])

# Measured 2026-10-14 (offscreen, 1000x600 view, 40 ROIs, all overlay parts on): see `test_cached_picture_differs_from_direct_painting_only_slightly`.
MAX_PIXEL_DIFFERENCE = 3  # of 255, any channel
MAX_DIFFERING_SHARE = 0.002  # of all pixels


def _affine(state: int) -> np.ndarray:
    shift = 0.7 * (state - 6)
    return np.array([[1.0, 0.0, shift], [0.0, 1.0, -0.5 * shift]])


class _Case(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.toolbox = RoiToolbox()
        ids = [self.toolbox.add_roi(40.0 + 45.0 * col, 40.0 + 45.0 * row, sample_diameter_px=26.0) for row in range(4) for col in range(10)]
        self.toolbox.group_rois(tuple(ids[:10]), "Row A")
        self.toolbox.group_rois(tuple(ids[10:20]), "Row B")
        self.rois = self.toolbox.rois_at(None)
        self.plot = pg.PlotWidget()
        self.plot.resize(1000, 600)
        self.plot.setAspectLocked(True)
        self.image = pg.ImageItem()
        self.plot.addItem(self.image)
        self.frames = [(np.random.default_rng(i).random((220, 520)) * 3000 + 500).astype(np.float32) for i in range(3)]
        self.image.setImage(self.frames[0], autoLevels=False, levels=(500, 3500))
        self.plot.getPlotItem().vb.setRange(xRange=(0, 520), yRange=(0, 220), padding=0)
        self.overlay = RoiOverlay(self.plot.getPlotItem())
        self.overlay.attach_labels()
        self.overlay.labels_visible = True
        self.overlay.group_labels.visible = True
        self.overlay.group_label_item.set_settings(self.overlay.group_labels)
        self.current_state = 0
        # What the panel registers: bring the items up to date when the view changes after a cache hit.
        self.overlay.layers.set_refresher(lambda: self.draw(self.current_state))
        self.plot.show()
        _APP.processEvents()
        self.view_settles()

    def view_settles(self) -> None:
        """The view has held still (as `SETTLE_MS` after the last pan / zoom would give): pictures may be kept again. Called by hand
        instead of waiting, after setUp's `setRange` and after a test's own pan or zoom."""
        self.overlay.layers._view_settled()

    def tearDown(self) -> None:
        self.plot.close()
        undo_manager.clear()

    def draw(self, state: int) -> None:
        affine = _affine(state)
        centers = self.toolbox.display_positions((0, 500.0 + state), affine)
        self.overlay.draw(self.rois, centers, [], affine, Border.from_ring_diameters(10.0, 18.0, 28.0), self.toolbox.groups())
        self.overlay.layers.mark_drawn(("state", state))

    def paint(self) -> np.ndarray:
        image = self.plot.grab().toImage().convertToFormat(self.plot.grab().toImage().Format.Format_RGBA8888)
        pointer = image.constBits()
        pointer.setsize(image.sizeInBytes())
        return np.frombuffer(pointer, dtype=np.uint8).reshape(image.height(), image.width(), 4).copy()

    def show_state(self, state: int, epoch=("epoch",)) -> bool:
        """What the panel does per frame: ask the cache; re-draw the items only on a miss. Returns the hit."""
        self.current_state = state
        hit = self.overlay.layers.begin(epoch, ("state", state))
        if not hit:
            self.draw(state)
        return hit


class AppearanceTests(_Case):
    def test_cached_picture_differs_from_direct_painting_only_slightly(self) -> None:
        """Circles, rings and the ROI labels: the strict limit. The group label text has its own, looser test below:
        text drawn into the cache's transparent layer is anti-aliased without the dark background under it."""
        self.overlay.group_labels.visible = False
        self.overlay.group_label_item.set_settings(self.overlay.group_labels)
        self.overlay.layers.enabled = False
        self.draw(3)
        direct = self.paint()

        self.overlay.layers.enabled = True
        self.assertFalse(self.show_state(3))  # first frame of an epoch: made, not yet kept
        self.paint()
        self.assertFalse(self.show_state(3))  # now stable: made and kept at this paint
        made = self.paint()
        self.assertTrue(self.show_state(3))
        from_cache = self.paint()
        for label, picture in (("made", made), ("from cache", from_cache)):
            difference = np.abs(picture.astype(np.int16) - direct.astype(np.int16))
            share = float((difference.max(axis=2) > 0).mean())
            print(f"\n[overlay layer cache] {label}: max channel difference {int(difference.max())}/255, differing pixels {share:.4%}")
            self.assertLessEqual(int(difference.max()), MAX_PIXEL_DIFFERENCE, label)
            self.assertLessEqual(share, MAX_DIFFERING_SHARE, label)

    def _group_label_picture(self, labels: bool, cached: bool) -> np.ndarray:
        """The scene with the group labels on or off, painted directly or through the cache (made, kept, then a hit)."""
        self.overlay.layers.invalidate()
        self.overlay.group_labels.visible = labels
        self.overlay.group_label_item.set_settings(self.overlay.group_labels)
        self.overlay.layers.enabled = cached
        if not cached:
            self.draw(3)
            return self.paint()
        self.assertFalse(self.show_state(3))
        self.paint()
        self.assertFalse(self.show_state(3))
        self.paint()
        self.assertTrue(self.show_state(3))
        return self.paint()

    @staticmethod
    def _ink(with_labels: np.ndarray, without_labels: np.ndarray) -> dict:
        """Where the group labels' pixels are: the ones that change when the labels are switched on."""
        change = np.abs(with_labels.astype(np.int16) - without_labels.astype(np.int16)).max(axis=2)
        ys, xs = np.nonzero(change > 60)
        weights = change.astype(float)
        cy, cx = (np.indices(change.shape) * weights).reshape(2, -1).sum(axis=1) / weights.sum()
        return {"box": (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())), "centroid": (float(cx), float(cy)), "ink": float(weights.sum())}

    def test_group_label_text_is_lighter_and_a_pixel_off_through_the_cache_but_not_more(self) -> None:
        """Measured 2026-10-18 (headless, app theme and real fonts loaded, as in the app and in CI): through the cache the
        group label text differs by up to 252/255 on 0.1 % of the pixels (glyph edges), has about 23 % less ink (77 % of
        direct: text drawn into a transparent layer gets no dark background to be blended against) and sits about 1 px
        to the left and 0.6 px higher (centroid 104.17, 340.45 direct; 103.16, 339.89 cached). Without the theme or fonts
        the two are nearly identical (1/255), which is how a strict per-pixel limit first looked fine.
        Cosmetic, so bounded here: same size, a shift of at most 1.5 px, between 60 % and 110 % of the direct ink (the
        text must neither vanish nor fade), few pixels changed. Accepted by the maintainer (2026-10-18) as cosmetic; the
        way out, if it ever matters, is in `overlay_cache.py`'s docstring."""
        direct = self._group_label_picture(True, cached=False)
        cached = self._group_label_picture(True, cached=True)
        ink_direct = self._ink(direct, self._group_label_picture(False, cached=False))
        ink_cached = self._ink(cached, self._group_label_picture(False, cached=True))
        for before, after in zip(ink_direct["box"], ink_cached["box"]):
            self.assertLessEqual(abs(before - after), 2, f"{ink_direct['box']} vs {ink_cached['box']}")
        for before, after in zip(ink_direct["centroid"], ink_cached["centroid"]):
            self.assertLessEqual(abs(before - after), 1.5, f"{ink_direct['centroid']} vs {ink_cached['centroid']}")
        ratio = ink_cached["ink"] / ink_direct["ink"]
        print(f"\n[overlay layer cache] group labels: ink through the cache {ratio:.1%} of direct")
        self.assertTrue(0.6 <= ratio <= 1.1, f"ink ratio {ratio:.3f}")
        share = float((np.abs(cached.astype(np.int16) - direct.astype(np.int16)).max(axis=2) > 0).mean())
        self.assertLessEqual(share, MAX_DIFFERING_SHARE)

    def test_the_overlay_really_is_in_the_picture(self) -> None:
        self.overlay.layers.enabled = False
        bare = self.paint()
        self.draw(2)
        with_overlay = self.paint()
        self.assertGreater(float((np.abs(with_overlay.astype(np.int16) - bare.astype(np.int16)).max(axis=2) > 0).mean()), 0.01)


class HitAndMissTests(_Case):
    def warm(self, states=range(5)) -> None:
        for state in states:
            self.show_state(state)
            self.paint()  # kept at the paint, when the epoch is stable
        for state in states:
            self.show_state(state)
            self.paint()

    def test_a_state_seen_again_is_a_hit_and_needs_no_redraw(self) -> None:
        self.warm()
        self.overlay.layers.hits = self.overlay.layers.misses = 0
        draws = []
        original = self.overlay.draw
        self.overlay.draw = lambda *a, **k: (draws.append(1), original(*a, **k))[1]
        for state in (0, 1, 2, 3, 4, 0, 1):
            self.assertTrue(self.show_state(state), state)
            self.paint()
        self.assertEqual(draws, [])
        self.assertEqual((self.overlay.layers.hits, self.overlay.layers.misses), (7, 0))

    def test_a_hit_shows_the_picture_made_for_that_state(self) -> None:
        self.warm()
        self.show_state(1)
        first = self.paint()
        self.show_state(3)
        other = self.paint()
        self.show_state(1)
        again = self.paint()
        self.assertFalse(np.array_equal(first, other))
        np.testing.assert_array_equal(first, again)

    def test_a_changed_epoch_drops_every_picture(self) -> None:
        self.warm()
        self.assertTrue(self.show_state(2))
        self.assertFalse(self.show_state(2, epoch=("another epoch",)))
        self.assertEqual(self.overlay.layers.cached_states, 0)

    def test_an_epoch_that_changes_at_every_step_keeps_nothing(self) -> None:
        for step in range(6):  # a drag
            self.show_state(0, epoch=("drag", step))
            self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 0)
        self.assertEqual(self.overlay.layers.cached_megabytes, 0.0)

    def test_pan_or_zoom_drops_the_pictures_made_for_the_old_view(self) -> None:
        self.warm()
        self.assertTrue(self.show_state(3))
        self.assertTrue(self.show_state(2))  # the state on screen when the view changes
        self.plot.getPlotItem().vb.setRange(xRange=(50, 400), yRange=(20, 180), padding=0)
        _APP.processEvents()  # the repaint makes (and keeps) the picture of the state on screen for the NEW view only
        self.assertFalse(self.show_state(3), "a picture made for the old view was reused")
        self.assertFalse(self.show_state(4), "a picture made for the old view was reused")

    def _direct(self, state: int) -> np.ndarray:
        """The overlay of `state` painted without the cache, in the view as it is now."""
        self.overlay.layers.invalidate()
        self.draw(state)
        picture = self.paint()
        self.overlay.layers.invalidate()
        return picture

    def test_a_zoom_after_cache_hits_shows_the_overlay_of_the_current_state_not_the_last_drawn_one(self) -> None:
        """Regression (found by the first version of this file): after a hit the items still hold the previous state's
        geometry; a repaint caused by a zoom must not draw them, nor keep that picture under the current state's key."""
        self.warm()
        self.assertTrue(self.show_state(2))  # the items still hold state 0 (the last one drawn: a miss on the second lap)
        self.assertEqual(self.overlay.layers.items_state, ("state", 0))
        self.plot.getPlotItem().vb.setRange(xRange=(50, 400), yRange=(20, 180), padding=0)  # runs the refresher
        _APP.processEvents()
        self.assertEqual(self.overlay.layers.items_state, ("state", 2))
        after_zoom = self.paint()
        direct = self._direct(2)
        difference = np.abs(after_zoom.astype(np.int16) - direct.astype(np.int16))
        self.assertLessEqual(int(difference.max()), MAX_PIXEL_DIFFERENCE)
        self.assertLessEqual(float((difference.max(axis=2) > 0).mean()), MAX_DIFFERING_SHARE)

    def test_nothing_is_kept_from_items_that_hold_another_state(self) -> None:
        self.warm()
        self.assertTrue(self.show_state(1))
        self.overlay.layers.set_refresher(None)  # no refresh: the items stay on state 0
        self.plot.getPlotItem().vb.setRange(xRange=(50, 400), yRange=(20, 180), padding=0)
        _APP.processEvents()
        self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 0, "a picture of the wrong state was kept")

    def test_the_same_state_at_every_frame_is_kept_after_one_repeat(self) -> None:
        # Play through cubes at one wavelength: the panel calls `begin` once, then `repeat` at every frame (2026-11-11 fix).
        layers = self.overlay.layers
        self.show_state(2)
        direct = self.paint()
        self.assertEqual(layers.cached_states, 0, "nothing kept before the epoch held for a frame")
        layers.repeat(("epoch",), ("state", 2))
        self.paint()
        self.assertEqual(layers.cached_states, 1)
        layers.repeat(("epoch",), ("state", 2))
        cached = self.paint()
        self.assertEqual(layers.cached_states, 1)
        # The picture is the overlay (as the appearance tests measure: identical up to the accepted group-label difference).
        self.assertLess(np.mean(np.any(direct != cached, axis=2)), 0.01)

    def test_a_repeat_after_a_forced_redraw_announces_the_state_first(self) -> None:
        layers = self.overlay.layers
        self.show_state(1)
        layers.invalidate()
        self.draw(1)  # the forced redraw (a setting changed)
        layers.repeat(("epoch",), ("state", 1))
        self.paint()
        self.assertEqual(layers.cached_states, 0, "the first repeat only announces the state")
        layers.repeat(("epoch",), ("state", 1))
        self.paint()
        self.assertEqual(layers.cached_states, 1)

    def test_a_repeat_with_another_epoch_keeps_nothing_at_that_frame(self) -> None:
        layers = self.overlay.layers
        self.show_state(1)
        layers.repeat(("another epoch",), ("state", 1))
        self.paint()
        self.assertEqual(layers.cached_states, 0)

    def test_invalidate_paints_plainly_until_the_next_frame_step(self) -> None:
        self.warm()
        self.overlay.layers.invalidate()
        self.assertEqual(self.overlay.layers.cached_states, 0)
        self.assertFalse(self.show_state(2))

    def test_a_style_change_drops_the_pictures(self) -> None:
        self.warm()
        self.assertTrue(self.show_state(1))
        self.overlay.set_sample_width(1.0)
        self.assertEqual(self.overlay.layers.cached_states, 0)

    def test_the_appearance_key_follows_every_setting_that_changes_the_picture(self) -> None:
        keys = [self.overlay.appearance_key()]
        for change in (
            lambda: setattr(self.overlay.sample, "alpha", 0.3),
            lambda: setattr(self.overlay.reference, "visible", False),
            lambda: setattr(self.overlay, "labels_visible", False),
            lambda: setattr(self.overlay.group_labels, "angle", 45),
            lambda: self.overlay.set_sample_width(1.0),  # the chosen width (the item's own is lower while the view moves, which is not a change of look)
            lambda: self.overlay.set_label_placement("bottom"),
        ):
            change()
            keys.append(self.overlay.appearance_key())
        self.assertEqual(len(set(keys)), len(keys), "a setting that changes the look left the appearance key unchanged")


class BudgetTests(_Case):
    def test_admits_until_the_budget_is_full_and_never_evicts(self) -> None:
        layers = OverlayLayers(self.plot.getPlotItem(), budget_bytes=3_000_000)  # a few pictures only
        self.assertTrue(layers.enabled)
        overlay_layers = self.overlay.layers
        overlay_layers.enabled = False
        for state in range(8):
            layers.begin(("epoch",), ("state", state))
            self.paint()
        first_seen = layers.cached_states
        for state in range(8):  # a second lap: what was kept must still be there (an LRU would have lost all of it)
            layers.begin(("epoch",), ("state", state))
            self.paint()
        self.assertEqual(layers.cached_states, first_seen)
        self.assertLessEqual(layers.cached_megabytes * 1024 * 1024, 3_000_000 + 1)

    def test_budget_zero_switches_the_cache_off(self) -> None:
        layers = OverlayLayers(self.plot.getPlotItem(), budget_bytes=0)
        self.assertFalse(layers.enabled)
        self.assertFalse(layers.begin(("epoch",), ("state", 0)))

    def test_environment_budget(self) -> None:
        self.assertEqual(budget_bytes_from_environment({"LSPR_OVERLAY_CACHE_MB": "0"}), 0)
        self.assertEqual(budget_bytes_from_environment({"LSPR_OVERLAY_CACHE_MB": "64"}), 64 * 1024 * 1024)
        with self.assertLogs("lspr_imaging_app.panels.image.overlay_cache", level="WARNING"):
            self.assertEqual(budget_bytes_from_environment({"LSPR_OVERLAY_CACHE_MB": "lots"}), 256 * 1024 * 1024)
        self.assertEqual(budget_bytes_from_environment({}), 256 * 1024 * 1024)


class GuardTests(_Case):
    def test_states_that_never_repeat_pause_the_cache_instead_of_filling_memory(self) -> None:
        """testing12: every frame was a new state; the cache made a picture of each, filled its whole budget and never hit."""
        layers = self.overlay.layers
        for index in range(80):
            layers.begin(("epoch",), ("state", index))
            self.draw(index % 20)
            self.paint()
        self.assertTrue(layers.paused)
        self.assertEqual(layers.cached_states, 0)  # the pictures made so far were dropped
        self.assertIn("Paused", layers.status_text())
        self.assertFalse(layers.begin(("epoch",), ("state", 7)))
        layers.begin(("another epoch",), ("state", 0))  # a ROI edit or a style change gives it another chance
        self.assertFalse(layers.paused)

    def test_repeating_states_never_pause_it(self) -> None:
        layers = self.overlay.layers
        for index in range(120):
            self.show_state(index % 6)
            self.paint()
        self.assertFalse(layers.paused)
        self.assertGreater(layers.hits, 60)

    def test_when_the_budget_is_full_a_miss_is_painted_directly_without_an_offscreen_render(self) -> None:
        layers = OverlayLayers(self.plot.getPlotItem(), budget_bytes=2_000_000)  # about one picture
        self.overlay.layers.enabled = False
        effect = layers._effects[0]
        calls = []
        original = effect.sourcePixmap
        effect.sourcePixmap = lambda *a, **k: (calls.append(1), original(*a, **k))[1]
        for state in range(6):
            layers.begin(("epoch",), ("state", state))
            layers.mark_drawn(("state", state))
            self.paint()
        self.assertLessEqual(len(calls), 3, "renders that cannot be kept should stop once the budget is full")

    def test_the_layers_bounding_rectangles_are_the_view_and_clip_their_children(self) -> None:
        from PyQt6.QtWidgets import QGraphicsItem

        vb = self.plot.getPlotItem().vb
        layers = self.overlay.layers
        self.assertEqual(layers.screen.boundingRect(), vb.boundingRect())
        self.assertEqual(layers.data.boundingRect(), vb.viewRect())
        for layer in (layers.data, layers.screen):
            self.assertTrue(layer.flags() & QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape)


class HiddenPartsTests(_Case):
    def test_a_hidden_part_is_not_computed_and_comes_back_when_shown(self) -> None:
        self.overlay.reference.visible = False
        self.overlay.sample.visible = False
        self.overlay.apply_style()
        self.draw(1)
        self.assertEqual(self.overlay.sample_circles.circle_count(), 0)
        self.assertEqual(len(self.overlay.reference_curve.getData()[0] if self.overlay.reference_curve.getData()[0] is not None else []), 0)
        self.overlay.sample.visible = True
        self.overlay.reference.visible = True
        self.overlay.apply_style()
        self.draw(1)
        self.assertEqual(self.overlay.sample_circles.circle_count(), len(self.rois))
        self.assertGreater(len(self.overlay.reference_curve.getData()[0]), 0)


class SettleTests(_Case):
    """At rest (2026-12-16, `docs/image_panel_perf_audit_2026-12-16.md` finding 1): a forced re-draw is cached again once it has held for
    `SETTLE_MS`, instead of staying painted directly until two frame steps."""

    def forced_redraw(self, state: int = 3) -> None:
        """What the panel does on a ROI click or edit: invalidate, draw the items, ask for the cache once it holds."""
        self.current_state = state
        self.overlay.layers.invalidate()
        self.draw(state)
        self.overlay.layers.settle_later(("epoch",), ("state", state))

    def wait_settle(self) -> None:
        from PyQt6.QtTest import QTest

        from lspr_imaging_app.panels.image.overlay_cache import SETTLE_MS

        QTest.qWait(SETTLE_MS + 150)

    def test_a_forced_redraw_is_cached_once_it_has_held(self) -> None:
        self.forced_redraw()
        self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 0, "nothing is kept before the overlay has held")
        self.wait_settle()
        self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 1)
        self.assertTrue(self.show_state(3), "the same overlay at the next frame step is a hit")

    def test_the_settled_picture_looks_like_direct_painting(self) -> None:
        self.overlay.group_labels.visible = False  # (their cached look is the accepted, looser difference: see AppearanceTests)
        self.overlay.group_label_item.set_settings(self.overlay.group_labels)
        self.overlay.layers.enabled = False
        self.draw(3)
        self.wait_settle()  # the same wait as below first: pyqtgraph finishes its own layout (axes) while events run, which moves the image
        direct = self.paint()
        self.overlay.layers.enabled = True
        self.forced_redraw(3)
        self.wait_settle()
        self.paint()  # makes and keeps the picture
        self.assertEqual(self.overlay.layers.cached_states, 1)
        from_cache = self.paint()
        difference = np.abs(from_cache.astype(np.int16) - direct.astype(np.int16))
        self.assertLessEqual(int(difference.max()), MAX_PIXEL_DIFFERENCE)
        self.assertLessEqual(float((difference.max(axis=2) > 0).mean()), MAX_DIFFERING_SHARE)

    def test_another_edit_before_it_settles_keeps_nothing(self) -> None:
        self.forced_redraw()
        self.overlay.layers.invalidate()  # e.g. a style change that is not followed by a re-draw
        self.wait_settle()
        self.paint()
        self.assertFalse(self.overlay.layers.settle_pending)
        self.assertEqual(self.overlay.layers.cached_states, 0)

    def test_a_drag_restarts_the_wait_at_every_step(self) -> None:
        from PyQt6.QtTest import QTest

        from lspr_imaging_app.panels.image.overlay_cache import SETTLE_MS

        for state in range(4):  # one forced re-draw per mouse step, quicker than the settle time
            self.forced_redraw(state)
            QTest.qWait(SETTLE_MS // 3)
            self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 0, "nothing kept while the drag goes on")
        self.wait_settle()
        self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 1, "the last step, once the drag stopped")

    def test_a_frame_step_takes_over(self) -> None:
        self.forced_redraw(3)
        self.show_state(4)  # a frame step announces its own state
        self.assertFalse(self.overlay.layers.settle_pending)

    def test_items_that_hold_another_state_are_not_kept(self) -> None:
        self.forced_redraw(3)
        self.overlay.layers.mark_drawn(("state", 9))  # the items were re-drawn for something else meanwhile
        self.wait_settle()
        self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 0)

    def test_a_label_change_in_place_drops_the_picture_and_keeps_caching(self) -> None:
        self.forced_redraw(3)
        self.wait_settle()
        before = self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 1)
        self.overlay.set_label_muted(frozenset(range(len(self.rois))))  # the Reorder preview hides the real labels
        self.assertEqual(self.overlay.layers.cached_states, 0, "the picture with the labels in it is dropped")
        muted = self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 1, "and a new one is made at the next paint")
        self.assertFalse(np.array_equal(before, muted), "the labels are gone from the screen")
        self.overlay.set_label_muted(frozenset(range(len(self.rois))))  # the same again: nothing to drop
        self.assertEqual(self.overlay.layers.cached_states, 1)
        self.overlay.set_label_placement("left")
        self.assertEqual(self.overlay.layers.cached_states, 0)
        self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 1)

    def test_nothing_is_kept_while_the_view_moves_and_it_is_kept_once_it_holds(self) -> None:
        """Audit finding 4: a picture is keyed by the exact view, so one made during a pan is good for one step only; making it was an
        offscreen render of both layers per pan step."""
        vb = self.plot.getPlotItem().vb
        for _ in range(2):  # frame steps at one state: the picture is kept
            self.show_state(1)
            self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 1)
        for step in range(3):  # a pan: three steps
            vb.setRange(xRange=(5.0 * (step + 1), 520 + 5.0 * (step + 1)), yRange=(0, 220), padding=0)
            self.assertTrue(self.overlay.layers.view_moving)
            self.show_state(1)
            self.paint()
            self.assertEqual(self.overlay.layers.cached_states, 0, f"a picture was kept at pan step {step}")
        self.wait_settle()  # the real timer, not `view_settles`
        self.assertFalse(self.overlay.layers.view_moving)
        self.paint()
        self.assertEqual(self.overlay.layers.cached_states, 1, "kept at the first paint after the view held")
        self.assertTrue(self.show_state(1))

    def test_budget_zero_never_settles(self) -> None:
        self.overlay.layers.set_budget_bytes(0)
        self.forced_redraw()
        self.assertFalse(self.overlay.layers.settle_pending)


class MotionTests(SettleTests):
    """While the view moves every step paints the items directly (no picture): the ROI outlines are drawn 1 px meanwhile, the overlay curves keep
    their paths (2026-12-29, `docs/image_pan_zoom_with_references_2026-12-29.md`). Runs the settle tests again too (they share the helpers)."""

    def _pan(self, step: int = 1) -> None:
        self.plot.getPlotItem().vb.setRange(xRange=(5.0 * step, 520 + 5.0 * step), yRange=(0, 220), padding=0)

    def test_the_outlines_are_thin_while_the_view_moves_and_the_picture_at_rest_is_unchanged(self) -> None:
        from lspr_imaging_app.panels.image.roi_overlay import SAMPLE_WIDTH, SAMPLE_WIDTH_FAST

        circles = self.overlay.sample_circles
        self.forced_redraw(1)
        self.wait_settle()
        before = self.paint()
        key = self.overlay.appearance_key()
        self.assertEqual(circles.width, SAMPLE_WIDTH)
        for step in (1, 2, 3):
            self._pan(step)
            self.assertEqual(circles.width, SAMPLE_WIDTH_FAST, f"pan step {step}")
            self.assertEqual(self.overlay.appearance_key(), key, "the temporary width is not a change of look (no redraw, the cache epoch holds)")
            self.paint()
            self.assertEqual(self.overlay.layers.cached_states, 0, "no picture is made from the thin outlines")
        self._pan(0)  # back where it started
        self.wait_settle()
        self.assertEqual(circles.width, SAMPLE_WIDTH)
        self.assertTrue(np.array_equal(self.paint(), before), "at rest the picture is the same as before the move")
        self.assertEqual(self.overlay.layers.cached_states, 1)

    def test_plays_thin_option_stays_thin_after_the_view_holds(self) -> None:
        from lspr_imaging_app.panels.image.roi_overlay import SAMPLE_WIDTH, SAMPLE_WIDTH_FAST

        self.overlay.set_sample_width(SAMPLE_WIDTH_FAST)  # Play with "thin ROI outlines" on
        key = self.overlay.appearance_key()
        self._pan()
        self.wait_settle()
        self.assertEqual(self.overlay.sample_circles.width, SAMPLE_WIDTH_FAST)
        self.assertEqual(self.overlay.appearance_key(), key)
        self._pan(2)
        self.overlay.set_sample_width(SAMPLE_WIDTH)  # Play stops while the view moves: thin until it holds, then the chosen width
        self.assertEqual(self.overlay.sample_circles.width, SAMPLE_WIDTH_FAST)
        self.wait_settle()
        self.assertEqual(self.overlay.sample_circles.width, SAMPLE_WIDTH)

    def test_a_figure_export_draws_the_outlines_at_their_width_while_the_view_moves(self) -> None:
        from lspr_imaging_app.panels.image.roi_overlay import SAMPLE_WIDTH, SAMPLE_WIDTH_FAST

        self._pan()
        self.assertEqual(self.overlay.sample_circles.width, SAMPLE_WIDTH_FAST)
        with self.overlay.layers.drawn_plainly():
            self.assertEqual(self.overlay.sample_circles.width, SAMPLE_WIDTH)
            self._pan(2)  # an export that resizes the view
            self.assertEqual(self.overlay.sample_circles.width, SAMPLE_WIDTH)
        self.assertEqual(self.overlay.sample_circles.width, SAMPLE_WIDTH_FAST, "still moving after the export: thin again until it holds")
        self.wait_settle()
        self.assertEqual(self.overlay.sample_circles.width, SAMPLE_WIDTH)

    def test_a_zoom_keeps_the_paths_of_the_overlay_curves(self) -> None:
        """pyqtgraph's `dynamicRangeLimit` rebuilt a curve's whole path at every change of the vertical range (the reference curve of 3,754 ROIs:
        ~70 ms a wheel notch); image coordinates never reach the limit, so the overlay curves go without it."""
        for curve in (self.overlay.reference_curve, self.overlay.selection_curve, self.overlay.link_curve):
            self.assertIsNone(curve.opts["dynamicRangeLimit"])
        self.overlay.reference.visible = True
        self.overlay.apply_style()
        self.draw(1)
        self.paint()
        item = self.overlay.reference_curve.curve
        path = item.getPath()
        self.assertGreater(path.elementCount(), 0)
        vb = self.plot.getPlotItem().vb
        for factor in (0.8, 0.8, 1.25):
            vb.scaleBy((factor, factor))
            self.paint()
            self.assertIs(item.getPath(), path, "the path was rebuilt by a zoom")


if __name__ == "__main__":
    unittest.main()

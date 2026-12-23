"""Tests for the Image panel's slider ribbon (frame icon controls, Play,
slideshow settings) and the right-click menu that shares its icon widget.

A real `QApplication` built in-process, never `.exec()`; real widgets and TIFF
files; driven by button `.click()` and direct method calls. The slideshow is
stepped by calling the controller's `_step` (deterministic) except for one test
that lets the real timer run.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

from PyQt6 import QtWidgets
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtTest import QTest

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.dataset import DatasetModule
    from lspr_imaging_app.dataset.model import ImageDataset, ImageKey, ImageRecord
    from lspr_imaging_app.image_tools import (
        ActiveToolModule,
        BackgroundModule,
        ChromaticModule,
        GeometryModule,
        MaskModule,
        MaskScopeModule,
    )
    from lspr_imaging_app.panels.image import ImagePanel
    from lspr_imaging_app.panels.image.frame_tools import FrameToolsWidget
    from lspr_imaging_app.panels.image.mark_colors import EVENT_COLOR, MASK_COLOR, cube_color, wavelength_color
    from lspr_imaging_app.panels.image.slideshow import (
        END_CUBE,
        MODE_ALL,
        MODE_EVENTS,
        MODE_MASK_STATES,
        MODE_ONE_WAVELENGTH,
        MODE_ROI_STATES,
        SlideshowSettings,
    )
    from lspr_imaging_app.panels.image.slideshow_ribbon_controls import MODES, mode_icon
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.selection import HighlightRangeModule, ReferenceFrameModule, SelectionModule
    from lspr_imaging_app.selection.frame_roles_module import FrameRolesModule
    from lspr_imaging_app.selection.reference_frame_module import MODE_MANUAL
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402
import tifffile  # noqa: E402


def _pump(seconds: float = 0.4) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _APP.processEvents()
        time.sleep(0.01)


def _write_dataset(root: Path) -> ImageDataset:
    records = []
    rng = np.random.default_rng(5)
    for cube in (0, 1):
        for wavelength in (500.0, 550.0, 600.0):
            path = root / f"c{cube}_w{int(wavelength)}.tif"
            tifffile.imwrite(str(path), rng.uniform(100.0, 200.0, size=(32, 40)).astype(np.float32))
            records.append(ImageRecord(key=ImageKey(wavelength_nm=wavelength, spectral_cube_index=cube), path=path))
    return ImageDataset(folder=root, records=records, source_format="image_stack")


class SliderRibbonTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dataset = DatasetModule()
        self.selection = SelectionModule()
        self.reference = ReferenceFrameModule()
        self.roles = FrameRolesModule(self.dataset, self.reference)
        self.panel = ImagePanel(
            self.dataset, GeometryModule(), MaskModule(), ChromaticModule(), BackgroundModule(),
            RoiToolbox(), self.selection, ActiveToolModule(), self.reference, HighlightRangeModule(),
            mask_scope=MaskScopeModule(), frame_roles=self.roles,
        )
        self.tools = self.panel.navigation.slider_ribbon.frame_tools
        self.dataset.load_dataset(_write_dataset(Path(self._tmp.name)))
        _pump()
        self.selection.set_cube(0)
        self.selection.set_wavelength(550.0)

    def tearDown(self) -> None:
        self.panel.navigation.slideshow.stop()
        self.panel._renderer.stop()
        self._tmp.cleanup()

    # -- icon controls ----------------------------------------------------------

    def test_ignore_wavelength_icon_ignores_it_in_all_cubes_and_shows_it(self) -> None:
        self.tools._ignore_wl.click()
        self.assertEqual(self.roles.ignored_wavelengths(), (550.0,))
        self.assertTrue(self.tools._ignore_wl.isChecked())
        self.assertTrue(self.tools._ignore_clear.isEnabled())
        self.assertIn("550 nm", self.tools._ignore_wl.toolTip())
        self.tools._ignore_wl.click()  # toggles back
        self.assertEqual(self.roles.ignored_wavelengths(), ())

    def test_ignore_cube_and_eraser_clears_both(self) -> None:
        self.tools._ignore_cube.click()
        self.tools._ignore_wl.click()
        self.assertEqual((self.roles.ignored_cubes(), self.roles.ignored_wavelengths()), ((0,), (550.0,)))
        self.tools._ignore_clear.click()
        self.assertEqual((self.roles.ignored_cubes(), self.roles.ignored_wavelengths()), ((), ()))
        self.assertFalse(self.tools._ignore_clear.isEnabled())

    def test_clear_all_ignores_clears_other_cubes_and_wavelengths_in_one_undo(self) -> None:
        self.roles.set_cube_ignored(1, True)
        self.roles.set_wavelength_ignored(600.0, True)
        self.assertFalse(self.tools._ignore_clear.isEnabled())  # nothing ignored at the frame shown
        self.assertTrue(self.tools._ignore_clear_all.isEnabled())
        self.tools._ignore_clear_all.click()
        self.assertEqual((self.roles.ignored_cubes(), self.roles.ignored_wavelengths()), ((), ()))
        self.assertFalse(self.tools._ignore_clear_all.isEnabled())
        undo_manager.undo()
        self.assertEqual((self.roles.ignored_cubes(), self.roles.ignored_wavelengths()), ((1,), (600.0,)))

    def test_dark_pick_and_eraser(self) -> None:
        self.assertFalse(self.tools._dark_clear.isEnabled())  # no 0 nm in this dataset: no dark
        self.tools._dark_pick.click()
        self.assertEqual(self.roles.dark_wavelength(), 550.0)
        self.assertTrue(self.tools._dark_pick.isChecked())
        self.tools._dark_clear.click()
        self.assertIsNone(self.roles.dark_wavelength())

    def test_reference_icons(self) -> None:
        self.selection.set_cube(1)
        self.selection.set_wavelength(600.0)
        self.tools._set_ref.click()
        self.assertEqual(self.reference.mode(), MODE_MANUAL)
        self.assertEqual(self.reference.manual_frame(), (1, 600.0))

    def test_go_to_reference_moves_both_sliders_to_the_reference_frame(self) -> None:
        from PyQt6.QtWidgets import QToolButton

        group = self.tools._go_ref.parentWidget()
        self.assertEqual(  # the first icon of the Reference group, from the left
            group.findChildren(QToolButton)[:3], [self.tools._go_ref, self.tools._set_ref, self.tools._find_ref]
        )
        self.assertFalse(self.tools._go_ref.isEnabled())  # no reference frame yet
        self.assertIn("no reference frame", self.tools._go_ref.toolTip())
        self.selection.set_cube(1)
        self.selection.set_wavelength(600.0)
        self.tools._set_ref.click()
        self.assertTrue(self.tools._go_ref.isEnabled())
        self.assertNotIn("no reference frame", self.tools._go_ref.toolTip())
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        _pump(0.1)
        self.tools._go_ref.click()
        _pump(0.1)
        self.assertEqual((self.selection.current_cube(), self.selection.current_wavelength()), (1, 600.0))
        # ... and the sliders follow: cube 1 is index 1 of cubes (0, 1); 600 nm is index 2 of (500, 550, 600).
        self.assertEqual((self.panel.navigation.cube_slider.value(), self.panel.navigation.wavelength_slider.value()), (1, 2))
        # The right-click menu has the same icon, and it closes the menu like every other one.
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        menu_tools = FrameToolsWidget(stacked=True)
        self.panel._connect_frame_tools(menu_tools)
        menu_tools.refresh(self.panel._frame_tools_state())
        closed: list[bool] = []
        menu_tools.used.connect(lambda: closed.append(True))
        menu_tools._go_ref.click()
        self.assertEqual((self.selection.current_cube(), self.selection.current_wavelength()), (1, 600.0))
        self.assertEqual(closed, [True])

    def test_dock_role_field_names_a_reference_dark_or_ignored_frame_in_its_slider_colour(self) -> None:
        colors = self.panel.navigation.slider_colors
        self.reference.set_manual_frame(1, 600.0)
        self.panel._frame_text.show_frame(1, 600.0)
        role = self.panel.frame_columns()[4]
        self.assertEqual((role.text, role.color), ("Reference", colors.color("reference")))
        self.panel._frame_text.show_frame(0, 500.0)
        self.assertEqual(self.panel.frame_columns()[4].text, "")  # a plain frame: the field is empty, not gone
        self.assertIsNone(self.panel.frame_columns()[4].color)
        self.roles.set_wavelength_ignored(500.0, True)
        self.panel._frame_text.show_frame(0, 500.0)
        role = self.panel.frame_columns()[4]
        self.assertEqual((role.text, role.color), ("Ignored", colors.color("ignored")))
        self.roles.set_dark(550.0)
        self.panel._frame_text.show_frame(0, 550.0)
        role = self.panel.frame_columns()[4]
        self.assertEqual((role.text, role.color), ("Dark background", colors.color("dark")))

    def test_unit_button_names_the_unit_a_click_switches_to(self) -> None:
        # No acquisition timing in this dataset: switching to time is not offered.
        self.assertEqual(self.tools._unit.text(), "(t)")
        self.assertFalse(self.tools._unit.isEnabled())
        self.assertIn("Needs acquisition metadata", self.tools._unit.toolTip())

    def test_every_button_has_a_tooltip(self) -> None:
        for button in self.tools._buttons():
            self.assertTrue(button.toolTip(), button)

    def test_buttons_disabled_with_no_dataset(self) -> None:
        self.dataset.clear_dataset()
        _pump(0.1)
        self.assertFalse(self.tools._ignore_wl.isEnabled())
        self.assertFalse(self.panel.navigation.slider_ribbon._play.isEnabled())

    def test_context_menu_widget_runs_the_same_commands_and_closes(self) -> None:
        menu_tools = FrameToolsWidget(stacked=True)
        self.panel._connect_frame_tools(menu_tools)
        menu_tools.refresh(self.panel._frame_tools_state())
        closed: list[bool] = []
        menu_tools.used.connect(lambda: closed.append(True))
        menu_tools._ignore_cube.click()
        self.assertEqual(self.roles.ignored_cubes(), (0,))
        self.assertEqual(closed, [True])

    def test_the_slider_menu_is_deleted_after_it_closes(self) -> None:
        """A right-click menu calls deleteLater after exec: each right-click used to leave a hidden menu with its frame icons behind."""
        from unittest import mock

        from PyQt6.QtCore import QEvent

        slider = self.panel.navigation.cube_slider
        with mock.patch.object(QtWidgets.QMenu, "exec", return_value=None):
            for _ in range(3):
                self.panel._show_slider_menu(slider, QPoint(5, 5))
        QtWidgets.QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        self.assertEqual(slider.findChildren(QtWidgets.QMenu), [])

    def test_a_unit_switch_without_timing_says_why_in_the_status_bar(self) -> None:
        messages: list[str] = []
        self.panel.tool_status_changed.connect(messages.append)
        self.panel._toggle_cube_unit()  # what a double-click on the Cube title does
        self.assertTrue(any("per-image timing" in message for message in messages), messages)
        self.assertIn("per-image timing", self.panel.navigation.cube_title.toolTip())

    def test_ignore_dark_and_skip_icons_wear_the_slider_colours_even_a_picked_one(self) -> None:
        """One colour per frame role (2026-12-17): ticks, dock subtitle, frame icons and the Skip icons."""
        from lspr_imaging_app.panels.image.slider_colors import default_color

        self.tools._dark_pick.click()  # 550 nm is the dark now
        self.assertEqual(self.tools._icon_keys[self.tools._dark_pick], ("color-picker", default_color("dark")))
        self.panel._on_slider_color_changed("ignored", "#00ff00")
        self.panel._on_slider_color_changed("dark", "#0000ff")
        self.tools._ignore_cube.click()
        self.assertEqual(self.tools._icon_keys[self.tools._ignore_cube], ("cube", "#00ff00"))
        self.assertEqual(self.tools._icon_keys[self.tools._dark_pick], ("color-picker", "#0000ff"))
        settings_panel = self.panel.navigation.slider_ribbon._settings_panel
        self.assertEqual(settings_panel._role_colors, {"ignored": "#00ff00", "dark": "#0000ff"})
        self.panel._on_slider_color_changed("ignored", None)  # Reset: the theme's colour again, everywhere
        self.assertEqual(self.tools._icon_keys[self.tools._ignore_cube], ("cube", default_color("ignored")))
        self.assertEqual(settings_panel._role_color("ignored"), default_color("ignored"))

    def test_the_mode_button_says_only_play_follows_the_mode(self) -> None:
        tip = self.panel.navigation.slider_ribbon._mode_button.toolTip()
        self.assertTrue(tip.startswith("Play steps through:"), tip)
        self.assertNotIn("wheel", tip)

    # -- Find reference runs only on a click ---------------------------------------

    def test_find_reference_runs_only_when_clicked_and_stores_a_fixed_frame(self) -> None:
        from lspr_imaging_app.selection.reference_auto_task import ReferenceAutoFind

        finder = ReferenceAutoFind(self.dataset, self.selection, self.reference, self.roles)
        self.selection.set_cube(1)  # previewing cubes never starts a scan
        self.selection.set_cube(0)
        self.assertFalse(finder.is_running())
        self.assertIsNone(self.reference.manual_frame())
        self.tools._find_ref.click()
        self.assertTrue(finder.is_running())
        deadline = time.monotonic() + 10
        while finder.is_running() and time.monotonic() < deadline:
            _pump(0.05)
        frame = self.reference.manual_frame()
        self.assertIsNotNone(frame)
        self.assertEqual(frame[0], 0)
        self.assertEqual(self.reference.mode(), MODE_MANUAL)
        self.selection.set_cube(1)  # the result stays fixed while other cubes are viewed
        _pump(0.2)
        self.assertFalse(finder.is_running())
        self.assertEqual(self.reference.manual_frame(), frame)

    def test_the_dividers_line_up_with_the_icons_not_with_the_captions(self) -> None:
        """Maintainer (2026-10-18): the | between the groups was centred on the whole group, caption included,
        so it sat above the icons' centre. It must span the icon row: same centre, and at least as tall as the buttons."""
        from PyQt6.QtWidgets import QFrame

        self.panel.show()
        _pump(0.2)
        ribbon = self.panel.navigation.slider_ribbon

        def centre_y(widget) -> float:  # in the ribbon's coordinates, whatever the widget's own parent is
            return ribbon.mapFromGlobal(widget.mapToGlobal(widget.rect().center())).y()

        dividers = [
            frame for frame in ribbon.findChildren(QFrame) if frame.frameShape() == QFrame.Shape.VLine and frame.isVisibleTo(ribbon)
        ]
        self.assertEqual(len(dividers), 6, "2 inside the frame tools (Reference | Ignore | Dark) + 4 between the groups")
        icon = self.tools._go_ref
        for divider in dividers:
            self.assertAlmostEqual(centre_y(divider), centre_y(icon), delta=1.0)
            self.assertGreaterEqual(divider.height(), icon.height())
        self.assertAlmostEqual(centre_y(ribbon._play), centre_y(icon), delta=1.0)  # the icons share one row

    # -- roll up / down ---------------------------------------------------------

    def test_handle_rolls_the_ribbon_up_and_down_and_remembers(self) -> None:
        from lspr_imaging_app.panels.ui_state import UiStateStore

        drawer = self.panel.navigation.ribbon_drawer
        store = UiStateStore()
        self.panel.restore_ui_state(store)
        self.panel.show()
        _pump(0.1)
        self.assertTrue(drawer.is_expanded())
        self.assertTrue(drawer._handle.isHidden())  # no handle while the ribbon is shown
        QTest.mouseDClick(drawer.content, Qt.MouseButton.LeftButton, pos=QPoint(drawer.content.width() - 5, 3))  # the ribbon sits inside the scrolling wrapper
        _pump(0.4)  # the roll-up is animated
        self.assertFalse(drawer.is_expanded())
        self.assertTrue(drawer.ribbon.isHidden())
        self.assertFalse(drawer._handle.isHidden())
        self.assertLessEqual(drawer._handle.mapTo(drawer, drawer._handle.rect().topLeft()).x(), 2)  # at the left edge, not centred
        self.assertIs(store.get("image/slider_ribbon_open"), False)
        drawer._handle.click()
        _pump(0.4)
        self.assertTrue(drawer.is_expanded())
        self.assertFalse(drawer.ribbon.isHidden())
        self.assertGreater(drawer.ribbon.height(), 10)
        self.assertIs(store.get("image/slider_ribbon_open"), True)
        # A saved "rolled up" state comes back without animating.
        store.set("image/slider_ribbon_open", False)
        self.panel.restore_ui_state(store)
        self.assertFalse(drawer.is_expanded())
        self.panel.hide()

    # -- slideshow --------------------------------------------------------------

    def test_default_interval_is_half_a_second_without_timing_and_scales_with_speed(self) -> None:
        show = self.panel.navigation.slideshow
        self.assertAlmostEqual(show.interval_seconds(), 0.5)
        show.set_settings(SlideshowSettings(speed=10))
        self.assertAlmostEqual(show.interval_seconds(), 0.05)
        show.set_settings(SlideshowSettings(speed=20))
        self.assertAlmostEqual(show.interval_seconds(), 0.025)

    def test_play_steps_through_frames_and_stops_at_the_end(self) -> None:
        show = self.panel.navigation.slideshow
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        show.play()
        self.assertTrue(show.is_playing())
        visited = [(self.selection.current_cube(), self.selection.current_wavelength())]
        for _ in range(10):
            show._advance()
            visited.append((self.selection.current_cube(), self.selection.current_wavelength()))
            if not show.is_playing():
                break
        self.assertEqual(visited[:6], [(0, 500.0), (0, 550.0), (0, 600.0), (1, 500.0), (1, 550.0), (1, 600.0)])
        self.assertFalse(show.is_playing())

    def test_play_at_the_end_restarts_from_the_beginning(self) -> None:
        show = self.panel.navigation.slideshow
        self.selection.set_cube(1)
        self.selection.set_wavelength(600.0)
        show.play()
        self.assertEqual((self.selection.current_cube(), self.selection.current_wavelength()), (0, 500.0))
        show.stop()

    def test_the_real_timer_advances_frames(self) -> None:
        show = self.panel.navigation.slideshow
        show.set_settings(SlideshowSettings(speed=10))
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        show.play()
        _pump(0.3)
        show.stop()
        self.assertNotEqual((self.selection.current_cube(), self.selection.current_wavelength()), (0, 500.0))

    def test_fast_play_still_redraws_while_steps_keep_arriving(self) -> None:
        """The redraw timer must be a throttle while playing: a restarting debounce
        never fired at 5x+ (measured: 4 of 52 steps drawn)."""
        show = self.panel.navigation.slideshow
        shown: list[float] = []
        self.panel.image_rendered.connect(lambda _img, _cube, wl: shown.append(wl))
        show.set_settings(SlideshowSettings(speed=10, repeat=True))  # 50 ms steps
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        _pump(0.3)
        shown.clear()
        show.play()
        _pump(1.0)
        show.stop()
        self.assertGreaterEqual(len(shown), 5)  # about 10-20 steps ran; with the debounce there was 1 or 0

    def test_slow_renders_are_still_shown_while_playing(self) -> None:
        """A render slower than the redraw interval is superseded on arrival every time;
        Play must show the newest arrived frame anyway (it once showed none)."""
        renderer = self.panel._renderer
        original = renderer._load_plane

        def slow(cube: int, wavelength: float):
            time.sleep(0.08)
            return original(cube, wavelength)

        renderer._load_plane = slow
        shown: list[float] = []
        self.panel.image_rendered.connect(lambda _img, _cube, wl: shown.append(wl))
        show = self.panel.navigation.slideshow
        show.set_settings(SlideshowSettings(speed=10, repeat=True))
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        _pump(0.4)
        shown.clear()
        show.play()
        _pump(1.5)
        show.stop()
        _pump(0.3)
        self.assertGreaterEqual(len(shown), 4)
        self.assertGreaterEqual(len(set(shown)), 2)  # different frames, not one repeated

    def test_while_playing_the_read_ahead_follows_the_play_order_without_a_quiet_period(self) -> None:
        calls = []
        renderer = self.panel._renderer
        original = renderer.prefetch
        renderer.prefetch = lambda keys, **kw: (calls.append((list(keys), kw)), original(keys, **kw))[1]
        show = self.panel.navigation.slideshow
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        self.assertEqual(show.upcoming_frames(3), [])  # not playing: nothing
        show.play()
        self.assertEqual(show.upcoming_frames(3), [(0, 550.0), (0, 600.0), (1, 500.0)])
        calls.clear()
        self.panel._request_prefetch(0, 500.0)
        keys, kwargs = calls[-1]
        self.assertEqual(keys, [(0, 550.0), (0, 600.0), (1, 500.0)])
        self.assertEqual(kwargs, {"quiet_seconds": 0.0})
        show.set_settings(SlideshowSettings(mode="one_wavelength"))
        self.assertEqual(show.upcoming_frames(3), [(1, 500.0)])  # skip cubes at 500 nm: only two cubes
        show.stop()
        calls.clear()
        self.panel._request_prefetch(0, 500.0)  # not playing: the usual neighbour order, usual quiet period
        self.assertEqual(calls[-1][1], {})
        self.assertIn((0, 550.0), calls[-1][0])

    def test_fast_roi_outlines_are_thin_only_while_playing_and_only_when_switched_on(self) -> None:
        from lspr_imaging_app.panels.image.roi_overlay import SAMPLE_WIDTH, SAMPLE_WIDTH_FAST

        circles = self.panel.canvas.roi_overlay.sample_circles
        settings_panel = self.panel.navigation.slider_ribbon._settings_panel
        show = self.panel.navigation.slideshow
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        self.assertFalse(show.settings().thin_roi_outline)  # off by default: the look does not change unasked
        show.play()
        self.assertEqual(circles.width, SAMPLE_WIDTH)  # playing, option off
        settings_panel._thin_outline.click()  # switched on while playing: applies at once
        self.assertTrue(show.settings().thin_roi_outline)
        self.assertEqual(circles.width, SAMPLE_WIDTH_FAST)
        show.stop()
        self.assertEqual(circles.width, SAMPLE_WIDTH)  # back to normal when Play stops
        show.play()
        self.assertEqual(circles.width, SAMPLE_WIDTH_FAST)
        settings_panel._thin_outline.click()  # switched off while playing
        self.assertEqual(circles.width, SAMPLE_WIDTH)
        show.stop()

    def test_play_announces_itself_to_the_other_panels(self) -> None:
        playing_events = []
        self.panel.playback_changed.connect(playing_events.append)
        show = self.panel.navigation.slideshow
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        show.play()
        show.stop()
        self.assertEqual(playing_events, [True, False])

    def test_there_is_no_calm_histogram_option_any_more(self) -> None:
        """Removed 2026-12-17: the Histogram keeps up with Play by itself (update when ready)."""
        settings_panel = self.panel.navigation.slider_ribbon._settings_panel
        self.assertFalse(hasattr(settings_panel, "_calm_histogram"))
        self.assertFalse(hasattr(show_settings := self.panel.navigation.slideshow.settings(), "calm_histogram"), show_settings)

    def test_play_waits_for_the_previous_frame_to_be_shown(self) -> None:
        show = self.panel.navigation.slideshow
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        show.play()
        show._advance()  # a step is made; its image is not on screen yet
        after_first = self.selection.current_wavelength()
        show._step()  # the timer slot: must wait
        self.assertEqual(self.selection.current_wavelength(), after_first)
        show.frame_displayed()
        show._step()
        self.assertNotEqual(self.selection.current_wavelength(), after_first)
        show.stop()

    def test_steps_keep_a_fixed_rate_even_when_a_step_itself_takes_time(self) -> None:
        """The next step is due one interval after the previous one BEGAN: a 40 ms step with a 100 ms
        interval re-arms the timer for ~60 ms, not 100 ms (which made every cycle step cost + interval)."""
        show = self.panel.navigation.slideshow
        show.interval_seconds = lambda: 0.100
        slow = self.selection.set_wavelength

        def slow_set_wavelength(value):
            time.sleep(0.04)
            slow(value)

        self.selection.set_wavelength = slow_set_wavelength
        self.selection.set_cube(0)
        slow(500.0)
        show.play()
        show._advance()
        interval = show._timer.interval()
        show.stop()
        _pump(0.2)
        self.assertTrue(40 <= interval <= 75, f"timer re-armed for {interval} ms; a step that took 40 ms of a 100 ms interval leaves ~60")
        self.assertEqual(show._timer.timerType(), Qt.TimerType.PreciseTimer)

    def test_pipelined_play_steps_inside_the_display_call_and_submits_the_render_request_at_once(self) -> None:
        show = self.panel.navigation.slideshow
        renderer = self.panel._renderer
        submitted = []
        original = renderer.submit
        renderer.submit = lambda request: (submitted.append(request.wavelength_nm), original(request))[1]
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        _pump(0.3)
        show.play()
        show._advance()  # a step is made, its image not shown yet (no event loop runs before the asserts below)
        first = self.selection.current_wavelength()
        show._step()  # the timer fires while the frame is on its way: no polling, it only notes that a step is due
        self.assertEqual(self.selection.current_wavelength(), first)
        self.assertTrue(show._step_due)
        submitted.clear()
        show.frame_displayed()  # now the step runs, inside this very call ...
        self.assertNotEqual(self.selection.current_wavelength(), first)
        self.assertEqual(submitted, [self.selection.current_wavelength()])  # ... and its render request is already sent
        self.assertFalse(show._step_due)
        show.stop()
        _pump(0.2)

    def _newest_result(self):
        """Request a frame for the current selection and return a finished result for it (as the render thread would)."""
        from dataclasses import replace

        from lspr_imaging_app.panels.image.render import RenderResult

        requests = []
        original = self.panel._renderer.submit
        self.panel._renderer.submit = lambda request: (requests.append(request), original(request))[1]
        try:
            self.panel._redraw()
        finally:
            self.panel._renderer.submit = original
        return RenderResult(request=replace(requests[-1]), image=np.ones((8, 8), dtype=np.float32))

    def test_while_playing_the_canvas_repaints_once_per_frame_shown_after_the_other_plots_marked_theirs(self) -> None:
        """2026-11-11 (`play_repaint.py`): no automatic repaints during Play; `play_frame_shown` (the Sensorgram's cursor strip) comes just before
        the canvas's own repaint; the canvas's normal mode and a repaint come back when Play stops."""
        from PyQt6.QtWidgets import QGraphicsView

        show = self.panel.navigation.slideshow
        view = self.panel.canvas.view
        events: list[str] = []
        viewport = view.viewport()
        viewport.update = lambda *args: events.append("canvas repaint")
        self.panel.play_frame_shown.connect(lambda: events.append("other plots"))
        normal = view.viewportUpdateMode()
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        _pump(0.3)
        show.hold_frame_s = 0.0
        show.play()
        self.assertEqual(view.viewportUpdateMode(), QGraphicsView.ViewportUpdateMode.NoViewportUpdate)
        events.clear()
        self.panel._on_rendered(self._newest_result())
        self.assertEqual(events, ["other plots", "canvas repaint"])
        events.clear()
        show.stop()
        self.assertEqual(view.viewportUpdateMode(), normal)
        self.assertIn("canvas repaint", events)
        events.clear()
        self.panel._on_rendered(self._newest_result())  # not playing: no extra repaint of its own
        self.assertNotIn("other plots", events)
        _pump(0.2)

    def test_a_frame_arriving_just_before_the_next_step_is_shown_with_that_step(self) -> None:
        """2026-11-11: shown at once, the image and the step's widgets reached the screen in two window repaints."""
        show = self.panel.navigation.slideshow
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        _pump(0.3)
        show.hold_frame_s = 3600.0  # the next step is always "soon" for this test
        show.play()
        result = self._newest_result()
        shown_before = self.panel._last_shown_serial
        stepped_from = self.selection.current_wavelength()
        self.panel._on_rendered(result)
        self.assertEqual(self.panel._last_shown_serial, shown_before, "held, not shown yet")
        self.assertIs(self.panel._held_result, result)
        self.assertTrue(self.panel.render_pending())  # other panels keep waiting for the image
        show._step()  # the timer: the held frame is shown and the step made, in this one call
        self.assertEqual(self.panel._last_shown_serial, result.request.serial)
        self.assertIsNone(self.panel._held_result)
        self.assertNotEqual(self.selection.current_wavelength(), stepped_from)
        show.stop()
        _pump(0.2)

    def test_a_frame_far_from_the_next_step_is_shown_at_once_and_stop_drops_a_held_one(self) -> None:
        show = self.panel.navigation.slideshow
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        _pump(0.3)
        show.hold_frame_s = 0.0  # never "soon": a slow show adds no delay
        show.play()
        result = self._newest_result()
        self.panel._on_rendered(result)
        self.assertEqual(self.panel._last_shown_serial, result.request.serial)
        show.hold_frame_s = 3600.0
        held = self._newest_result()
        self.panel._on_rendered(held)
        self.assertIs(self.panel._held_result, held)
        show.stop()
        self.assertIsNone(self.panel._held_result)
        _pump(0.2)

    def test_an_older_result_does_not_release_the_brake_while_a_newer_request_is_in_flight(self) -> None:
        from dataclasses import replace

        from lspr_imaging_app.panels.image.render import RenderResult

        show = self.panel.navigation.slideshow
        renderer = self.panel._renderer
        requests = []
        original = renderer.submit
        renderer.submit = lambda request: (requests.append(request), original(request))[1]
        acks = []
        show.frame_displayed = lambda *args: acks.append(1)
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        _pump(0.3)
        show.play()
        requests.clear()
        self.panel._redraw()
        self.panel._redraw()  # two requests in flight: the second is the newest
        older, newest = requests[-2], requests[-1]
        image = np.ones((8, 8), dtype=np.float32)
        acks.clear()
        self.panel._on_rendered(RenderResult(request=replace(older), image=image))
        self.assertEqual(acks, [], "an older frame is shown, but a newer one is still coming: no release")
        self.panel._on_rendered(RenderResult(request=replace(newest), image=image))
        self.assertEqual(acks, [1], "the newest frame releases the brake")
        show.stop()

    def test_a_slow_gui_gets_fewer_steps_instead_of_dropped_ones(self) -> None:
        """Each plane read takes 150 ms (a slow disk) while Play asks for a step every 50 ms. Without
        back-pressure about two of three steps were thrown away unseen (and in the real app the screen
        fell up to 16 s behind); with it Play steps only as fast as frames can be produced."""
        renderer = self.panel._renderer
        original = renderer._load_plane

        def slow(cube: int, wavelength: float):
            time.sleep(0.15)
            return original(cube, wavelength)

        renderer._load_plane = slow
        show = self.panel.navigation.slideshow
        show.set_settings(SlideshowSettings(speed=10, repeat=True))
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        _pump(0.4)
        show.play()
        _pump(2.5)
        show.stop()
        fields = self.panel._playback_stats.total_fields()
        self.assertGreaterEqual(fields["shown"], 5)
        self.assertLessEqual(fields["steps"] - fields["shown"], 2, fields)  # without back-pressure: about half the steps

    # -- overlay redraws skipped while nothing they draw has changed ----------------------

    def _count_roi_draws(self):
        calls = []
        original = self.panel.canvas.roi_overlay.draw
        self.panel.canvas.roi_overlay.draw = lambda *a, **k: (calls.append(1), original(*a, **k))[1]
        return calls

    def test_roi_overlay_is_not_redrawn_on_a_plain_wavelength_step_but_is_when_anything_changes(self) -> None:
        roi_toolbox = self.panel._roi_toolbox
        roi_id = roi_toolbox.add_roi(20.0, 15.0, sample_diameter_px=6.0)
        self.panel._redraw()
        draws = self._count_roi_draws()

        self.selection.set_wavelength(550.0)
        self.panel._redraw()
        self.selection.set_wavelength(600.0)
        self.panel._redraw()
        self.assertEqual(len(draws), 0, "a wavelength step alone must not redraw the ROI overlay")

        roi_toolbox.move_roi(roi_id, 25.0, 15.0)  # an edit
        self.panel._redraw()
        self.assertEqual(len(draws), 1)
        self.selection.set_roi_selection({roi_id})  # a selection change
        self.panel._redraw()
        self.assertEqual(len(draws), 2)
        self.selection.set_cube(1)  # another cube, but no ROI has a per-cube timeline: the circles are the same
        self.panel._redraw()
        self.assertEqual(len(draws), 2)
        roi_toolbox.move_roi(roi_id, 26.0, 15.0, cube=1, scope="persistent")  # now a ROI differs from cube 1 on
        self.panel._redraw()
        self.assertEqual(len(draws), 3)
        self.selection.set_cube(0)  # with a timeline the cube matters
        self.panel._redraw()
        self.assertEqual(len(draws), 4)
        self.panel._draw_roi_overlay()  # a forced redraw (style / label change) always draws
        self.assertEqual(len(draws), 5)
        self.panel._redraw()  # and then nothing is pending
        self.assertEqual(len(draws), 5)

    def test_roi_overlay_follows_a_chromatic_shift_that_differs_between_wavelengths(self) -> None:
        import numpy as np

        self.panel._roi_toolbox.add_roi(20.0, 15.0, sample_diameter_px=6.0)
        self.panel._redraw()
        draws = self._count_roi_draws()
        shifted = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 2.0]])
        original = self.panel._chromatic.affine_for
        self.panel._chromatic.affine_for = lambda frame: shifted if frame[1] == 600.0 else original(frame)
        self.selection.set_wavelength(600.0)
        self.panel._redraw()
        self.assertEqual(len(draws), 1)  # this frame's affine differs: redrawn at the shifted place
        self.selection.set_wavelength(500.0)
        self.panel._redraw()
        self.assertEqual(len(draws), 2)  # and back

    def test_the_real_call_sites_emit_structured_log_events(self) -> None:
        """Dataset load, plane reads, render frames, @instrumented commands and the playback
        summary all reach the log as events with fields (the Log panel / JSONL file read these)."""
        import logging

        from lspr_imaging_app.applog.handlers import RingBufferHandler

        ring = RingBufferHandler()
        root = logging.getLogger()
        old_level = root.level
        root.setLevel(logging.DEBUG)
        root.addHandler(ring)
        try:
            from lspr_imaging_app.dataset import io as dataset_io

            dataset_io._load_image_array_cached.cache_clear()  # so the next frames are real reads
            self.dataset.load_dataset(self.dataset._dataset)  # a reload: planes are read from disk again
            self.selection.set_cube(0)
            self.selection.set_wavelength(500.0)
            _pump(0.5)
            show = self.panel.navigation.slideshow
            show.set_settings(SlideshowSettings(speed=10, repeat=True))
            show.play()
            _pump(1.2)
            show.stop()
            _pump(0.2)
        finally:
            root.removeHandler(ring)
            root.setLevel(old_level)
        by_event: dict[str, list] = {}
        for entry in ring.snapshot():
            if entry.event:
                by_event.setdefault(entry.event, []).append(entry)
        self.assertIn("dataset.loaded", by_event)
        self.assertEqual(by_event["dataset.loaded"][0].fields["planes"], 6)
        self.assertIn("dataset.plane_read", by_event)
        self.assertEqual(by_event["dataset.plane_read"][0].fields["source"], "disk")
        frame = by_event["render.frame"][0]
        self.assertTrue({"cube", "wl", "load_ms", "prep_ms"} <= set(frame.fields))
        self.assertIsNotNone(frame.dur_ms)
        self.assertTrue(any(name.startswith("DatasetModule.") for name in by_event))  # @instrumented
        summary = by_event["playback.summary"][0].fields
        self.assertGreater(summary["shown"], 0)
        self.assertIn("lag_ms", summary)

    def test_playing_reports_stats_to_the_status_bar_and_a_summary_at_the_end(self) -> None:
        messages: list[str] = []
        self.panel.tool_status_changed.connect(messages.append)
        show = self.panel.navigation.slideshow
        show.set_settings(SlideshowSettings(speed=10, repeat=True))
        show.play()
        _pump(1.4)
        show.stop()
        self.assertTrue(any(m.startswith("Slideshow:") and m.endswith(" fps") for m in messages), messages)
        self.assertTrue(messages[-1].startswith("Slideshow finished:"), messages[-1])

    def test_ignored_frames_are_skipped_by_the_show(self) -> None:
        self.roles.set_wavelength_ignored(550.0, True)
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        self.panel.navigation.slideshow.play()
        self.panel.navigation.slideshow._advance()
        self.assertEqual(self.selection.current_wavelength(), 600.0)

    def test_skip_icons_decide_whether_ignored_and_dark_frames_are_shown(self) -> None:
        show, panel = self.panel.navigation.slideshow, self.panel.navigation.slider_ribbon._settings_panel
        self.roles.set_wavelength_ignored(550.0, True)
        self.roles.set_dark(600.0)

        def frame_after_500_of_cube_0() -> tuple[int, float]:
            self.selection.set_cube(0)
            self.selection.set_wavelength(500.0)
            show.play()
            show._advance()
            show.stop()
            return (self.selection.current_cube(), self.selection.current_wavelength())

        settings = show.settings()
        self.assertEqual((settings.skip_ignored, settings.skip_dark), (True, False))  # the defaults
        self.assertEqual(frame_after_500_of_cube_0(), (0, 600.0))  # ignored 550 skipped, dark 600 shown
        panel._skip_ignored.click()  # now show ignored frames too
        self.assertEqual(frame_after_500_of_cube_0(), (0, 550.0))
        panel._skip_ignored.click()
        panel._skip_dark.click()  # skip both: 550 is ignored and 600 is dark, so on to cube 1
        self.assertEqual((show.settings().skip_ignored, show.settings().skip_dark), (True, True))
        self.assertEqual(frame_after_500_of_cube_0(), (1, 500.0))

    def test_play_rotates_fast_and_the_stopped_frame_is_redrawn_exactly(self) -> None:
        """Fast while moving, exact at rest (2026-10-20): frames requested while Play runs are rotated bilinearly;
        when Play stops, the frame it stopped on is requested again with the exact (Lanczos4) rotation."""
        self.panel._geometry.set_image_tools_enabled(True)
        self.panel._geometry.set_rotation(3.0)
        _pump()
        requests = []
        submit = self.panel._renderer.submit
        self.panel._renderer.submit = lambda request: (requests.append(request), submit(request))[1]
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        show = self.panel.navigation.slideshow
        show.play()
        show._advance()
        _pump()
        self.assertTrue(requests and all(r.fast_rotation for r in requests), [r.fast_rotation for r in requests])
        requests.clear()
        show.stop()
        _pump()
        self.assertTrue(requests, "no redraw after Play stopped")
        self.assertFalse(requests[-1].fast_rotation)

    def test_play_without_rotation_still_redraws_the_stopped_frame_exactly(self) -> None:
        """The fast grey picture (2026-10-21) is used for any frame with no-data pixels, so the stopped frame is
        requested again with the exact one even when no rotation is set."""
        requests = []
        submit = self.panel._renderer.submit
        self.panel._renderer.submit = lambda request: (requests.append(request), submit(request))[1]
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        show = self.panel.navigation.slideshow
        show.play()
        show._advance()
        _pump()
        self.assertTrue(requests and all(r.fast_rotation for r in requests))
        requests.clear()
        show.stop()
        _pump()
        self.assertTrue(requests, "no redraw after Play stopped")
        self.assertFalse(requests[-1].fast_rotation)

    def test_a_speed_change_while_playing_moves_the_target_fps_of_the_stats(self) -> None:
        """The status bar's "of N fps" was set when Play started and stayed there after a speed click."""
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        show = self.panel.navigation.slideshow
        stats = self.panel._playback_stats
        show.play()
        self.assertTrue(stats.active)
        before = stats._target_interval_s
        self.assertAlmostEqual(before, show.interval_seconds())
        self.panel.navigation.slider_ribbon._speed_button.click()  # next speed
        self.assertAlmostEqual(stats._target_interval_s, show.interval_seconds())
        self.assertLess(stats._target_interval_s, before)
        show.stop()

    def test_play_button_toggles_and_shows_pause(self) -> None:
        ribbon = self.panel.navigation.slider_ribbon
        self.selection.set_cube(0)
        self.selection.set_wavelength(500.0)
        ribbon._play.click()
        self.assertTrue(self.panel.navigation.slideshow.is_playing())
        self.assertIn("Pause", ribbon._play.toolTip())
        ribbon._play.click()
        self.assertFalse(self.panel.navigation.slideshow.is_playing())
        self.assertIn("Play", ribbon._play.toolTip())

    def test_ribbon_and_pop_out_changes_reach_the_controller_and_the_store(self) -> None:
        ribbon = self.panel.navigation.slider_ribbon
        panel = ribbon._settings_panel
        modes = ribbon._mode_button._actions
        saved: list[SlideshowSettings] = []
        ribbon.settings_changed.connect(saved.append)
        for _ in range(3):
            ribbon._speed_button.click()  # 1x, 2x, 5x, 10x
        modes[MODE_ONE_WAVELENGTH].trigger()
        panel._repeat.click()  # the pop-out works on its own copy of the settings: it must not undo the speed or the mode
        settings = self.panel.navigation.slideshow.settings()
        self.assertEqual((settings.speed, settings.mode, settings.repeat), (10, MODE_ONE_WAVELENGTH, True))
        self.assertEqual(saved[-1], settings)
        self.assertEqual(ribbon._speed_button.text(), "10x")
        # In one-wavelength mode the End icons are greyed out; back in all-wavelengths mode they work.
        self.assertFalse(panel._end_cube.isEnabled() or panel._end_dataset.isEnabled())
        modes[MODE_ALL].trigger()
        self.assertTrue(panel._end_cube.isEnabled())  # the pop-out follows the mode chosen on the ribbon
        panel._end_cube.click()
        self.assertEqual(self.panel.navigation.slideshow.settings().end, END_CUBE)
        self.assertEqual(self.panel.navigation.slideshow.settings().speed, 10)

    def test_speed_text_goes_round_on_a_click_and_stops_at_both_ends_on_the_wheel(self) -> None:
        ribbon = self.panel.navigation.slider_ribbon
        button = ribbon._speed_button
        shown = [button.text()]
        for _ in range(6):
            button.click()
            shown.append(button.text())
        self.assertEqual(shown, ["1x", "2x", "5x", "10x", "20x", "1x", "2x"])  # from the fastest back to 1x
        self.assertEqual(self.panel.navigation.slideshow.settings().speed, 2)

        def wheel(delta: int) -> None:
            event = QWheelEvent(
                QPointF(5.0, 5.0), QPointF(5.0, 5.0), QPoint(0, 0), QPoint(0, delta),
                Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
            )
            QtWidgets.QApplication.sendEvent(button, event)

        wheel(120)  # up = faster
        self.assertEqual(button.text(), "5x")
        wheel(60)
        self.assertEqual(button.text(), "5x")  # half a notch: not yet
        wheel(60)
        self.assertEqual(button.text(), "10x")
        wheel(120)
        wheel(120)
        self.assertEqual(button.text(), "20x")  # stops at the highest, it does not wrap
        wheel(-120 * 10)
        self.assertEqual(button.text(), "1x")  # stops at the lowest
        wheel(-120)
        self.assertEqual((button.text(), self.panel.navigation.slideshow.settings().speed), ("1x", 1))

    def test_speed_menu_switches_between_measurement_time_and_fps_and_the_pop_out_follows(self) -> None:
        from lspr_imaging_app.panels.image.slideshow import TIMING_FPS, TIMING_MEASUREMENT

        ribbon = self.panel.navigation.slider_ribbon
        button = ribbon._speed_button
        show = self.panel.navigation.slideshow
        pop_out = ribbon._settings_panel
        self.assertEqual(
            [action.text() for action in button._menu.actions() if not action.isSeparator()],
            ["1x", "2x", "5x", "10x", "20x", "5 fps", "10 fps", "20 fps", "30 fps", "40 fps"],
        )
        self.assertTrue(all(not action.icon().isNull() for action in button._actions.values()))
        button.click()  # 2x
        button._actions[(TIMING_FPS, 30)].trigger()
        settings = show.settings()
        self.assertEqual((settings.timing, settings.fps, settings.speed), (TIMING_FPS, 30, 2))  # the multiplier is kept
        self.assertEqual(button.text(), "30 fps")
        self.assertAlmostEqual(show.interval_seconds(), 1 / 30)
        self.assertTrue(pop_out._timing_fps.isChecked() and not pop_out._timing_measurement.isChecked())
        self.assertEqual(sum(action.isChecked() for action in button._actions.values()), 1)
        button.click()  # a click steps through the fps list, from the fastest back to the slowest
        self.assertEqual(button.text(), "40 fps")
        button.click()
        self.assertEqual((button.text(), show.settings().fps), ("5 fps", 5))
        pop_out._timing_measurement.click()  # the pop-out switches back; the ribbon shows the kept multiplier
        self.assertEqual((show.settings().timing, button.text()), (TIMING_MEASUREMENT, "2x"))
        self.assertTrue(button._actions[(TIMING_MEASUREMENT, 2)].isChecked())
        pop_out._timing_fps.click()
        self.assertEqual(button.text(), "5 fps")

    def test_mode_menu_has_the_five_modes_and_each_icon_wears_the_colour_of_what_it_steps_through(self) -> None:
        ribbon = self.panel.navigation.slider_ribbon
        button = ribbon._mode_button
        self.assertEqual(
            [mode for mode, _label, _description in MODES],
            [MODE_ONE_WAVELENGTH, MODE_ALL, MODE_ROI_STATES, MODE_MASK_STATES, MODE_EVENTS],
        )
        self.assertEqual(list(button._actions), [mode for mode, _label, _description in MODES])
        for mode in (MODE_ONE_WAVELENGTH, MODE_ALL, MODE_ROI_STATES, MODE_MASK_STATES, MODE_EVENTS):
            button._actions[mode].trigger()
            self.assertEqual(ribbon.settings().mode, mode)
            self.assertEqual(self.panel.navigation.slideshow.settings().mode, mode)
            self.assertEqual(sum(action.isChecked() for action in button._actions.values()), 1)
            self.assertFalse(button.icon().isNull())
        # The colours are the sliders' and rows' own: one definition for both.
        self.assertEqual(cube_color(), self.panel.navigation.cube_slider._accent_color)
        self.assertEqual(wavelength_color(), self.panel.navigation.wavelength_slider._accent_color)
        self.assertEqual(MASK_COLOR, self.panel.navigation.mask_rows.cube_strip._color)
        self.assertEqual(EVENT_COLOR, self.panel.navigation.mask_rows.cube_strip._event_color)
        for mode in (MODE_ONE_WAVELENGTH, MODE_ALL, MODE_ROI_STATES, MODE_MASK_STATES, MODE_EVENTS):
            self.assertFalse(mode_icon(mode).pixmap(16, 16).isNull())

    def test_the_ribbon_controls_show_what_was_restored(self) -> None:
        from lspr_imaging_app.panels.ui_state import UiStateStore

        store = UiStateStore()
        store.set("image/slideshow_speed", 5)
        store.set("image/slideshow_mode", "events")
        self.panel._restore_slideshow_settings(store)
        ribbon = self.panel.navigation.slider_ribbon
        self.assertEqual((ribbon._speed_button.text(), ribbon._mode_button.mode()), ("5x", MODE_EVENTS))
        self.assertTrue(ribbon._mode_button._actions[MODE_EVENTS].isChecked())

    def test_settings_survive_through_the_ui_state_store(self) -> None:
        from lspr_imaging_app.panels.ui_state import UiStateStore

        store = UiStateStore()
        store.set("image/slideshow_speed", 5)
        store.set("image/slideshow_mode", "one_wavelength")
        store.set("image/slideshow_repeat", True)
        store.set("image/slideshow_end", END_CUBE)
        store.set("image/slideshow_thin_roi_outline", True)
        self.panel._restore_slideshow_settings(store)
        self.assertEqual(
            self.panel.navigation.slideshow.settings(),
            SlideshowSettings(speed=5, mode="one_wavelength", repeat=True, end=END_CUBE, thin_roi_outline=True),
        )
        self.assertEqual(self.panel.navigation.slider_ribbon.settings(), self.panel.navigation.slideshow.settings())
        store.set("image/slideshow_timing", "fps")
        store.set("image/slideshow_fps", 30)
        self.panel._restore_slideshow_settings(store)
        restored = self.panel.navigation.slideshow.settings()
        self.assertEqual((restored.timing, restored.fps, restored.speed), ("fps", 30, 5))
        self.assertEqual(self.panel.navigation.slider_ribbon._speed_button.text(), "30 fps")
        store.set("image/slideshow_fps", 25)  # not an fps choice: a hand-edited file falls back to the defaults
        self.panel._restore_slideshow_settings(store)
        self.assertEqual(self.panel.navigation.slideshow.settings(), SlideshowSettings())
        store.set("image/slideshow_fps", 10)
        store.set("image/slideshow_speed", 7)  # not a speed: a hand-edited file falls back to the defaults
        self.panel._restore_slideshow_settings(store)
        self.assertEqual(self.panel.navigation.slideshow.settings(), SlideshowSettings())

    # -- slider colours and marks (2026-10-15) -----------------------------------

    def test_reference_tick_is_one_colour_on_both_sliders(self) -> None:
        from lspr_ui import get_active_theme

        self.reference.set_manual_frame(1, 600.0)
        cube_slider, wavelength_slider = self.panel.navigation.cube_slider, self.panel.navigation.wavelength_slider
        self.assertEqual(cube_slider._reference_tick_color, wavelength_slider._reference_tick_color)
        self.assertEqual(cube_slider._reference_tick_color, get_active_theme().accent_green)

    def test_dark_tick_marks_the_dark_wavelength_on_the_wavelength_slider_only(self) -> None:
        from lspr_ui import get_active_theme

        wavelength_slider = self.panel.navigation.wavelength_slider
        self.assertIsNone(wavelength_slider._dark_tick_index)  # no dark chosen
        self.tools._dark_pick.click()  # 550 nm, the second wavelength of cube 0
        self.assertEqual(self.roles.dark_wavelength(), 550.0)
        self.assertEqual(wavelength_slider._dark_tick_index, 1)
        self.assertEqual(wavelength_slider._dark_tick_color, get_active_theme().accent_purple)
        self.assertIsNone(self.panel.navigation.cube_slider._dark_tick_index)
        self.selection.set_wavelength(600.0)  # the tick is the dark's own, not the viewed frame's
        self.assertEqual(wavelength_slider._dark_tick_index, 1)
        self.tools._dark_clear.click()
        self.assertIsNone(wavelength_slider._dark_tick_index)

    def test_a_picked_colour_recolours_the_ticks_and_reset_returns_the_default(self) -> None:
        from lspr_ui import get_active_theme

        from lspr_imaging_app.panels.hue_slider import color_for_hue

        self.reference.set_manual_frame(1, 600.0)
        self.tools._dark_pick.click()
        colors = self.panel.navigation.slider_ribbon.slider_colors
        colors.popup("dark").hue_slider.setValue(120)  # the user drags the hue slider
        self.assertEqual(self.panel.navigation.wavelength_slider._dark_tick_color, color_for_hue(120))
        colors.popup("reference").hue_slider.setValue(30)
        self.assertEqual(self.panel.navigation.cube_slider._reference_tick_color, color_for_hue(30))
        self.assertEqual(self.panel.navigation.wavelength_slider._reference_tick_color, color_for_hue(30))
        self.assertIn("Dark", colors.button("dark").toolTip())  # hovering names what the swatch colours
        colors.popup("dark").reset_button.click()
        self.assertEqual(self.panel.navigation.wavelength_slider._dark_tick_color, get_active_theme().accent_purple)
        self.assertEqual(self.panel.navigation.cube_slider._reference_tick_color, color_for_hue(30))  # the others stay

    def test_an_ignored_cube_marks_its_tick_on_the_cube_slider_only(self) -> None:
        from lspr_ui import get_active_theme

        cube_slider, wavelength_slider = self.panel.navigation.cube_slider, self.panel.navigation.wavelength_slider
        self.assertEqual(cube_slider._ignored_tick_indices, frozenset())
        self.tools._ignore_cube.click()  # cube 0 is viewed
        self.assertEqual(cube_slider._ignored_tick_indices, frozenset({0}))
        self.assertEqual(cube_slider._ignored_tick_color, get_active_theme().accent_red)
        self.assertEqual(wavelength_slider._ignored_tick_indices, frozenset())
        self.roles.set_cube_ignored(1, True)
        self.assertEqual(cube_slider._ignored_tick_indices, frozenset({0, 1}))
        self.tools._ignore_clear_all.click()
        self.assertEqual(cube_slider._ignored_tick_indices, frozenset())

    def test_an_ignored_wavelength_marks_its_tick_on_the_wavelength_slider_only(self) -> None:
        cube_slider, wavelength_slider = self.panel.navigation.cube_slider, self.panel.navigation.wavelength_slider
        self.tools._ignore_wl.click()  # 550 nm: the second wavelength of every cube here
        self.assertEqual(wavelength_slider._ignored_tick_indices, frozenset({1}))
        self.assertEqual(cube_slider._ignored_tick_indices, frozenset())
        self.selection.set_cube(1)  # ignored in every cube: the tick follows to the next cube
        self.assertEqual(wavelength_slider._ignored_tick_indices, frozenset({1}))
        self.selection.set_wavelength(600.0)  # the tick is the ignored wavelength's own, not the viewed frame's
        self.assertEqual(wavelength_slider._ignored_tick_indices, frozenset({1}))
        self.roles.set_wavelength_ignored(550.0, False)
        self.assertEqual(wavelength_slider._ignored_tick_indices, frozenset())

    def test_marks_on_one_tick_are_stacked_not_hidden(self) -> None:
        from lspr_imaging_app.panels.image.data_axis_slider import DataAxisSlider

        slider = DataAxisSlider()
        slider.set_ticks([500.0, 550.0, 600.0], {})
        slider.set_ignored_ticks(frozenset({1, 2}), "#ef4444")
        slider.set_dark_tick(0, "#a855f7")
        slider.set_reference_tick(1, "#22c55e")
        # Top to bottom: ignored, dark, reference; a tick with one mark has one colour.
        self.assertEqual(
            slider._mark_colors(3),
            {1: ["#ef4444", "#22c55e"], 2: ["#ef4444"], 0: ["#a855f7"]},
        )
        slider.set_ignored_ticks(frozenset(), None)
        self.assertEqual(slider._mark_colors(3), {0: ["#a855f7"], 1: ["#22c55e"]})

    def test_the_ignored_colour_is_one_of_the_slider_colours(self) -> None:
        self.tools._ignore_cube.click()
        self.tools._ignore_wl.click()
        self.panel.navigation.slider_ribbon.slider_colors.color_changed.emit("ignored", "#112233")
        self.assertEqual(self.panel.navigation.cube_slider._ignored_tick_color, "#112233")
        self.assertEqual(self.panel.navigation.wavelength_slider._ignored_tick_color, "#112233")
        self.panel.navigation.slider_ribbon.slider_colors.color_changed.emit("ignored", None)
        self.assertNotEqual(self.panel.navigation.cube_slider._ignored_tick_color, "#112233")

    def test_slider_colours_are_remembered(self) -> None:
        from lspr_imaging_app.panels.ui_state import UiStateStore

        store = UiStateStore()
        self.panel.restore_ui_state(store)
        self.panel.navigation.slider_ribbon.slider_colors.color_changed.emit("ignored", "#112233")
        self.assertEqual(store.get("image/slider_color_ignored"), "#112233")
        self.panel.navigation.slider_ribbon.slider_colors.color_changed.emit("ignored", None)  # reset
        self.assertIsNone(store.get("image/slider_color_ignored"))

        store.set("image/slider_color_ignored", "#445566")
        # leftovers from before the ROIs row and the Mask rows lost their colour controls: ignored, not an error
        store.set("image/slider_color_roi", "#778899")
        store.set("image/slider_color_mask", "#99aabb")
        store.set("image/slider_color_dark", 7)  # not a colour: a hand-edited file falls back to the default
        store.set("image/slider_color_reference", "not a colour")
        self.panel._restore_slider_colors(store)
        colors = self.panel.navigation.slider_colors
        self.assertEqual(colors.color("ignored"), "#445566")
        self.assertIsNone(colors.override("dark"))
        self.assertIsNone(colors.override("reference"))


if __name__ == "__main__":
    unittest.main()

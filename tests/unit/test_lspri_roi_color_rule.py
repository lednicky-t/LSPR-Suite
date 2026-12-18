"""`roi/color_rule.py`: which colour a ROI is shown in (Image panel and ROI table alike), and the shared switch on
`RoiDisplayStyle` that the Color groups… window's "Reference ROIs too" sets (2026-12-18)."""

from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from lspr_imaging_app.roi.color_rule import RoiColorRule  # noqa: E402
from lspr_imaging_app.roi.display_style import RoiDisplayStyle  # noqa: E402

RULE = RoiColorRule(sample="#aaaaaa", reference="#0000ff")


class ColorRuleTest(unittest.TestCase):
    def test_samples_show_their_own_colour_or_the_sample_colour(self) -> None:
        self.assertEqual(RULE.shown("#ff0000", reference=False, grouped=True), "#ff0000")
        self.assertEqual(RULE.shown(None, reference=False, grouped=False), "#aaaaaa")

    def test_a_reference_in_a_group_shows_the_reference_colour_unless_switched_on(self) -> None:
        self.assertEqual(RULE.shown("#ff0000", reference=True, grouped=True), "#0000ff")
        on = RoiColorRule("#aaaaaa", "#0000ff", references_take_group_color=True)
        self.assertEqual(on.shown("#ff0000", reference=True, grouped=True), "#ff0000")

    def test_a_reference_outside_a_group_keeps_a_colour_set_by_hand(self) -> None:
        self.assertEqual(RULE.shown("#123456", reference=True, grouped=False), "#123456")
        self.assertEqual(RULE.shown(None, reference=True, grouped=False), "#0000ff")


class DisplayStyleSwitchTest(unittest.TestCase):
    def test_the_switch_is_off_by_default_and_tells_the_views_once_per_change(self) -> None:
        style = RoiDisplayStyle()
        seen: list[str] = []
        style.changed.connect(seen.append)
        self.assertFalse(style.color_rule().references_take_group_color)
        style.set_references_take_group_color(True)
        style.set_references_take_group_color(True)  # no change: no signal
        self.assertEqual(seen, ["reference"])
        self.assertTrue(style.color_rule().references_take_group_color)
        style.set("reference", "color", "#00ff00")
        self.assertEqual(style.color_rule().reference, "#00ff00")


if __name__ == "__main__":
    unittest.main()

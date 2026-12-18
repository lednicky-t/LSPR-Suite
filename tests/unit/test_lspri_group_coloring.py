"""`roi/group_coloring.py`: the colours the "Color groups…" window gives (pure, 2026-12-18)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._paths import REPO_ROOT, ensure_repo_paths  # noqa: E402

ensure_repo_paths()
sys.path.insert(0, str(REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"))

from lspr_imaging_app.colour_schemes import SCHEMES, sample  # noqa: E402
from lspr_imaging_app.roi.group_coloring import (  # noqa: E402
    MEMBERS_SAME,
    MEMBERS_SHADES,
    MODE_GRADIENT,
    MODE_PALETTE,
    ORDER_TABLE,
    ORDER_X,
    ORDER_Y,
    SPACING_POSITION,
    GroupColoring,
    default_members,
    group_colors,
    visiting_order,
)
from lspr_imaging_app.roi.palette import GROUP_BASE_COLORS  # noqa: E402


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _stops(key: str):
    return next(s for s in SCHEMES if s.key == key).stops


# three groups given in table order, lying right, left, middle on the image (and bottom, top, middle)
POSITIONS = [(300.0, 30.0), (10.0, 10.0), (100.0, 20.0)]


class VisitingOrderTests(unittest.TestCase):
    def test_orders(self) -> None:
        self.assertEqual(visiting_order(POSITIONS, ORDER_TABLE, False), [0, 1, 2])
        self.assertEqual(visiting_order(POSITIONS, ORDER_X, False), [1, 2, 0])
        self.assertEqual(visiting_order(POSITIONS, ORDER_Y, False), [1, 2, 0])
        self.assertEqual(visiting_order(POSITIONS, ORDER_X, True), [0, 2, 1])

    def test_a_group_without_a_position_goes_last(self) -> None:
        self.assertEqual(visiting_order([None, (5.0, 0.0), (1.0, 0.0)], ORDER_X, False), [2, 1, 0])


class PaletteModeTests(unittest.TestCase):
    def test_colours_are_handed_out_left_to_right(self) -> None:
        colors = group_colors(POSITIONS, GroupColoring(mode=MODE_PALETTE, order=ORDER_X))
        self.assertEqual(colors, [GROUP_BASE_COLORS[2], GROUP_BASE_COLORS[0], GROUP_BASE_COLORS[1]])

    def test_forty_groups_all_differ(self) -> None:
        positions = [(float(i), 0.0) for i in range(40)]
        for palette in ("default", "okabe_ito", "tol_bright", "tab20"):
            self.assertEqual(len(set(group_colors(positions, GroupColoring(palette=palette)))), 40, palette)


class GradientModeTests(unittest.TestCase):
    def test_even_steps_run_through_the_scheme_left_to_right(self) -> None:
        colors = group_colors(POSITIONS, GroupColoring(mode=MODE_GRADIENT, gradient="viridis", order=ORDER_X))
        stops = _stops("viridis")
        self.assertEqual(colors[1], _hex(stops[0][1]))  # leftmost: the first colour
        self.assertEqual(colors[2], _hex(sample(stops, 0.5)))
        self.assertEqual(colors[0], _hex(stops[-1][1]))  # rightmost: the last

    def test_spacing_by_distance_follows_the_positions(self) -> None:
        options = GroupColoring(mode=MODE_GRADIENT, gradient="viridis", order=ORDER_X, spacing=SPACING_POSITION)
        colors = group_colors(POSITIONS, options)
        self.assertEqual(colors[2], _hex(sample(_stops("viridis"), (100.0 - 10.0) / (300.0 - 10.0))))
        # table order has no positions to space by: even steps
        even = group_colors(POSITIONS, GroupColoring(mode=MODE_GRADIENT, gradient="viridis", order=ORDER_TABLE))
        self.assertEqual(group_colors(POSITIONS, GroupColoring(mode=MODE_GRADIENT, gradient="viridis", order=ORDER_TABLE, spacing=SPACING_POSITION)), even)

    def test_range_and_reverse(self) -> None:
        options = GroupColoring(mode=MODE_GRADIENT, gradient="turbo", order=ORDER_X, start=0.2, end=0.8, reverse=True)
        colors = group_colors(POSITIONS, options)
        self.assertEqual(colors[0], _hex(sample(_stops("turbo"), 0.2)))  # reversed: the rightmost group comes first
        self.assertEqual(colors[1], _hex(sample(_stops("turbo"), 0.8)))

    def test_repeats_run_the_scheme_several_times(self) -> None:
        positions = [(float(i), 0.0) for i in range(5)]  # fractions 0, .25, .5, .75, 1
        colors = group_colors(positions, GroupColoring(mode=MODE_GRADIENT, gradient="viridis", repeats=2))
        stops = _stops("viridis")
        self.assertEqual(colors, [_hex(sample(stops, t)) for t in (0.0, 0.5, 1.0, 0.5, 1.0)])

    def test_one_group_and_none(self) -> None:
        self.assertEqual(len(group_colors([(1.0, 1.0)], GroupColoring(mode=MODE_GRADIENT))), 1)
        self.assertEqual(group_colors([], GroupColoring()), [])


class OptionsTests(unittest.TestCase):
    def test_payload_round_trip(self) -> None:
        options = GroupColoring(mode=MODE_GRADIENT, gradient="rainbow", order=ORDER_Y, reverse=True, spacing=SPACING_POSITION,
                                start=0.1, end=0.9, repeats=3, members=MEMBERS_SAME)
        self.assertEqual(GroupColoring.from_payload(options.to_payload()), options)

    def test_anything_not_understood_takes_its_default(self) -> None:
        self.assertEqual(GroupColoring.from_payload(None), GroupColoring())
        odd = GroupColoring.from_payload({"mode": "neon", "gradient": 3, "start": float("nan"), "end": 7.0, "repeats": 99, "reverse": "yes"})
        self.assertEqual(odd.mode, MODE_PALETTE)
        self.assertEqual(odd.gradient, "turbo")
        self.assertEqual((odd.start, odd.end, odd.repeats, odd.reverse), (0.0, 1.0, 10, False))

    def test_members_default_by_mode(self) -> None:
        self.assertEqual(default_members(MODE_PALETTE), MEMBERS_SHADES)
        self.assertEqual(default_members(MODE_GRADIENT), MEMBERS_SAME)


if __name__ == "__main__":
    unittest.main()

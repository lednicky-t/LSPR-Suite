"""`panels/roi_table/row_selection.py`: the ROI table's own row selection, one test per row of the gesture table in
`apps/LSPRi/eva/docs/roi_table_own_selection_plan_2026-12-26.md` that the pure rules decide, plus the header rule, the locked and hidden cases. Pure, no Qt."""

from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.panels.roi_table.row_selection import (
        RowSelection,
        click,
        ctrl_click,
        extend_to,
        header_row,
        is_header,
        pick_headers,
        range_rows,
        roi_row,
        select_all,
        settle,
    )
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

# Group A (ROIs 1-3) open, group B (4, 5) collapsed, group C (6, 7) open, group E empty.
MEMBERS = {"A": (1, 2, 3), "B": (4, 5), "C": (6, 7), "E": ()}
A, B, C, E = (header_row(key) for key in ("A", "B", "C", "E"))
R = {i: roi_row(i, under) for under, ids in MEMBERS.items() for i in ids}
ORDER = [A, R[1], R[2], R[3], B, C, R[6], R[7], E]  # B's members have no row on screen


def selected(*ids: int, headers: tuple[str, ...] = (), anchor=None) -> RowSelection:
    return RowSelection(frozenset(ids), frozenset(headers), anchor)


class RowKeysTest(unittest.TestCase):
    def test_a_header_row_and_a_roi_row_are_told_apart(self) -> None:
        self.assertTrue(is_header(A))
        self.assertFalse(is_header(R[1]))
        self.assertEqual(roi_row(9), (None, 9), "a table with no groups: no header key")

    def test_a_range_runs_either_way_and_is_empty_off_screen(self) -> None:
        self.assertEqual(range_rows(ORDER, R[2], C), [R[2], R[3], B, C])
        self.assertEqual(range_rows(ORDER, C, R[2]), [R[2], R[3], B, C])
        self.assertEqual(range_rows(ORDER, R[4], C), [], "ROI 4 is inside the collapsed group: no row on screen")


class ClickTest(unittest.TestCase):
    def test_a_click_on_a_row_selects_only_that_row_and_puts_the_anchor_there(self) -> None:
        self.assertEqual(click(R[2], MEMBERS), selected(2, anchor=R[2]))

    def test_a_click_on_a_header_picks_it_and_selects_all_its_members(self) -> None:
        self.assertEqual(click(B, MEMBERS), selected(4, 5, headers=("B",), anchor=B))

    def test_a_click_on_an_empty_groups_header_picks_it_with_no_rois(self) -> None:
        self.assertEqual(click(E, MEMBERS), selected(headers=("E",), anchor=E))


class CtrlClickTest(unittest.TestCase):
    def test_ctrl_click_adds_a_row_then_takes_it_out_again(self) -> None:
        state = ctrl_click(selected(1, anchor=R[1]), R[6], MEMBERS)
        self.assertEqual(state, selected(1, 6, anchor=R[6]))
        self.assertEqual(ctrl_click(state, R[6], MEMBERS), selected(1, anchor=R[6]))

    def test_ctrl_click_on_a_header_adds_the_group_then_takes_it_out_with_its_members(self) -> None:
        state = ctrl_click(selected(1), C, MEMBERS)
        self.assertEqual(state, selected(1, 6, 7, headers=("C",), anchor=C))
        self.assertEqual(ctrl_click(state, C, MEMBERS), selected(1, anchor=C))

    def test_ctrl_click_on_a_member_of_a_picked_group_unpicks_the_header(self) -> None:
        proposal = ctrl_click(selected(6, 7, headers=("C",)), R[7], MEMBERS)
        self.assertEqual(proposal.rois, {6})
        self.assertEqual(settle(proposal, proposal.rois, MEMBERS).headers, frozenset(), "the header stands for all its members: one is out")


class ShiftTest(unittest.TestCase):
    def test_shift_click_selects_from_the_anchor_in_place_of_the_selection_and_keeps_the_anchor(self) -> None:
        state = selected(7, anchor=R[1])
        self.assertEqual(extend_to(state, state.anchor, R[3], ORDER, MEMBERS, add=False), selected(1, 2, 3, anchor=R[1]))

    def test_ctrl_shift_click_adds_the_range_to_the_selection(self) -> None:
        state = selected(7, anchor=R[1])
        self.assertEqual(extend_to(state, state.anchor, R[2], ORDER, MEMBERS, add=True), selected(1, 2, 7, anchor=R[1]))

    def test_a_range_over_a_collapsed_group_picks_its_header_and_all_its_members(self) -> None:
        got = extend_to(selected(), R[3], C, ORDER, MEMBERS, add=False)
        self.assertEqual(got, selected(3, 4, 5, 6, 7, headers=("B", "C"), anchor=R[3]))

    def test_a_range_that_passes_an_open_groups_header_picks_the_whole_group(self) -> None:
        """Qt selected the header row, and a selected header meant all its members: ROI 3 comes too, though below the range's end."""
        got = extend_to(selected(), R[7], R[6], ORDER, MEMBERS, add=False)
        self.assertEqual(got.rois, {6, 7}, "no header inside: just the rows")
        got = extend_to(selected(), R[6], R[2], ORDER, MEMBERS, add=False)
        self.assertEqual(got.headers, {"B", "C"})
        self.assertEqual(got.rois, {2, 3, 4, 5, 6, 7})
        got = extend_to(selected(), R[2], A, ORDER, MEMBERS, add=False)
        self.assertEqual(got, selected(1, 2, 3, headers=("A",), anchor=R[2]), "up to its own header: the whole group")

    def test_shift_with_no_anchor_or_an_anchor_off_screen_is_a_plain_click(self) -> None:
        self.assertEqual(extend_to(selected(1), None, R[3], ORDER, MEMBERS, add=False), click(R[3], MEMBERS))
        self.assertEqual(extend_to(selected(1), R[4], R[3], ORDER, MEMBERS, add=True), click(R[3], MEMBERS), "ROI 4's group was collapsed since")

    def test_a_drag_measures_from_the_selection_at_the_press_so_dragging_back_shrinks_it(self) -> None:
        at_press = ctrl_click(selected(7, anchor=R[7]), R[1], MEMBERS)  # Ctrl+press on ROI 1: added, anchor there
        far = extend_to(at_press, R[1], R[3], ORDER, MEMBERS, add=True)
        self.assertEqual(far.rois, {1, 2, 3, 7})
        back = extend_to(at_press, R[1], R[2], ORDER, MEMBERS, add=True)
        self.assertEqual(back.rois, {1, 2, 7}, "ROI 3 is out again")
        plain = extend_to(click(R[1], MEMBERS), R[1], R[2], ORDER, MEMBERS, add=False)
        self.assertEqual(plain.rois, {1, 2}, "a drag without Ctrl: only the range")


class SelectAllTest(unittest.TestCase):
    def test_ctrl_a_selects_every_listed_roi_picks_no_header_and_keeps_the_anchor(self) -> None:
        state = selected(1, headers=("A",), anchor=R[1])
        self.assertEqual(select_all(state, [1, 2, 3, 4, 5, 6, 7]), selected(1, 2, 3, 4, 5, 6, 7, anchor=R[1]))


class SettleTest(unittest.TestCase):
    def test_a_locked_selection_refuses_and_the_table_shows_what_the_module_holds(self) -> None:
        proposal = click(C, MEMBERS)
        got = settle(proposal, {1, 2}, MEMBERS)
        self.assertEqual(got.rois, {1, 2})
        self.assertEqual(got.headers, frozenset(), "C's members were refused: C is not picked")
        self.assertEqual(got.anchor, C, "the anchor still moves, as the current row does")

    def test_a_hidden_roi_dropped_by_the_show_filter_unpicks_its_header(self) -> None:
        got = settle(click(A, MEMBERS), {1, 3}, MEMBERS)
        self.assertEqual((got.rois, got.headers), ({1, 3}, frozenset()))

    def test_a_change_elsewhere_keeps_a_picked_header_while_its_members_stay_selected(self) -> None:
        state = selected(4, 5, 6, 7, headers=("B", "C"))
        got = settle(state, {4, 5, 6, 9}, MEMBERS)
        self.assertEqual(got.headers, {"B"})
        self.assertEqual(got.rois, {4, 5, 6, 9})

    def test_a_change_elsewhere_never_picks_a_header(self) -> None:
        self.assertEqual(settle(selected(), {6, 7}, MEMBERS).headers, frozenset(), "all of C selected from the image: C looks selected (the model), but is not picked")

    def test_an_empty_groups_header_stays_picked_and_a_header_no_longer_listed_goes(self) -> None:
        got = settle(selected(headers=("E", "gone")), set(), MEMBERS)
        self.assertEqual(got.headers, {"E"})


class LinkedViewTest(unittest.TestCase):
    """In the Linked view a reference ROI is listed under every sample it is linked to: each listing is its own row, all of them selected together."""

    MEMBERS = {"linked:1": (1, 9), "linked:2": (2, 9)}
    ORDER = [header_row("linked:1"), roi_row(1, "linked:1"), roi_row(9, "linked:1"), header_row("linked:2"), roi_row(2, "linked:2"), roi_row(9, "linked:2")]

    def test_the_same_roi_under_two_headers_is_two_rows_both_shown_selected(self) -> None:
        state = click(roi_row(9, "linked:2"), self.MEMBERS)
        self.assertTrue(state.is_row_selected(roi_row(9, "linked:1")))
        self.assertTrue(state.is_row_selected(roi_row(9, "linked:2")))
        self.assertEqual(state.anchor, roi_row(9, "linked:2"), "the anchor is the row clicked, not the other listing")

    def test_a_range_ends_at_the_row_clicked_not_at_the_first_listing_of_its_roi(self) -> None:
        got = extend_to(selected(), roi_row(2, "linked:2"), roi_row(9, "linked:2"), self.ORDER, self.MEMBERS, add=False)
        self.assertEqual(got.rois, {2, 9})
        self.assertEqual(got.headers, frozenset())


class PickHeadersTest(unittest.TestCase):
    def test_after_a_group_move_the_moved_groups_stay_picked(self) -> None:
        self.assertEqual(pick_headers(["C", "B", "gone"], MEMBERS), selected(4, 5, 6, 7, headers=("B", "C"), anchor=C))
        self.assertEqual(pick_headers([], MEMBERS), selected())


class DrawnSelectedTest(unittest.TestCase):
    def test_a_roi_row_follows_its_roi_and_a_header_follows_its_pick(self) -> None:
        state = selected(6, 7, headers=("C",))
        self.assertTrue(state.is_row_selected(R[6]))
        self.assertTrue(state.is_row_selected(C))
        self.assertFalse(state.is_row_selected(A))
        self.assertFalse(selected(6, 7).is_row_selected(C), "all members selected but not picked: the model's ALL_SELECTED_ROLE draws it")


if __name__ == "__main__":
    unittest.main()

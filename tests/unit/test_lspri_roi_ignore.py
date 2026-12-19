"""Ignore ROI (2026-12-19, `apps/LSPRi/eva/docs/roi_ignore_design_2026-12-19.md`): a sample ROI the user leaves out of every calculation and display of numbers.

Pure logic and the toolbox command, no Qt widgets: which ROIs the gate lets through, the command and its undo step, the session round trip (an old file has no
flag), that the flag is not part of the scan's cell hash, and the greyed colour. The menus and tables are in `test_lspri_roi_ignore_views.py`.
"""

from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from lspr_imaging_app.analysis.provenance import roi_geometry_fingerprint_fields  # noqa: E402
from lspr_imaging_app.domain.roi_model import AreaRoi, AreaRoiGroup  # noqa: E402
from lspr_imaging_app.domain.roi_shapes import Circle  # noqa: E402
from lspr_imaging_app.roi import RoiToolbox  # noqa: E402
from lspr_imaging_app.roi.color_rule import IGNORED_COLOR_HEX, RoiColorRule  # noqa: E402
from lspr_imaging_app.roi.ignoring import (  # noqa: E402
    effectively_ignored,
    group_members_without_ignored,
    ignore_counts,
    ignore_entry_texts,
    ignore_label,
)
from lspr_imaging_app.storage.session import _decode_area_rois, _encode_area_roi  # noqa: E402
from lspr_imaging_app.undo import undo_manager  # noqa: E402


def _roi(roi_id: int, role: str = "sample", ignored: bool = False) -> AreaRoi:
    return AreaRoi(area_roi_id=roi_id, center_x=10.0 * roi_id, center_y=20.0, shape=Circle(6.0), role=role, ignored=ignored)


class PureRulesTest(unittest.TestCase):
    def test_a_reference_is_never_ignored_even_with_a_leftover_flag(self) -> None:
        self.assertTrue(effectively_ignored(_roi(1, ignored=True)))
        self.assertFalse(effectively_ignored(_roi(2, role="reference", ignored=True)))
        self.assertFalse(effectively_ignored(_roi(3)))

    def test_the_menu_offers_only_what_would_change_something(self) -> None:
        rois = [_roi(1), _roi(2, ignored=True), _roi(3, role="reference"), _roi(4)]
        self.assertEqual(ignore_counts(rois), (2, 1))
        self.assertEqual(ignore_entry_texts(2, 1), ("Ignore 2 ROIs", "Stop ignoring ROI"))
        self.assertEqual(ignore_entry_texts(0, 0), (None, None))
        self.assertEqual(ignore_counts([_roi(3, role="reference")]), (0, 0))
        self.assertEqual(ignore_label(1, True), "Ignore ROI")
        self.assertEqual(ignore_label(3, False), "Stop ignoring 3 ROIs")

    def test_groups_lose_their_ignored_members_and_keep_the_order(self) -> None:
        rois = [_roi(1), _roi(2, ignored=True), _roi(3)]
        groups = [AreaRoiGroup(group_id="g", name="G", area_roi_ids=[3, 2, 1])]
        self.assertEqual(group_members_without_ignored(rois, groups), ((3, 1),))

    def test_the_greyed_colour_beats_the_ROIs_own_and_the_groups(self) -> None:
        rule = RoiColorRule(sample="#aaaaaa", reference="#0000ff")
        self.assertEqual(rule.shown("#ff0000", reference=False, grouped=True, ignored=True), IGNORED_COLOR_HEX)
        self.assertEqual(rule.shown("#ff0000", reference=False, grouped=True), "#ff0000")

    def test_the_flag_is_not_in_the_scans_geometry_fingerprint(self) -> None:
        """Ignoring must never make a cell stale (a rescan of a ROI that has no new numbers)."""
        self.assertEqual(roi_geometry_fingerprint_fields(_roi(1)), roi_geometry_fingerprint_fields(_roi(1, ignored=True)))


class SessionRoundTripTest(unittest.TestCase):
    def test_the_flag_is_written_only_when_set_and_read_back(self) -> None:
        self.assertNotIn("ignored", _encode_area_roi(_roi(1)))
        payload = _encode_area_roi(_roi(2, ignored=True))
        self.assertIs(payload["ignored"], True)
        back = _decode_area_rois([payload])
        self.assertTrue(back[0].ignored)

    def test_an_older_file_without_the_key_loads_as_not_ignored(self) -> None:
        payload = _encode_area_roi(_roi(1))
        payload.pop("ignored", None)
        self.assertFalse(_decode_area_rois([payload])[0].ignored)

    def test_anything_but_a_real_true_counts_the_ROI(self) -> None:
        payload = _encode_area_roi(_roi(1))
        for odd in ("yes", 1, None, "true"):
            with self.subTest(value=odd):
                self.assertFalse(_decode_area_rois([{**payload, "ignored": odd}])[0].ignored)


class ToolboxCommandTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.toolbox = RoiToolbox()
        for x in (10.0, 20.0, 30.0):
            self.toolbox.add_roi(x, 5.0)
        self.toolbox.set_roi_role([3], "reference")
        self.events: list = []
        self.toolbox.cosmetic_changed.connect(self.events.append)

    def tearDown(self) -> None:
        undo_manager.clear()

    def test_ignoring_takes_a_sample_out_of_the_calculation_gate_and_undo_puts_it_back(self) -> None:
        self.assertEqual(self.toolbox.sample_ids([1, 2, 3]), (1, 2))
        self.assertEqual(self.toolbox.set_roi_ignored([1], True), 1)
        self.assertEqual(self.toolbox.sample_ids([1, 2, 3]), (2,))
        self.assertEqual([e.reason for e in self.events], ["ignored"])
        self.assertEqual(tuple(self.events[0].roi_ids), (1,))
        undo_manager.undo()
        self.assertEqual(self.toolbox.sample_ids([1, 2, 3]), (1, 2))
        undo_manager.redo()
        self.assertEqual(self.toolbox.sample_ids([1, 2, 3]), (2,))

    def test_one_undo_step_for_several_ROIs_and_a_reference_is_left_alone(self) -> None:
        depth = len(undo_manager._undo_stack)
        self.assertEqual(self.toolbox.set_roi_ignored([1, 2, 3], True), 2)  # 3 is a reference
        self.assertEqual(len(undo_manager._undo_stack), depth + 1)
        self.assertFalse(self.toolbox.roi_by_id(3).ignored)

    def test_nothing_to_change_pushes_no_step_and_sends_no_signal(self) -> None:
        depth = len(undo_manager._undo_stack)
        self.assertEqual(self.toolbox.set_roi_ignored([1], False), 0)  # not ignored yet
        self.toolbox.set_roi_ignored([1], True)
        self.events.clear()
        self.assertEqual(self.toolbox.set_roi_ignored([1], True), 0)  # already
        self.assertEqual(self.toolbox.set_roi_ignored([3], True), 0)  # a reference
        self.assertEqual(len(undo_manager._undo_stack), depth + 1)
        self.assertEqual(self.events, [])

    def test_the_flag_follows_a_deleted_ROI_through_undo(self) -> None:
        self.toolbox.set_roi_ignored([2], True)
        self.toolbox.delete_rois((2,))
        undo_manager.undo()
        self.assertTrue(self.toolbox.roi_by_id(2).ignored)


if __name__ == "__main__":
    unittest.main()

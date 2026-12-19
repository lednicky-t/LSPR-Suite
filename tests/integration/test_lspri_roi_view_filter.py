"""The ROI table's Show filter (2026-12-19, maintainer: hide reference ROIs, or one shape, in the table and in every select-all).

Pins: the rule (which ROI has which type, and that the rim types agree with the Type column's pictogram), what the selection does with hidden ROIs (every selecting
gesture leaves them out, switching a type off drops them, the lock refuses a change), that the table lists only the shown ROIs while `rows()` keeps every one, the session
round trip (schema 1.25, an older file shows everything), and the Show button / menu.

Offscreen Qt; the menu is never really shown (`popup` is patched to capture it).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PyQt6 import QtWidgets
from PyQt6.QtCore import Qt

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import AnalysisSettingsModule
    from lspr_imaging_app.app_wiring.hidden_rois import connect_hidden_roi_resolver
    from lspr_imaging_app.app_wiring.session import SessionParts, apply_session, capture_session
    from lspr_imaging_app.domain.roi_model import AreaRoi, AreaRoiDetectionSettings, AreaRoiGroup, RoiMask
    from lspr_imaging_app.domain.roi_shapes import NO_BORDER, Circle, MaskShape, Rectangle
    from lspr_imaging_app.frame_naming import FrameNamingScheme
    from lspr_imaging_app.image_tools import BackgroundModule, ChromaticModule, GeometryModule, MaskModule
    from lspr_imaging_app.panels.roi_table.model import RoiTreeModel
    from lspr_imaging_app.panels.roi_table.rows import PIXELS, build_roi_rows
    from lspr_imaging_app.panels.roi_table.view_filter_menu import StayOpenMenu, RoiViewFilterControl
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.roi.view_filter import (
        ALL_TYPES,
        TYPE_CIRCLE,
        TYPE_IGNORED,
        TYPE_MAP,
        TYPE_NO_RIM,
        TYPE_RECTANGLE,
        TYPE_REFERENCE,
        TYPE_RIM,
        TYPE_SAMPLE,
        clean_types,
        hidden_roi_ids,
        type_counts,
        types_of,
    )
    from lspr_imaging_app.selection import SelectionModule
    from lspr_imaging_app.storage.session import SESSION_SCHEMA_VERSION, load_session, save_session
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

DEFAULT_BORDER = AreaRoiDetectionSettings().default_border()


def _mask() -> MaskShape:
    return MaskShape(RoiMask(10, 10, np.ones((4, 4), dtype=bool)))


def _rois() -> list[AreaRoi]:
    return [
        AreaRoi(1, 10.0, 10.0, Circle(8.0)),  # sample, circle, own rim
        AreaRoi(2, 20.0, 10.0, Circle(8.0), border=NO_BORDER),  # sample, circle, no rim
        AreaRoi(3, 30.0, 10.0, Circle(8.0), reference_roi_ids=(5,)),  # sample, circle, linked: its rim is dormant, so "no rim"
        AreaRoi(4, 40.0, 10.0, _mask(), role="reference"),  # reference, pixel map
        AreaRoi(5, 50.0, 10.0, _mask(), role="reference"),  # reference, pixel map, used by 3
        AreaRoi(6, 60.0, 10.0, Rectangle(12.0, 6.0, 0.0)),  # sample, rectangle, own rim
        AreaRoi(7, 70.0, 10.0, _mask()),  # sample, pixel map, own rim
        AreaRoi(8, 80.0, 10.0, Circle(8.0), ignored=True),  # sample, circle, own rim, ignored
        AreaRoi(9, 90.0, 10.0, Rectangle(12.0, 6.0, 0.0), role="reference"),  # reference, rectangle
    ]


def _hidden(*types: str) -> set[int]:
    return set(hidden_roi_ids(_rois(), DEFAULT_BORDER, types))


class RuleTest(unittest.TestCase):
    def test_every_roi_has_its_types(self) -> None:
        refs = {4, 5, 9}
        by_id = {roi.area_roi_id: types_of(roi, DEFAULT_BORDER, refs) for roi in _rois()}
        self.assertEqual(by_id[1], {TYPE_SAMPLE, TYPE_CIRCLE, TYPE_RIM})
        self.assertEqual(by_id[2], {TYPE_SAMPLE, TYPE_CIRCLE, TYPE_NO_RIM})
        self.assertEqual(by_id[3], {TYPE_SAMPLE, TYPE_CIRCLE, TYPE_NO_RIM}, "a linked sample does not measure against its own rim")
        self.assertEqual(by_id[4], {TYPE_REFERENCE, TYPE_MAP}, "a reference has no rim type")
        self.assertEqual(by_id[6], {TYPE_SAMPLE, TYPE_RECTANGLE, TYPE_RIM})
        self.assertEqual(by_id[8], {TYPE_SAMPLE, TYPE_CIRCLE, TYPE_RIM, TYPE_IGNORED})
        self.assertEqual(by_id[9], {TYPE_REFERENCE, TYPE_RECTANGLE})

    def test_a_link_to_something_that_is_not_a_reference_is_not_a_link(self) -> None:
        roi = AreaRoi(1, 0.0, 0.0, Circle(8.0), reference_roi_ids=(2,))
        self.assertIn(TYPE_RIM, types_of(roi, DEFAULT_BORDER, set()))

    def test_nothing_switched_off_hides_nothing(self) -> None:
        self.assertEqual(_hidden(), set())

    def test_hiding_a_role_a_shape_a_rim_state_and_ignored(self) -> None:
        self.assertEqual(_hidden(TYPE_REFERENCE), {4, 5, 9})
        self.assertEqual(_hidden(TYPE_SAMPLE), {1, 2, 3, 6, 7, 8})
        self.assertEqual(_hidden(TYPE_RECTANGLE), {6, 9}, "a shape hides samples and references alike")
        self.assertEqual(_hidden(TYPE_MAP), {4, 5, 7})
        self.assertEqual(_hidden(TYPE_NO_RIM), {2, 3}, "the rim entries leave the references alone")
        self.assertEqual(_hidden(TYPE_RIM), {1, 6, 7, 8})
        self.assertEqual(_hidden(TYPE_IGNORED), {8})

    def test_several_types_off_hide_every_roi_that_has_any_of_them(self) -> None:
        self.assertEqual(_hidden(TYPE_REFERENCE, TYPE_CIRCLE), {1, 2, 3, 4, 5, 8, 9})

    def test_the_rim_types_agree_with_the_type_columns_pictogram(self) -> None:
        """"With own rim" is the ring round the pictogram (`rows.icon_of`): the menu and the table cannot disagree."""
        rois = _rois()
        rows = {row.roi_id: row for row in build_roi_rows(rois, [], AreaRoiDetectionSettings())}
        refs = {roi.area_roi_id for roi in rois if roi.role == "reference"}
        for roi in rois:
            if roi.role == "reference":
                continue
            ring = rows[roi.area_roi_id].type_icon.endswith("_rim")
            self.assertEqual(TYPE_RIM in types_of(roi, DEFAULT_BORDER, refs), ring, f"ROI {roi.area_roi_id}")

    def test_counts_and_cleaning(self) -> None:
        counts = type_counts(_rois(), DEFAULT_BORDER)
        self.assertEqual(counts[TYPE_REFERENCE], 3)
        self.assertEqual(counts[TYPE_SAMPLE], 6)
        self.assertEqual(counts[TYPE_RECTANGLE], 2)
        self.assertEqual(set(counts), set(ALL_TYPES))
        self.assertEqual(clean_types(["circle", "nonsense", 3, "reference"]), frozenset({"circle", "reference"}))


def _wired() -> tuple[RoiToolbox, SelectionModule]:
    undo_manager.clear()
    toolbox = RoiToolbox()
    toolbox.restore_state(AreaRoiDetectionSettings(), tuple(_rois()), (), ())
    selection = SelectionModule()
    connect_hidden_roi_resolver(toolbox, selection)
    return toolbox, selection


class SelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.toolbox, self.selection = _wired()
        self.trimmed: list[int] = []
        self.selection.roi_selection_trimmed.connect(self.trimmed.append)

    def test_select_all_leaves_the_hidden_rois_out_and_says_how_many(self) -> None:
        self.selection.set_hidden_roi_types({TYPE_REFERENCE})
        self.selection.set_roi_selection({roi.area_roi_id for roi in self.toolbox.rois()})
        self.assertEqual(self.selection.selected_roi_ids(), frozenset({1, 2, 3, 6, 7, 8}))
        self.assertEqual(self.trimmed, [3])

    def test_a_click_on_a_hidden_roi_selects_nothing_and_says_so(self) -> None:
        self.selection.set_hidden_roi_types({TYPE_REFERENCE})
        self.selection.set_roi_selection({4})
        self.assertEqual(self.selection.selected_roi_ids(), frozenset())
        self.assertEqual(self.trimmed, [1])

    def test_switching_a_type_off_drops_the_hidden_rois_from_the_selection(self) -> None:
        self.selection.set_roi_selection({1, 4, 6})
        changes: list[set] = []
        self.selection.roi_selection_changed.connect(changes.append)
        self.selection.set_hidden_roi_types({TYPE_REFERENCE})
        self.assertEqual(self.selection.selected_roi_ids(), frozenset({1, 6}))
        self.assertEqual(changes, [{1, 6}])
        self.selection.set_hidden_roi_types(set())
        self.assertEqual(self.selection.selected_roi_ids(), frozenset({1, 6}), "showing a type again does not bring the selection back")

    def test_the_lock_refuses_a_change_of_the_filter(self) -> None:
        self.selection.set_roi_selection({4})
        self.selection.set_roi_selection_locked(True)
        refused: list[bool] = []
        self.selection.roi_selection_refused.connect(lambda: refused.append(True))
        self.selection.set_hidden_roi_types({TYPE_REFERENCE})
        self.assertEqual(self.selection.hidden_roi_types(), frozenset())
        self.assertEqual(self.selection.selected_roi_ids(), frozenset({4}))
        self.assertEqual(refused, [True])

    def test_an_edit_that_gives_a_selected_roi_a_hidden_type_unselects_it(self) -> None:
        self.selection.set_hidden_roi_types({TYPE_NO_RIM})
        self.selection.set_roi_selection({1})
        self.toolbox.turn_rim_off([1])  # ROI 1 now has no rim: it belongs to a hidden type
        self.selection.trim_hidden_from_selection()
        self.assertEqual(self.selection.selected_roi_ids(), frozenset())

    def test_nothing_switched_off_asks_the_resolver_nothing(self) -> None:
        asked: list[object] = []
        self.selection.set_hidden_roi_resolver(lambda types: asked.append(types) or frozenset())
        self.selection.set_roi_selection({1, 2})
        self.assertEqual(asked, [])

    def test_the_filter_follows_the_cube_on_screen(self) -> None:
        self.selection.set_hidden_roi_types({TYPE_RECTANGLE})
        self.assertEqual(self.selection.hidden_roi_ids(), frozenset({6, 9}))


class TableModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.groups = [AreaRoiGroup("g1", "Samples", area_roi_ids=[1, 2]), AreaRoiGroup("g2", "Refs", area_roi_ids=[4, 5]), AreaRoiGroup("g3", "Empty")]

    def _listed(self, model: RoiTreeModel) -> list[int]:
        return model.ordered_roi_ids()

    def test_a_flat_table_lists_only_the_shown_rois_but_rows_keeps_every_one(self) -> None:
        model = RoiTreeModel()
        model.set_content(_rois(), [], AreaRoiDetectionSettings(), PIXELS, None, {4, 5, 9})
        self.assertEqual(self._listed(model), [1, 2, 3, 6, 7, 8])
        self.assertEqual(len(model.rows()), 9, "the reorder and group commands count every ROI")
        model.set_content(_rois(), [], AreaRoiDetectionSettings(), PIXELS)
        self.assertEqual(len(self._listed(model)), 9, "the filter off lists them all again")

    def test_a_group_with_every_member_hidden_leaves_no_header_but_an_empty_group_stays(self) -> None:
        model = RoiTreeModel()
        model.set_content(_rois(), self.groups, AreaRoiDetectionSettings(), PIXELS, None, {4, 5})
        titles = [model.index(i, 0).data(Qt.ItemDataRole.DisplayRole) for i in range(model.rowCount())]
        self.assertIn("Samples", titles)
        self.assertNotIn("Refs", titles)
        self.assertIn("Empty", titles)

    def test_a_group_with_some_members_hidden_keeps_all_of_them_for_its_numbers(self) -> None:
        model = RoiTreeModel()
        model.set_content(_rois(), self.groups, AreaRoiDetectionSettings(), PIXELS, None, {1})
        (group, members) = next(entry for entry in model.display_order() if entry[0] is not None and entry[0].name == "Samples")
        self.assertEqual([row.roi_id for row in members], [1, 2], "the section holds every member: a group's numbers and counts are not a view")
        self.assertEqual(model.rowCount(model.index(0, 0)), 1, "but only the shown one is listed under the header")

    def test_a_group_header_says_how_many_of_its_rois_are_hidden(self) -> None:
        model = RoiTreeModel()
        model.set_content(_rois(), self.groups, AreaRoiDetectionSettings(), PIXELS, None, {1})
        tip = model.index(0, 0).data(Qt.ItemDataRole.ToolTipRole)
        self.assertIn("2 ROIs", tip)
        self.assertIn("1 hidden", tip)


def _parts() -> SessionParts:
    return SessionParts(
        geometry=GeometryModule(), mask=MaskModule(), chromatic=ChromaticModule(), background=BackgroundModule(),
        roi_toolbox=RoiToolbox(), selection=SelectionModule(), analysis_settings=AnalysisSettingsModule(),
    )


class SessionTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.naming = FrameNamingScheme.for_dataset([0], [500.0])
        undo_manager.clear()
        self.parts = _parts()
        self.parts.roi_toolbox.restore_state(AreaRoiDetectionSettings(), tuple(_rois()), (), ())
        connect_hidden_roi_resolver(self.parts.roi_toolbox, self.parts.selection)

    def _reload(self) -> SessionParts:
        save_session(self.root, capture_session(self.parts), self.naming)
        restored = _parts()
        state = load_session(self.root)
        self.assertIsNotNone(state)
        apply_session(state, restored)
        return restored

    def test_the_filter_is_saved_with_the_session_and_comes_back(self) -> None:
        self.parts.selection.set_hidden_roi_types({TYPE_REFERENCE, TYPE_CIRCLE})
        restored = self._reload()
        self.assertEqual(restored.selection.hidden_roi_types(), frozenset({TYPE_REFERENCE, TYPE_CIRCLE}))

    def test_a_session_with_everything_shown_writes_no_key(self) -> None:
        save_session(self.root, capture_session(self.parts), self.naming)
        payload = json.loads(next(self.root.rglob("session.json")).read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], SESSION_SCHEMA_VERSION)
        self.assertNotIn("hidden_types", payload["selection"])
        self.assertEqual(self._reload().selection.hidden_roi_types(), frozenset())

    def test_a_blank_session_shows_every_roi_again(self) -> None:
        self.parts.selection.set_hidden_roi_types({TYPE_REFERENCE})
        save_session(self.root, capture_session(_parts()), self.naming)  # a session saved with nothing hidden
        state = load_session(self.root)
        apply_session(state, self.parts)
        self.assertEqual(self.parts.selection.hidden_roi_types(), frozenset())

    def test_an_unknown_type_from_a_newer_build_is_left_out(self) -> None:
        self.parts.selection.set_hidden_roi_types({TYPE_REFERENCE})
        path = save_session(self.root, capture_session(self.parts), self.naming)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["selection"]["hidden_types"].append("hexagon")
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(load_session(self.root).hidden_roi_types, (TYPE_REFERENCE,))


class ControlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.toolbox, self.selection = _wired()
        self.button = QtWidgets.QToolButton()
        self.button.setCheckable(True)
        self.styled: list[str] = []
        self.notices: list[str] = []
        self.control = RoiViewFilterControl(self.button, self.selection, self.toolbox, lambda _b, name: self.styled.append(name), self.notices.append)

    def _open_menu(self) -> StayOpenMenu:
        captured: list[StayOpenMenu] = []
        with mock.patch.object(StayOpenMenu, "popup", lambda menu, *_a, **_k: captured.append(menu)):
            self.control.open_menu()
        return captured[0]

    def _entry(self, menu: StayOpenMenu, start: str):
        return next(action for action in menu.actions() if action.text().startswith(start))

    def test_the_menu_lists_every_type_ticked_with_its_count(self) -> None:
        menu = self._open_menu()
        entries = [a for a in menu.actions() if a.isCheckable()]
        self.assertEqual(len(entries), len(ALL_TYPES))
        self.assertTrue(all(a.isChecked() for a in entries))
        self.assertEqual(self._entry(menu, "References").text(), "References (3)")

    def test_unticking_an_entry_hides_that_type_and_the_button_shows_it(self) -> None:
        menu = self._open_menu()
        self._entry(menu, "References").trigger()
        self.assertEqual(self.selection.hidden_roi_types(), frozenset({TYPE_REFERENCE}))
        self.assertTrue(self.button.isChecked())
        self.assertEqual(self.styled[-1], "eye-off")
        self.assertIn("3 ROIs are hidden", self.button.toolTip())
        self._entry(menu, "Show all").trigger()
        self.assertEqual(self.selection.hidden_roi_types(), frozenset())
        self.assertFalse(self.button.isChecked())
        self.assertEqual(self.styled[-1], "eye")

    def test_a_hidden_entry_is_struck_through_and_a_shown_one_is_not(self) -> None:
        menu = self._open_menu()
        references = self._entry(menu, "References")
        circles = self._entry(menu, "Circles")
        self.assertFalse(references.font().strikeOut())
        references.trigger()
        self.assertTrue(references.font().strikeOut(), "off reads without looking for the tick")
        self.assertFalse(circles.font().strikeOut(), "the other entries are left as they were")
        references.trigger()
        self.assertFalse(references.font().strikeOut())

    def test_the_button_is_greyed_with_a_reason_while_the_selection_is_locked(self) -> None:
        self.selection.set_roi_selection_locked(True)
        self.assertFalse(self.button.isEnabled())
        self.assertIn("locked", self.button.toolTip())
        self.selection.set_roi_selection_locked(False)
        self.assertTrue(self.button.isEnabled())

    def test_a_filter_set_by_a_session_load_shows_on_the_button(self) -> None:
        self.selection.restore_hidden_roi_types({TYPE_RECTANGLE})
        self.assertTrue(self.button.isChecked())
        self.assertIn("2 ROIs are hidden", self.button.toolTip())

    def test_a_selection_that_left_out_hidden_rois_says_so(self) -> None:
        self.selection.set_hidden_roi_types({TYPE_REFERENCE})
        self.selection.set_roi_selection({4, 5})
        self.assertEqual(len(self.notices), 1)
        self.assertIn("2 ROIs hidden", self.notices[0])


if __name__ == "__main__":
    unittest.main()

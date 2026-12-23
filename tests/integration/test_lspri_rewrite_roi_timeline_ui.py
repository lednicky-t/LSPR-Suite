"""ROI geometry timeline in the Image panel and the ROI table: the scope toggle, edits at a cube, the context menu.

A real panel and table over a two-cube dataset; canvas events are hand-built (as in `test_lspri_rewrite_roi_gestures.py`).
Design: apps/LSPRi/eva/docs/roi_timeline_design_2026-10-08.md. One process per file.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PyQt6.QtCore import QPointF, Qt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.dataset import DatasetModule
    from lspr_imaging_app.image_tools import (
        ActiveToolModule,
        BackgroundModule,
        ChromaticModule,
        GeometryModule,
        MaskModule,
        MaskScopeModule,
    )
    from lspr_imaging_app.panels.image import ImagePanel
    from lspr_imaging_app.panels.image.roi_context_menu import REMOVE_CUBE_EDIT, RoiMenuChoice
    from lspr_imaging_app.panels.roi_table.panel import RoiTablePanel
    from lspr_imaging_app.panels.roi_table.rows import COLUMN_X
    from lspr_imaging_app.panels.ui_state import UiStateStore
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.roi.overlay_geometry import CELL_OFFSET
    from lspr_imaging_app.domain.roi_model import SCOPE_INDIVIDUAL, SCOPE_PERSISTENT
    from lspr_imaging_app.selection import HighlightRangeModule, ReferenceFrameModule, SelectionModule
    from lspr_imaging_app.undo import undo_manager

    from tests.integration.test_lspri_rewrite_image_panel import _pump, _write_dataset
    from tests.integration.test_lspri_rewrite_roi_gestures import _Click, _Drag
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

_MENU = "lspr_imaging_app.panels.image.interaction.show_roi_context_menu"


class RoiTimelineUiTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dataset_model = _write_dataset(Path(self._tmp.name))  # cubes 0 and 1
        self.dataset = DatasetModule()
        self.geometry = GeometryModule()
        self.chromatic = ChromaticModule()
        self.background = BackgroundModule()
        self.roi_toolbox = RoiToolbox()
        self.selection = SelectionModule()
        self.panel = ImagePanel(
            self.dataset, self.geometry, MaskModule(), self.chromatic, self.background, self.roi_toolbox,
            self.selection, ActiveToolModule(), ReferenceFrameModule(), HighlightRangeModule(),
            mask_scope=MaskScopeModule(),
        )
        self.panel.resize(900, 700)
        self.panel.show()
        self.dataset.load_dataset(self.dataset_model)
        _pump()
        self.panel.canvas.plot.vb.setRange(xRange=(0.0, 80.0), yRange=(0.0, 64.0), padding=0.0)
        self.panel.ribbon.tool_ribbon.set_category("ROIs")
        _pump(0.1)
        for x, y in ((20.0, 20.0), (40.0, 30.0), (60.0, 45.0)):
            self.roi_toolbox.add_roi(x, y, sample_diameter_px=10.0)
        _pump(0.2)
        undo_manager.clear()
        self.table = RoiTablePanel(self.roi_toolbox, self.selection, self.geometry, edit_target=self.panel.edit_target)

    def tearDown(self) -> None:
        self.panel._renderer.stop()
        self.panel.close()
        self.table.close()
        self._tmp.cleanup()
        undo_manager.clear()

    # -- helpers ----------------------------------------------------------------------

    def scene(self, x: float, y: float) -> QPointF:
        """The scene point of the cursor over pixel-index coordinate ``(x, y)`` (a ROI's stored centre): the canvas draws it half a cell further in (`CELL_OFFSET`)."""
        return self.panel.canvas.plot.vb.mapViewToScene(QPointF(x + CELL_OFFSET, y + CELL_OFFSET))

    def drag(self, points: list[tuple[float, float]]) -> None:
        handler = self.panel._on_left_drag_event
        down = self.scene(*points[0])
        handler(_Drag(down, Qt.MouseButton.LeftButton, start=True, finish=False, down=down))
        for x, y in points[1:]:
            handler(_Drag(self.scene(x, y), Qt.MouseButton.LeftButton, start=False, finish=False, down=down))
        handler(_Drag(self.scene(*points[-1]), Qt.MouseButton.LeftButton, start=False, finish=True, down=down))

    def x_at(self, roi_id: int, cube: int) -> float:
        return round(self.roi_toolbox.geometry_at(roi_id, cube).center_x, 3)

    def go_to_cube(self, cube: int) -> None:
        self.selection.set_cube(cube)
        _pump(0.2)

    # -- scope toggle ---------------------------------------------------------------------

    def click_scope(self, scope: str) -> None:
        self.panel.ribbon.roi_tab._scope_toggle._buttons[scope].click()
        _pump(0.1)

    def shown_scope(self) -> str:
        return next(name for name, button in self.panel.ribbon.roi_tab._scope_toggle._buttons.items() if button.isChecked())

    def test_the_scope_toggle_drives_the_shared_edit_target(self) -> None:
        target = self.panel.edit_target
        self.assertEqual(target.scope(), SCOPE_PERSISTENT)
        self.go_to_cube(1)
        self.assertEqual(target.kwargs(), {"cube": 1, "scope": SCOPE_PERSISTENT})
        self.click_scope(SCOPE_INDIVIDUAL)
        self.assertEqual(target.kwargs(), {"cube": 1, "scope": SCOPE_INDIVIDUAL})
        self.go_to_cube(0)  # the first cube holds the start layout: it is persistent, whatever the choice
        self.assertEqual((self.shown_scope(), target.kwargs()), (SCOPE_PERSISTENT, {}))
        self.go_to_cube(1)
        self.assertEqual(self.shown_scope(), SCOPE_INDIVIDUAL)  # nothing of its own there: the choice again

    def test_the_first_cube_stays_persistent_and_says_why(self) -> None:
        messages: list[str] = []
        self.panel.tool_status_changed.connect(messages.append)
        self.click_scope(SCOPE_INDIVIDUAL)
        self.assertEqual((self.shown_scope(), self.panel._roi_scope.choice()), (SCOPE_PERSISTENT, SCOPE_PERSISTENT))
        self.assertTrue(messages and "first cube" in messages[-1], messages)

    def test_a_cube_with_its_own_change_shows_its_kind_and_a_click_converts_it(self) -> None:
        self.roi_toolbox.move_roi(2, 50.0, 30.0, cube=1, scope=SCOPE_PERSISTENT)
        undo_manager.clear()
        self.go_to_cube(1)
        self.assertEqual(self.shown_scope(), SCOPE_PERSISTENT)
        self.click_scope(SCOPE_INDIVIDUAL)
        self.assertEqual(self.roi_toolbox.layout_point_kind(1), SCOPE_INDIVIDUAL)
        self.assertEqual(self.shown_scope(), SCOPE_INDIVIDUAL)
        undo_manager.undo()  # one step
        _pump(0.2)
        self.assertEqual((self.roi_toolbox.layout_point_kind(1), self.shown_scope()), (SCOPE_PERSISTENT, SCOPE_PERSISTENT))
        self.assertFalse(undo_manager.can_undo)

    def test_the_toggle_follows_the_cube_without_changing_the_choice_or_the_data(self) -> None:
        self.roi_toolbox.move_roi(2, 50.0, 30.0, cube=1, scope=SCOPE_INDIVIDUAL)
        undo_manager.clear()
        self.go_to_cube(1)
        self.assertEqual((self.shown_scope(), self.panel._roi_scope.choice()), (SCOPE_INDIVIDUAL, SCOPE_PERSISTENT))
        self.go_to_cube(0)
        self.assertEqual(self.shown_scope(), SCOPE_PERSISTENT)
        self.assertFalse(undo_manager.can_undo)

    def test_the_scope_is_remembered_across_restarts(self) -> None:
        saved: list[dict] = []
        store = UiStateStore({"roi/scope": "individual"}, on_changed=saved.append)
        self.panel.restore_ui_state(store)
        self.assertEqual(self.panel._roi_scope.choice(), SCOPE_INDIVIDUAL)
        store.flush()
        self.assertEqual(saved, [], "restoring must not save what it just read")
        self.go_to_cube(1)
        self.click_scope(SCOPE_PERSISTENT)
        store.flush()
        self.assertEqual(saved[-1]["roi/scope"], "persistent")

    # -- canvas edits ----------------------------------------------------------------------

    def test_moving_a_roi_on_the_first_cube_moves_it_on_every_cube_as_before(self) -> None:
        self.panel._selection.set_roi_selection({2})
        self.drag([(40.0, 30.0), (44.0, 30.0), (46.0, 30.0)])
        self.assertEqual([self.x_at(2, 0), self.x_at(2, 1)], [46.0, 46.0])
        self.assertFalse(self.roi_toolbox.has_timeline())

    def test_moving_a_roi_on_a_later_cube_leaves_the_first_cube_alone(self) -> None:
        self.go_to_cube(1)
        self.selection.set_roi_selection({2})
        self.drag([(40.0, 30.0), (44.0, 30.0), (46.0, 30.0)])
        self.assertEqual([self.x_at(2, 0), self.x_at(2, 1)], [40.0, 46.0])
        self.assertEqual(self.roi_toolbox.timeline_cubes(), (1,))
        undo_manager.undo()  # the whole drag is one undo step
        self.assertEqual([self.x_at(2, 0), self.x_at(2, 1)], [40.0, 40.0])
        self.assertFalse(undo_manager.can_undo)

    def test_individual_scope_changes_only_the_cube_you_are_on(self) -> None:
        self.go_to_cube(1)
        self.panel.ribbon.roi_tab._scope_toggle._buttons[SCOPE_INDIVIDUAL].click()
        self.selection.set_roi_selection({2})
        self.drag([(40.0, 30.0), (45.0, 30.0)])
        self.assertEqual([self.x_at(2, 0), self.x_at(2, 1)], [40.0, 45.0])

    def test_an_individual_edit_of_the_first_cube_is_refused_without_the_toggle(self) -> None:
        self.panel._roi_scope.set_scope(SCOPE_INDIVIDUAL)  # on screen the first cube shows (and uses) Persistent
        self.assertEqual(self.panel.edit_target.kwargs(), {})

    def test_resizing_at_a_later_cube_writes_a_timeline_change_too(self) -> None:
        self.go_to_cube(1)
        self.selection.set_roi_selection({2})
        self.drag([(45.0, 30.0), (47.0, 30.0), (48.0, 30.0)])
        self.assertAlmostEqual(self.roi_toolbox.geometry_at(2, 1).shape.diameter_px, 16.0)
        self.assertAlmostEqual(self.roi_toolbox.geometry_at(2, 0).shape.diameter_px, 10.0)

    def test_the_overlay_shows_the_geometry_of_the_cube_being_viewed(self) -> None:
        self.roi_toolbox.move_roi(2, 50.0, 30.0, cube=1)
        self.selection.set_roi_selection({2})
        curve = self.panel.canvas.roi_overlay.selection_curve

        def centre_x() -> float:
            self.panel._draw_roi_overlay()
            xs = curve.getData()[0]
            return float(xs[~np.isnan(xs)].mean())

        # drawn around the stored centre half a cell in (the outline's mean is a little off its middle, hence the delta)
        self.assertAlmostEqual(centre_x(), 40.0 + CELL_OFFSET, delta=0.25)
        self.go_to_cube(1)
        self.assertAlmostEqual(centre_x(), 50.0 + CELL_OFFSET, delta=0.25)
        self.go_to_cube(0)
        self.assertAlmostEqual(centre_x(), 40.0 + CELL_OFFSET, delta=0.25)

    def test_hit_testing_uses_the_geometry_of_the_cube(self) -> None:
        self.roi_toolbox.move_roi(2, 50.0, 30.0, cube=1)
        self.go_to_cube(1)
        self.assertEqual(self.panel.roi_at(50.0, 30.0), 2)
        self.assertIsNone(self.panel.roi_at(40.0, 30.0))
        self.go_to_cube(0)
        self.assertEqual(self.panel.roi_at(40.0, 30.0), 2)

    # -- context menu ----------------------------------------------------------------------

    def right_click(self, x: float, y: float, choice: RoiMenuChoice | None):
        with mock.patch(_MENU, return_value=choice) as menu:
            self.panel._on_scene_clicked(_Click(self.scene(x, y), Qt.MouseButton.RightButton))
        return menu

    def test_remove_cube_edit_from_the_menu(self) -> None:
        self.go_to_cube(1)
        self.selection.set_roi_selection({2})
        self.roi_toolbox.move_roi(2, 50.0, 30.0, cube=1)
        menu = self.right_click(50.0, 30.0, RoiMenuChoice(REMOVE_CUBE_EDIT))
        self.assertTrue(menu.call_args.kwargs["can_remove_cube_edit"])
        self.assertNotIn("can_apply_all_cubes", menu.call_args.kwargs)  # "Apply to all cubes" was taken out (2026-10-16)
        self.assertEqual([self.x_at(2, 0), self.x_at(2, 1)], [40.0, 40.0])  # the cube follows the earlier layout again
        self.assertFalse(self.roi_toolbox.has_timeline())

    def test_the_menu_entry_is_disabled_without_a_timeline(self) -> None:
        self.selection.set_roi_selection({2})
        menu = self.right_click(40.0, 30.0, None)
        self.assertFalse(menu.call_args.kwargs["can_remove_cube_edit"])

    # -- the table -------------------------------------------------------------------------

    def test_the_table_shows_and_edits_the_geometry_of_the_cube(self) -> None:
        self.roi_toolbox.move_roi(2, 50.0, 30.0, cube=1)
        self.go_to_cube(1)
        self.table.refresh_now()
        self.assertEqual(self.table_x(2), 50.0)
        self.go_to_cube(0)
        self.table.refresh_now()
        self.assertEqual(self.table_x(2), 40.0)
        # typing a new x in the table at cube 1 (persistent) writes a change there, not on cube 0
        self.go_to_cube(1)
        self.table.refresh_now()
        self.table._model.setData(self.table._model.roi_index(2, COLUMN_X), "52", Qt.ItemDataRole.EditRole)
        self.assertEqual([self.x_at(2, 0), self.x_at(2, 1)], [40.0, 52.0])

    def table_x(self, roi_id: int) -> float:
        index = self.table._model.roi_index(roi_id, COLUMN_X)
        self.assertTrue(index.isValid())
        return float(self.table._model.data(index, Qt.ItemDataRole.DisplayRole))


if __name__ == "__main__":
    unittest.main()

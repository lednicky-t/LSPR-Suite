"""The status-line notes after ROIs were copied (Copy / Paste, Array, Find*) and Reorder's "nothing changed" line (ROIs tab audit 2026-12-16, D1 / D2 / D4:
`apps/LSPRi/eva/docs/roi_tab_audit_2026-12-16.md`). Pure logic and the toolbox; no window."""

from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.domain.roi_shapes import NO_BORDER, Circle
    from lspr_imaging_app.panels.image.array_reorder import reorder_roi_numbers
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.roi.array_layout import ArraySpec
    from lspr_imaging_app.roi.copy_notes import no_reference_note, timeline_note
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class _Selection:
    def __init__(self, ids=(), cube=0) -> None:
        self._ids, self._cube = frozenset(ids), cube

    def selected_roi_ids(self):
        return self._ids

    def current_cube(self) -> int:
        return self._cube


class CopyNotesTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.toolbox = RoiToolbox()
        self.a = self.toolbox.add_roi(20.0, 20.0)
        self.b = self.toolbox.add_roi(60.0, 20.0)

    def tearDown(self) -> None:
        undo_manager.clear()

    def test_d1_says_nothing_without_a_timeline_and_names_the_roi_with_one(self) -> None:
        self.assertEqual(timeline_note(self.toolbox, [self.a, self.b], 3), "")
        self.toolbox.translate_rois([self.b], 5.0, 0.0, cube=2, scope="persistent")
        note = timeline_note(self.toolbox, [self.a, self.b], 3)
        self.assertIn(f"ROI {self.b} changes between cubes", note)
        self.assertIn("cube 3", note)

    def test_d2_a_copied_sample_without_its_reference_is_named_with_or_without_a_rim(self) -> None:
        ref = self.toolbox.add_roi(20.0, 60.0)
        self.toolbox.set_roi_role([ref], "reference")
        bare = self.toolbox.add_shaped_roi(100.0, 20.0, Circle(20.0), border=NO_BORDER)
        self.toolbox.link_references([bare], [ref])
        alone = self.toolbox.paste_rois(self.toolbox.copy_rois([bare]), 100.0, 100.0)  # its reference not copied: no link, no rim
        self.assertIn("1 new ROI has no reference", no_reference_note(self.toolbox, alone))
        together = self.toolbox.paste_rois(self.toolbox.copy_rois([bare, ref]), 150.0, 150.0)  # the link comes along
        self.assertEqual(no_reference_note(self.toolbox, together), "")
        with_rim = self.toolbox.paste_rois(self.toolbox.copy_rois([self.a]), 30.0, 120.0)  # the default rim is a reference
        self.assertEqual(no_reference_note(self.toolbox, with_rim), "")

    def test_d2_an_array_of_a_bare_sample_reports_every_copy(self) -> None:
        bare = self.toolbox.add_shaped_roi(100.0, 100.0, Circle(20.0), border=NO_BORDER)
        new = self.toolbox.stamp_array([bare], ArraySpec(rows=1, cols=3, pitch_x_px=30.0, pitch_y_px=30.0))
        self.assertIn("2 new ROIs have no reference", no_reference_note(self.toolbox, new))


class ReorderMessageTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.toolbox = RoiToolbox()
        for x in (10.0, 40.0, 70.0):
            self.toolbox.add_roi(x, 10.0)
        undo_manager.clear()

    def tearDown(self) -> None:
        undo_manager.clear()

    def test_d4_already_in_order_says_so_and_pushes_nothing(self) -> None:
        text = reorder_roi_numbers(self.toolbox, _Selection(), "rows", 0.0, 0.0)
        self.assertIn("already numbered", text)
        self.assertFalse(undo_manager.can_undo)

    def test_a_real_reorder_still_renumbers(self) -> None:
        text = reorder_roi_numbers(self.toolbox, _Selection(), "rows", 1.0, 0.0)  # from the right
        self.assertIn("numbered all ROIs", text)
        self.assertEqual([r.center_x for r in self.toolbox.rois()], [70.0, 40.0, 10.0])
        self.assertTrue(undo_manager.can_undo)


if __name__ == "__main__":
    unittest.main()

"""Size budgets for the biggest files of LSPRi Evaluation (maintainability audit 2026-11-01 item D; maintenance pass 2026-11-25).

`ImagePanel` was one class of about 180 methods that shared about 120 attributes, so every feature added to it made the next change
harder to follow. The 2026-11-25 maintenance pass found the same growth in three more places: `roi/toolbox.py` (`RoiToolbox`, +650 lines
in three weeks), `app_rewrite.py` (the wiring of the whole app, +500) and `panels/roi_table/panel.py` (`RoiTablePanel`, +370).

These tests do not forbid growth; they make growth a decision: when one fails, either the new code belongs in a file of its own, or the
budget below is raised on purpose, in the same commit and with the reason in the commit message. When a file is split, LOWER its numbers
to the new size. Each budget leaves about 3 % of room, so a small fix needs no ceremony.

Static: it reads the source text and imports nothing, so it needs no Qt and no dataset.
"""

from __future__ import annotations

import ast
import unittest
from dataclasses import dataclass

from tests._paths import REPO_ROOT

SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src" / "lspr_imaging_app"


@dataclass(frozen=True)
class Budget:
    path: str  # relative to the package
    max_lines: int
    cls: str | None  # the class whose methods are counted; None = the module's top-level functions
    max_methods: int
    note: str  # where new code should go instead


BUDGETS = (
    # 2026-11-02: 2,630 lines / 120 methods after split batch 3 (3,492 / 178 before the audit's item D). 2026-11-15: the construction code
    # moved into builder modules (2,093 / 115). Measured 2026-11-25: 2,020 / 116.
    # Lowered 2026-12-22 to 2,050 lines: the navigation bar became an object that owns its widgets (navigation_bar.py; 1,988 / 117).
    # Lowered again 2026-12-22: the ribbon became an object that owns its tabs (image_ribbon.py; 1,893 / 107).
    # Lowered 2026-12-23 to 1,900 lines: the canvas items and the tabs' canvas tools became objects that own them
    # (image_canvas.py, tab_canvas_tools.py; 1,856 / 108; 1,864 / 110 once _on_rendered was cut into named steps).
    Budget("panels/image/panel.py", 1900, "ImagePanel", 110,
           "a file of its own with a small builder (the pattern of panels/image/selection_tools.py)"),
    # Measured 2026-11-25: 2,399 lines, 108 methods (1,748 lines on 2026-11-02). Raised on purpose the same day to 2,500 / 113 for the array finder's command
    # (`place_found_array`) plus the helpers it shares with `stamp_array` (`_next_array_slot`, `_commit_array_plan`: stamp_array's undo code moved there, not copied).
    # Lowered 2026-11-25 to 2,320 / 113: the old Array group's commands (`detect_rois`, `place_array`, `refine_rois`) were removed with it (2,249 lines, 110 methods).
    # Raised on purpose 2026-12-19 to 2,320 / 114 for one command, `set_roi_ignored` (Ignore ROI: the undo step and the signal stay here; which ROIs it
    # changes, its label and the group filter are in roi/ignoring.py).
    Budget("roi/toolbox.py", 2320, "RoiToolbox", 114,
           "a pure helper module under roi/ or domain/ that the toolbox calls (the toolbox keeps the command, undo and signal)"),
    # Measured 2026-11-25: 2,483 lines, 47 top-level functions (1,983 lines on 2026-11-02). Lowered 2026-11-30 to 2,545 / 48: the Keyboard shortcuts
    # wiring moved to panels/help_menu.py (2,533 lines, 48 functions). Lowered 2026-12-17 to 1,645 / 31 after the whole-file audit
    # (apps/LSPRi/eva/docs/app_rewrite_audit_2026-12-17.md): the session wiring, dock layout, Preferences and Theme menu moved to app_wiring/,
    # the floating S_bulk / LbL plots to panels/sensorgram/floating_plots.py (1,597 lines, 30 functions). Lowered 2026-12-22 to 1,240 / 29
    # (maintainability audit F4): the module record, the Analysis-tab scan, the signal map, the status bar and the plot-export context moved to
    # app_wiring/; build_main_window split into named steps (1,188 lines, 28 functions).
    Budget("app_rewrite.py", 1240, None, 29,
           "a module of app_wiring/ (one concern of the main window's wiring each), called from build_main_window"),
    # Measured 2026-11-25: 1,492 lines, 97 methods (1,120 lines on 2026-11-02).
    Budget("panels/roi_table/panel.py", 1540, "RoiTablePanel", 100,
           "a helper in panels/roi_table/ (the pattern of freeze.py, hide_columns.py, step_controls.py)"),
)


def _methods(tree: ast.Module, cls: str | None) -> int:
    body = tree.body if cls is None else next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls).body
    return sum(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in body)


@unittest.skipUnless((SRC / "app_rewrite.py").is_file(), "LSPRi Evaluation is not in this checkout")
class SizeBudgetTests(unittest.TestCase):
    def test_each_file_stays_inside_its_line_budget(self) -> None:
        for budget in BUDGETS:
            with self.subTest(path=budget.path):
                lines = len((SRC / budget.path).read_text(encoding="utf-8").splitlines())
                self.assertLessEqual(
                    lines, budget.max_lines,
                    f"{budget.path} has {lines} lines, the budget is {budget.max_lines}. Put the new code in {budget.note}, or raise "
                    "the budget in this test on purpose (see the docstring).",
                )

    def test_each_class_stays_inside_its_method_budget(self) -> None:
        for budget in BUDGETS:
            with self.subTest(path=budget.path):
                tree = ast.parse((SRC / budget.path).read_text(encoding="utf-8"))
                methods = _methods(tree, budget.cls)
                what = budget.cls or f"{budget.path} (top-level functions)"
                self.assertLessEqual(
                    methods, budget.max_methods,
                    f"{what} has {methods} methods, the budget is {budget.max_methods}. Put the new behaviour in {budget.note}, or "
                    "raise the budget in this test on purpose (see the docstring).",
                )


if __name__ == "__main__":
    unittest.main()

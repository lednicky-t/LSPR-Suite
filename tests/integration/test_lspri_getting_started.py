"""Help -> Getting started and the "?" button of each panel (2026-11-30).

Driven through real widgets (`.click()`, `.trigger()`), never by screen coordinate. The dialog is built on its own for the paging cases and
inside the real window for the menu and "?" cases.
"""

from __future__ import annotations

import sys
import unittest

from PyQt6 import QtWidgets
from PyQt6.QtWidgets import QMessageBox, QToolButton

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app import shortcuts
    from lspr_imaging_app.app_rewrite import build_main_window
    from lspr_imaging_app.panels.dock_container import PanelContainer
    from lspr_imaging_app.panels.getting_started_dialog import GettingStartedDialog
    from lspr_imaging_app.panels.help_content import GETTING_STARTED
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class TheDialogTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dialog = GettingStartedDialog()

    def tearDown(self) -> None:
        self.dialog.deleteLater()

    def test_it_lists_every_step_and_opens_on_the_first(self) -> None:
        self.assertEqual(self.dialog.steps.count(), len(GETTING_STARTED))
        self.assertEqual(self.dialog.current_step(), 0)
        self.assertIn(GETTING_STARTED[0].title, self.dialog.page.toPlainText())
        self.assertFalse(self.dialog.isModal())

    def test_the_page_shows_where_to_find_it_with_the_real_keys(self) -> None:
        text = self.dialog.page.toPlainText()
        self.assertIn("Where:", text)
        self.assertIn(shortcuts.display("file.open_dataset"), text)
        self.assertNotIn("[[", text)

    def test_next_and_previous_page_through_and_stop_at_the_ends(self) -> None:
        self.assertFalse(self.dialog.previous_button.isEnabled())
        for expected in range(1, len(GETTING_STARTED)):
            self.dialog.next_button.click()
            self.assertEqual(self.dialog.current_step(), expected)
            self.assertIn(GETTING_STARTED[expected].title, self.dialog.page.toPlainText())
        self.assertFalse(self.dialog.next_button.isEnabled())
        self.dialog.previous_button.click()
        self.assertEqual(self.dialog.current_step(), len(GETTING_STARTED) - 2)

    def test_picking_a_step_in_the_list_opens_it(self) -> None:
        self.dialog.steps.setCurrentRow(3)
        self.assertIn(GETTING_STARTED[3].title, self.dialog.page.toPlainText())

    def test_a_step_out_of_range_is_clamped(self) -> None:
        self.dialog.show_step(99)
        self.assertEqual(self.dialog.current_step(), len(GETTING_STARTED) - 1)
        self.dialog.show_step(-5)
        self.assertEqual(self.dialog.current_step(), 0)

    def test_close_button_closes(self) -> None:
        self.dialog.show()
        self.dialog.close_button.click()
        self.assertFalse(self.dialog.isVisible())


class TheRealWindowTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.window = build_main_window()

    def tearDown(self) -> None:
        undo_manager.clear()
        self.window.deleteLater()

    def _help_action(self, text: str):
        menu = next(a.menu() for a in self.window.menuBar().actions() if a.text() == "&Help")
        return next(a for a in menu.actions() if a.text() == text)

    def test_the_menu_entry_has_an_icon_and_opens_one_reused_window(self) -> None:
        action = self._help_action("Getting started")
        self.assertFalse(action.icon().isNull())
        self.assertIsNone(self.window.findChild(GettingStartedDialog))
        action.trigger()
        dialog = self.window.findChild(GettingStartedDialog)
        self.assertIsNotNone(dialog)
        self.assertFalse(dialog.isHidden())
        dialog.show_step(4)
        dialog.close()
        action.trigger()
        self.assertIs(self.window.findChild(GettingStartedDialog), dialog, "one window, reused")
        self.assertEqual(dialog.current_step(), 4, "it keeps the step the user was reading")
        dialog.close()

    def test_every_workspace_panel_has_a_help_button_that_opens_its_text(self) -> None:
        docks = {dock.windowTitle(): dock for dock in self.window.findChildren(PanelContainer)}
        for title in shortcuts.PANEL_TOGGLE_IDS:
            with self.subTest(panel=title):
                dock = docks[title]
                # Only the dock's current title bar: a dock replaces its title bar when its fields change, and the replaced one (hidden,
                # never shown again) lingers as a child until Qt deletes it.
                buttons = [b for b in dock.titleBarWidget().findChildren(QToolButton) if b.toolTip() == "Show panel help."]
                self.assertEqual(len(buttons), 1, "one '?' button in the header")
                buttons[0].click()
                box = dock.findChild(QMessageBox)
                self.assertIsNotNone(box)
                self.assertFalse(box.isHidden())
                self.assertFalse(box.isModal(), "the help stays open while the user works")
                self.assertIn(title, box.text())
                self.assertNotIn("[[", box.text())
                buttons[0].click()
                self.assertEqual(len(dock.findChildren(QMessageBox)), 1, "a second click reuses the box")
                box.close()


if __name__ == "__main__":
    unittest.main()

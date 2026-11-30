"""The words of the app's own help (`panels/help_content.py`): they must name only keys the shortcut table has, and every panel must have a "?" text.

No window is built; `shortcuts` needs no running application.
"""

from __future__ import annotations

import logging
import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app import shortcuts
    from lspr_imaging_app.panels import help_content
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class KeysTest(unittest.TestCase):
    def test_every_named_shortcut_id_exists(self) -> None:
        texts = list(help_content.PANEL_HELP.values())
        for step in help_content.GETTING_STARTED:
            texts += [step.where, step.body]
        for text in texts:
            for binding_id in help_content.key_ids(text):
                with self.subTest(binding_id=binding_id):
                    shortcuts.binding(binding_id)  # raises KeyError for an id the table does not have

    def test_a_resolved_text_has_no_placeholder_left(self) -> None:
        for title in help_content.PANEL_HELP:
            self.assertNotIn("[[", help_content.help_for(title), title)
        for step in help_content.GETTING_STARTED:
            self.assertNotIn("[[", help_content.step_html(step), step.title)

    def test_a_key_is_replaced_by_what_the_table_says(self) -> None:
        self.assertEqual(help_content.resolve_keys("Open: [[file.open_dataset]]."), f"Open: {shortcuts.display('file.open_dataset')}.")

    def test_an_unknown_id_stays_visible_and_is_logged(self) -> None:
        with self.assertLogs(help_content.logger, level=logging.WARNING):
            self.assertEqual(help_content.resolve_keys("[[no.such.key]]"), "[[no.such.key]]")


class CoverageTest(unittest.TestCase):
    def test_every_workspace_panel_has_help(self) -> None:
        for title in shortcuts.PANEL_TOGGLE_IDS:
            self.assertTrue(help_content.help_for(title), f"the {title} panel has no '?' text")

    def test_a_dock_without_help_gets_none(self) -> None:
        self.assertIsNone(help_content.help_for("Log"))

    def test_the_steps_are_numbered_in_order_and_filled(self) -> None:
        steps = help_content.GETTING_STARTED
        self.assertGreaterEqual(len(steps), 5)
        for number, step in enumerate(steps, start=1):
            self.assertTrue(step.title.startswith(f"{number}. "), step.title)
            self.assertTrue(step.where.strip(), step.title)
            self.assertTrue(step.body.strip(), step.title)


if __name__ == "__main__":
    unittest.main()

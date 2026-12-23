"""File -> Import -> Session Parts...: the dialog, its menu wiring and the Keep / Revert strip (`panels/session_parts_dialog.py`,
`app_wiring/session_parts_menu.py`, `panels/session_parts_preview_bar.py`), driven through their buttons, never `.exec()`.

Pinned: the source list offers the dataset's other sessions; a picked source fills the dialog; a part the source cannot give is greyed
with the reason; Replace / Add and the mask's Add follow their rules; Preview shows the strip and Revert puts things back; Import keeps
at once; the placement question is asked only when rotation / flip / crop differ, and Cancel there starts nothing.
Design: apps/LSPRi/eva/docs/session_parts_import_design_2026-12-22.md.
"""

from __future__ import annotations

import json
import unittest
from dataclasses import replace

from PyQt6 import QtWidgets

from tests.integration.test_lspri_session_parts_import import _APP, SessionPartsFixture

from lspr_imaging_app.app_wiring.session_parts_menu import SessionPartsMenu  # noqa: E402
from lspr_imaging_app.dataset.session_parts_source import RECORD_FILE  # noqa: E402
from lspr_imaging_app.storage.session_parts import PLACE_BY_NUMBERS, REPLACE, Part  # noqa: E402


class SessionPartsDialogTest(SessionPartsFixture):
    def setUp(self) -> None:
        super().setUp()
        self.window = QtWidgets.QMainWindow()
        self.menu = QtWidgets.QMenu("Import", self.window)
        self.asked: list[tuple[str, dict]] = []
        self.answers: dict[str, object] = {}
        self.messages: list[str] = []
        self.ui = SessionPartsMenu(self.menu, self.window, self.importer, self.coordinator, lambda: (), ask=self._ask)
        self.ui.status_message.connect(self.messages.append)
        self.ui.attach(self.window.statusBar())

    def tearDown(self) -> None:
        if self.ui.dialog is not None:
            self.ui.dialog.reject()
        self.window.deleteLater()
        _APP.processEvents()
        super().tearDown()

    def _ask(self, kind: str, **details):
        self.asked.append((kind, details))
        return self.answers.get(kind)

    def _open_with_source(self):
        self.ui.action.trigger()
        dialog = self.ui.dialog
        self.assertIsNotNone(dialog)
        labels = [dialog.source_combo.itemText(i) for i in range(dialog.source_combo.count())]
        self.assertEqual(len(labels), 2, labels)  # "Pick a session..." + session B (the open session A is not offered)
        dialog.source_combo.setCurrentIndex(1)
        self._settle()
        self.assertIsNotNone(dialog.source())
        return dialog

    def test_a_picked_source_fills_the_dialog_and_greys_what_it_cannot_give(self) -> None:
        dialog = self._open_with_source()
        self.assertIn("2 ROIs", dialog.source_note.text())
        self.assertIn("Same dataset", dialog.source_note.text())
        mask_box = dialog.part_boxes[Part.MASK]
        self.assertFalse(mask_box.isEnabled())
        self.assertIn("no mask", mask_box.toolTip())
        self.assertFalse(dialog.import_button.isEnabled())  # nothing ticked yet
        dialog.part_boxes[Part.ROIS].setChecked(True)
        self.assertTrue(dialog.import_button.isEnabled())

    def test_a_new_session_has_nothing_to_add_to(self) -> None:
        dialog = self._open_with_source()
        dialog.part_boxes[Part.ROIS].setChecked(True)
        dialog.rois_add.setChecked(True)
        dialog.into_new.setChecked(True)
        self.assertFalse(dialog.rois_add.isEnabled())
        self.assertEqual(dialog.choices().rois_mode, REPLACE)
        self.assertTrue(dialog.new_session_label())
        dialog.new_name.setText("")
        self.assertFalse(dialog.import_button.isEnabled())  # a new session needs a name

    def test_preview_shows_the_strip_and_revert_puts_everything_back(self) -> None:
        dialog = self._open_with_source()
        dialog.part_boxes[Part.ROIS].setChecked(True)
        dialog.preview_button.click()
        self._settle()
        self.assertIsNone(self.ui.dialog)
        self.assertTrue(self.importer.is_previewing())
        bar = self.ui.preview_bar
        self.assertFalse(bar.isHidden())
        self.assertIn("rois", bar.label.text())
        self.assertEqual(self._centres(), [(40.0, 20.0), (50.0, 30.0)])
        bar.revert_button.click()
        self.assertTrue(bar.isHidden())
        self.assertEqual(self._centres(), [(10.0, 10.0)])

    def test_import_keeps_at_once(self) -> None:
        dialog = self._open_with_source()
        dialog.part_boxes[Part.ROIS].setChecked(True)
        dialog.rois_add.setChecked(True)
        dialog.import_button.click()
        self._settle()
        _APP.processEvents()  # Keep is queued after the preview is in place
        self._settle()
        self.assertFalse(self.importer.is_previewing())
        self.assertTrue(self.ui.preview_bar.isHidden())
        self.assertEqual(self._centres(), [(10.0, 10.0), (40.0, 20.0), (50.0, 30.0)])
        record = json.loads((self._dir(self.session_a) / RECORD_FILE).read_text(encoding="utf-8"))
        self.assertEqual(len(record["imports"]), 1)
        self.assertTrue(any(message.startswith("Imported from") for message in self.messages))

    def test_the_placement_question_comes_only_when_the_geometries_differ(self) -> None:
        dialog = self._open_with_source()
        dialog.part_boxes[Part.ROIS].setChecked(True)
        geometry = self.parts.geometry
        geometry.restore_settings(replace(geometry.settings(), image_tools_enabled=True, flip_horizontal=True))
        dialog.preview_button.click()  # no answer = Cancel: nothing starts, the dialog stays
        self.assertEqual([kind for kind, _ in self.asked], ["imported_rois"])
        self.assertFalse(self.importer.is_previewing())
        self.assertIsNotNone(self.ui.dialog)

        self.answers["imported_rois"] = PLACE_BY_NUMBERS
        dialog.preview_button.click()
        self._settle()
        self.assertTrue(self.importer.is_previewing())
        self.assertEqual(self._centres(), [(40.0, 20.0), (50.0, 30.0)])  # as numbers: the same place in the displayed image
        self.importer.revert()

    def test_the_menu_refuses_during_a_preview(self) -> None:
        dialog = self._open_with_source()
        dialog.part_boxes[Part.ROIS].setChecked(True)
        dialog.preview_button.click()
        self._settle()
        self.ui.action.trigger()
        self.assertIsNone(self.ui.dialog)
        self.assertIn("Keep or Revert", self.messages[-1])
        self.importer.revert()


if __name__ == "__main__":
    unittest.main()

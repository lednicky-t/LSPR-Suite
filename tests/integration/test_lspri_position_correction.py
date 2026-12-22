"""The optional position correction in the app (2026-12-06, `docs/corrections_unification_plan_2026-12-06.md` section 13): the session block
(schema 1.22), the Position group's wand, and that the scan reads its transforms from `CorrectionsModule` (so switching the correction on
changes the affine of a moved cube, which is what marks its cells out of date: the cell hash holds the affine's bytes).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PyQt6 import QtWidgets  # noqa: E402

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app import app_rewrite
    from lspr_imaging_app.app_wiring.modules import analysis_scan_source
    from lspr_imaging_app.frame_naming import FrameNamingScheme
    from lspr_imaging_app.image_tools.chromatic import ChromaticModule
    from lspr_imaging_app.image_tools.corrections.module import CorrectionsModule
    from lspr_imaging_app.image_tools.corrections.position_table import build_table
    from lspr_imaging_app.analysis import position_effect as pe
    from lspr_imaging_app.panels.image.position_effect_presenter import report_html
    from lspr_imaging_app.panels.image.position_group import EFFECT_STOP_TEXT, EFFECT_TEXT, PositionGroup
    from lspr_imaging_app.storage.session import SessionState, load_session, save_session, session_path
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _table():
    return build_table([0, 1], np.array([[0.0, 0.0], [1.2, -0.4]]), np.array([0.0, 2e-4]), dataset_cubes=[0, 1, 2], shape=(100, 200),
                       reference_cube=0, engine_version=1, measured_at_utc="2026-12-06T10:00:00Z")


class SessionBlockTest(unittest.TestCase):
    def test_round_trip_and_an_older_file_is_off(self) -> None:
        corrections = CorrectionsModule(ChromaticModule())
        self.assertIsNone(corrections.state())  # nothing set: no block, the file as before 1.22
        corrections.restore_state(_table(), enabled=True)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root, naming = Path(tmp), FrameNamingScheme.for_dataset([0, 1, 2], [500.0])
            path = save_session(root, SessionState(), naming)
            self.assertNotIn("position_correction", json.loads(path.read_text(encoding="utf-8")))
            save_session(root, SessionState(position_correction=corrections.state()), naming)
            other = CorrectionsModule(ChromaticModule())
            other.restore_block(load_session(root).position_correction)
            self.assertTrue(other.position_active())
            self.assertEqual(other.position_table(), corrections.position_table())
            self.assertEqual(other.affine_for((1, 500.0)).tobytes(), corrections.affine_for((1, 500.0)).tobytes())
            payload = json.loads(session_path(root).read_text(encoding="utf-8"))
            del payload["position_correction"]
            payload["schema_version"] = "1.21"
            session_path(root).write_text(json.dumps(payload), encoding="utf-8")
            other.restore_block(load_session(root).position_correction)
            self.assertFalse(other.position_enabled())
            self.assertIsNone(other.position_table())

    def test_a_damaged_table_is_left_out_and_the_correction_is_off(self) -> None:
        corrections = CorrectionsModule(ChromaticModule())
        block = {"enabled": True, "table": dict(_table().to_json(), cubes=[2, 1, 0])}
        with self.assertLogs("lspr_imaging_app.image_tools.corrections.module", level="WARNING"):
            corrections.restore_block(block)
        self.assertFalse(corrections.position_enabled())
        self.assertIsNone(corrections.position_table())


class WandTest(unittest.TestCase):
    def test_wand_available_only_when_the_owner_says_and_emits_the_toggle(self) -> None:
        group = PositionGroup()
        seen: list[bool] = []
        group.apply_toggled.connect(seen.append)
        self.assertFalse(group.apply_button.isEnabled())  # no check yet
        group.set_apply_state(False, True, "click to apply")
        self.assertTrue(group.apply_button.isEnabled())
        self.assertEqual(group.apply_button.toolTip(), "click to apply")
        self.assertEqual(seen, [])  # the owner's state change emits nothing
        group.apply_button.click()
        self.assertEqual(seen, [True])
        group.set_apply_state(True, False, "")  # applied but the check is out of date: can still be switched off
        self.assertTrue(group.apply_button.isEnabled())


class EstimateEffectMenuTest(unittest.TestCase):
    def _texts(self, group: PositionGroup) -> list[str]:
        menu = group.position_menu()
        try:
            return [a.text() for a in menu.actions() if a.text()]
        finally:
            menu.deleteLater()

    def test_offered_only_when_it_can_run_and_becomes_its_stop(self) -> None:
        group = PositionGroup()
        self.assertNotIn(EFFECT_TEXT, self._texts(group))  # no up-to-date check: left out, not greyed
        group.set_effect_available(True)
        self.assertIn(EFFECT_TEXT, self._texts(group))
        group.set_effect_running(True)
        texts = self._texts(group)
        self.assertIn(EFFECT_STOP_TEXT, texts)
        self.assertNotIn(EFFECT_TEXT, texts)

    def test_report_lists_every_stretch_and_the_verdict(self) -> None:
        w = pe.Window(10, 49, tuple(range(10, 50)), 0.31)
        report = pe.EffectReport((pe.WindowEffect(w, 160, 0.182, 0.181, 0.999, 1, 2, 0.079, 0.082),), "peak position", 0.45, 95.0)
        html = report_html(report)
        self.assertIn("10-49", html)
        self.assertIn("182", html)
        self.assertIn(report.verdict(), html)


class ScanReadsCorrectionsTest(unittest.TestCase):
    def test_the_scan_source_sees_the_position_correction(self) -> None:
        m = app_rewrite._build_modules()
        m.session_autosave._suspended = True
        m.dataset.record_map = lambda: {}  # no dataset: the source only needs the frame list, and this test only reads its transforms
        try:
            before = np.asarray(analysis_scan_source(m).chromatic_affine(1, 500.0)).tobytes()
            m.corrections.restore_state(_table(), enabled=True)
            after = np.asarray(analysis_scan_source(m).chromatic_affine(1, 500.0))
            self.assertNotEqual(after.tobytes(), before)
            self.assertEqual(after.tobytes(), m.corrections.affine_for((1, 500.0)).tobytes())
            same = np.asarray(analysis_scan_source(m).chromatic_affine(0, 500.0)).tobytes()  # the reference cube does not move
            self.assertEqual(same, before)
        finally:
            undo_manager.clear()


if __name__ == "__main__":
    unittest.main()

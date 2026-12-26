"""`LblFitModule` (selection/lbl_fit_module.py): fits every sample ROI's LbL series off the GUI thread while active, ties each fit to the numbers it was made from,
adds the relative poor-fit flag over all ROIs, averages per-ROI S0 for a group, and keeps its options as a session block. Fakes stand in for the step table,
the plan and the ROI toolbox (only what the module reads); no helper process (the fits run in the module's worker thread)."""

from __future__ import annotations

import math
import sys
import time
import unittest

from PyQt6 import QtWidgets
from PyQt6.QtCore import QObject, pyqtSignal

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    import numpy as np

    from lspr_imaging_app.analysis import step_table as st
    from lspr_imaging_app.analysis.lbl_fit import END_ALL, FLAG_POOR_FIT, LblFitOptions
    from lspr_imaging_app.selection.lbl_fit_module import LblFitModule, LblFitSettings, options_from_dict, options_to_dict
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

CYCLES = 25
REFS = tuple(("m", k) for k in range(CYCLES))


class _Step:
    def __init__(self, k: int) -> None:
        self.ref, self.order, self.label = REFS[k], k + 1, f"H2O_{k}"


class _Plan(QObject):
    steps_changed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.steps = tuple(_Step(k) for k in range(CYCLES))

    def lbl_steps(self):
        return self.steps


class _Table(QObject):
    numbers_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.rows: dict[int, st.RowNumbers] = {}
        self.current = True

    def roi_numbers(self, roi_id: int):
        numbers = self.rows.get(int(roi_id))
        return None if numbers is None else (numbers, self.current)

    def roi_ids_with_numbers(self):
        return tuple(self.rows)


class _Toolbox:
    references = {99}

    def sample_ids(self, ids):
        return [int(i) for i in ids if int(i) not in self.references]


def _numbers(a: float, tau: float, *, noise: float = 0.02, seed: int = 0, second: float = 0.0) -> st.RowNumbers:
    """Step means of cycles 0..24 (origin 2): 700 + a (1 - exp(-n / tau)) [+ a fast second component]; n = 25 cubes, SD chosen so SEM = `noise`."""
    rng = np.random.default_rng(seed)
    n = np.arange(CYCLES, dtype=float) - 2
    y = 700.0 + np.where(n >= 0, a * (1 - np.exp(-n / tau)) + second * (1 - np.exp(-n / 0.8)), 0.0) + rng.normal(0, noise, CYCLES)
    return st.RowNumbers(refs=REFS, n=np.full(CYCLES, 25), mean=y, sd=np.full(CYCLES, noise * 5.0))


def _wait(condition, timeout: float = 20.0) -> None:
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        _APP.processEvents()
        time.sleep(0.01)


class LblFitModuleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.table, self.plan, self.toolbox = _Table(), _Plan(), _Toolbox()
        self.module = LblFitModule(self.table, self.plan, self.toolbox)
        self.module.set_options(LblFitOptions(end_rule=END_ALL))
        self.finished: list[tuple[str, str]] = []
        self.module.finished.connect(lambda status, text: self.finished.append((status, text)))
        for i in range(1, 11):
            self.table.rows[i] = _numbers(6.0, 5.0, seed=i)
        self.table.rows[99] = _numbers(6.0, 5.0)  # a reference ROI: never fitted

    def _run(self) -> None:
        count = len(self.finished)
        self.table.numbers_changed.emit()
        _wait(lambda: len(self.finished) > count)

    def test_nothing_is_fitted_while_inactive(self) -> None:
        self.table.numbers_changed.emit()
        for _ in range(30):
            _APP.processEvents()
            time.sleep(0.01)
        self.assertEqual(self.finished, [])
        self.assertIsNone(self.module.roi_fit(1))

    def test_fits_every_sample_roi_and_a_group_is_the_mean_of_its_members(self) -> None:
        self.module.set_active(True)
        _wait(lambda: self.finished)
        self.assertEqual(self.finished[-1][0], "completed")
        fit, current = self.module.roi_fit(1)
        self.assertTrue(current)
        self.assertAlmostEqual(fit.s0, 1.2, delta=0.1)
        self.assertIsNone(self.module.roi_fit(99))
        group = self.module.group_value([1, 2, 3, 99])
        expected = [self.module.roi_fit(i)[0].s0 for i in (1, 2, 3)]
        self.assertEqual((group.n_fitted, group.n_members), (3, 3))
        self.assertAlmostEqual(group.mean, float(np.mean(expected)), places=12)
        self.assertAlmostEqual(group.sd, float(np.std(expected, ddof=1)), places=12)
        self.assertTrue(group.current)

    def test_a_fit_is_never_shown_for_other_numbers(self) -> None:
        self.module.set_active(True)
        _wait(lambda: self.finished)
        self.table.rows[1] = _numbers(12.0, 5.0, seed=1)  # recalculated: a new numbers object
        self.assertIsNone(self.module.roi_fit(1))
        self._run()
        self.assertAlmostEqual(self.module.roi_fit(1)[0].s0, 2.4, delta=0.2)
        self.table.current = False
        self.assertFalse(self.module.roi_fit(1)[1])  # out-of-date numbers: the fit says so too

    def test_poor_fit_flag_is_relative_and_summarised(self) -> None:
        self.table.rows[10] = _numbers(4.0, 6.0, seed=10, second=4.0)  # a second, fast component: much worse than the others
        self.module.set_active(True)
        _wait(lambda: self.finished)
        self.assertIn(FLAG_POOR_FIT, self.module.roi_fit(10)[0].flags)
        self.assertNotIn(FLAG_POOR_FIT, self.module.roi_fit(1)[0].flags)
        summary = self.module.summary()
        self.assertEqual((summary.fitted, summary.no_fit), (10, 0))
        self.assertEqual(summary.flags[FLAG_POOR_FIT], 1)
        self.assertTrue(math.isfinite(summary.median_chi2))

    def test_new_options_refit_and_are_a_session_value(self) -> None:
        changed: list[bool] = []
        self.module.options_changed.connect(lambda: changed.append(True))
        self.module.set_active(True)
        _wait(lambda: self.finished)
        count = len(self.finished)
        self.module.set_options(LblFitOptions(end_rule=END_ALL, start_cycle=4))
        self.assertEqual(changed, [True])
        self.assertIsNone(self.module.roi_fit(1))  # made with the old options
        _wait(lambda: len(self.finished) > count)
        self.assertEqual(self.module.roi_fit(1)[0].origin_cycle, 3)
        with self.assertRaises(ValueError):
            self.module.set_options(LblFitOptions(tau_min=0.0))
        state = self.module.settings().state()
        other = LblFitModule(_Table(), _Plan(), _Toolbox())
        other.settings().restore_state(state)
        self.assertEqual(other.options(), self.module.options())
        self.assertIsNone(LblFitSettings().state())  # the defaults write no block
        other.settings().restore_state(None)
        self.assertEqual(other.options(), LblFitOptions())

    def test_the_options_go_into_the_session_file_and_come_back(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        from lspr_imaging_app.frame_naming import FrameNamingScheme
        from lspr_imaging_app.storage.session import SESSION_SCHEMA_VERSION, SessionState, load_session, save_session, session_path

        self.assertEqual(SESSION_SCHEMA_VERSION, "1.27")
        settings = LblFitSettings()
        settings.set_options(LblFitOptions(start_cycle=4, a_max=math.inf, poor_fit_factor=4.0))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            naming = FrameNamingScheme.for_dataset([0, 1], [500.0, 550.0])
            save_session(root, SessionState(lbl_fit=settings.state()), naming)
            payload = json.loads(session_path(root).read_text(encoding="utf-8"))
            self.assertEqual(payload["lbl_fit"]["options"]["start_cycle"], 4)
            self.assertIsNone(payload["lbl_fit"]["options"]["a_max"])
            back = LblFitSettings()
            back.restore_state(load_session(root).lbl_fit)
            self.assertEqual(back.options(), settings.options())
            save_session(root, SessionState(), naming)  # the defaults: no block
            self.assertNotIn("lbl_fit", json.loads(session_path(root).read_text(encoding="utf-8")))
            payload["lbl_fit"] = "junk"
            session_path(root).write_text(json.dumps(payload), encoding="utf-8")
            with self.assertLogs("lspr_imaging_app.storage.session", "WARNING"):
                self.assertIsNone(load_session(root).lbl_fit)

    def test_an_option_change_is_one_undo_step(self) -> None:
        from lspr_imaging_app.undo import undo_manager

        undo_manager.clear()
        settings = LblFitSettings()
        changes: list[bool] = []
        settings.changed.connect(lambda: changes.append(True))
        settings.set_options(LblFitOptions(start_cycle=4))
        settings.set_options(LblFitOptions(start_cycle=5))
        undo_manager.undo()
        self.assertEqual(settings.options().start_cycle, 4)
        undo_manager.undo()
        self.assertEqual(settings.options(), LblFitOptions())
        undo_manager.redo()
        self.assertEqual(settings.options().start_cycle, 4)
        self.assertEqual(len(changes), 5)  # every value, set or undone, is announced (the fits and the autosave follow it)
        settings.restore_state({"options": {"start_cycle": 7}})  # a session load is not a step
        undo_manager.undo()  # undoes the redo above, not the load
        self.assertEqual(settings.options(), LblFitOptions())
        undo_manager.clear()

    def test_fits_run_while_anything_shows_them(self) -> None:
        self.module.set_active(True, "table")
        self.module.set_active(True, "plot")
        self.module.set_active(False, "table")
        self.assertTrue(self.module.is_active())  # the plot still shows them
        _wait(lambda: self.finished)
        self.module.set_active(False, "plot")
        self.assertFalse(self.module.is_active())

    def test_dropped_numbers_drop_the_fit(self) -> None:
        self.module.set_active(True)
        _wait(lambda: self.finished)
        del self.table.rows[2]
        self.table.numbers_changed.emit()
        _wait(lambda: self.module.summary().fitted == 9)


class OptionsDictTest(unittest.TestCase):
    def test_round_trip_and_infinity_as_none(self) -> None:
        options = LblFitOptions(start_cycle=4, last_cycle=20, a_max=math.inf, poor_fit_factor=4.0)
        data = options_to_dict(options)
        self.assertIsNone(data["a_max"])
        self.assertEqual(options_from_dict(data), options)

    def test_unreadable_values_fall_back(self) -> None:
        self.assertEqual(options_from_dict(None), LblFitOptions())
        self.assertEqual(options_from_dict({"start_cycle": "x", "tau_max": 50}).tau_max, 50.0)
        self.assertEqual(options_from_dict({"start_cycle": "x"}).start_cycle, 3)
        self.assertEqual(options_from_dict({"tau_min": 9, "tau_max": 1}), LblFitOptions())  # unusable together: the defaults


if __name__ == "__main__":
    unittest.main()

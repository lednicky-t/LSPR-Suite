"""Estimate effect of the position correction (`analysis/position_effect.py`): choosing the stretches, the noise and drift figures, the verdict, and the
run from scans to fits to report (the scans replaced by synthetic spectra: a peak that is noisier without the correction than with it)."""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import position_effect as pe
    from lspr_imaging_app.analysis.settings import MetricSettings
    from lspr_imaging_app.progress import Cancelled
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402


class WindowTests(unittest.TestCase):
    def test_picks_the_stretches_that_move_most_without_overlap(self) -> None:
        cubes = np.arange(200)
        moves = np.zeros((200, 2))
        moves[50:60, 1] = np.linspace(0, 0.5, 10)  # a ramp near cube 50
        moves[60:, 1] = 0.5
        moves[150:155, 0] = 0.3  # a small blip near cube 150
        windows = pe.choose_windows(cubes, moves, length=40, count=3)
        self.assertGreaterEqual(len(windows), 2)
        self.assertTrue(any(w.first <= 50 and w.last >= 59 for w in windows))
        firsts = [w.first for w in windows]
        self.assertEqual(firsts, sorted(firsts))
        for a, b in zip(windows, windows[1:]):
            self.assertGreater(b.first, a.last)

    def test_no_movement_no_window_and_short_dataset_one_window(self) -> None:
        self.assertEqual(pe.choose_windows(np.arange(100), np.zeros((100, 2))), ())
        one = pe.choose_windows(np.arange(10), np.column_stack([np.linspace(0, 1, 10), np.zeros(10)]))
        self.assertEqual(len(one), 1)
        self.assertEqual((one[0].first, one[0].last), (0, 9))

    def test_movement_includes_rotation_at_the_corner(self) -> None:
        m = pe.movement_px(np.zeros((1, 2)), np.array([1e-3]), (101, 201))
        np.testing.assert_allclose(m[0], [1e-3 * np.hypot(100, 50)] * 2)


class FigureTests(unittest.TestCase):
    def test_noise_ignores_a_slow_trend_and_drift_sees_it(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(scale=0.1, size=400)
        self.assertAlmostEqual(pe.noise(x + np.linspace(0, 5, 400)), pe.noise(x), delta=0.005)
        self.assertAlmostEqual(pe.drift(np.linspace(0, 5, 400)), 4.0, delta=0.05)
        self.assertTrue(np.isnan(pe.noise(np.array([1.0, np.nan, 2.0]))))

    def test_verdict(self) -> None:
        w = pe.Window(0, 9, tuple(range(10)), 0.3)
        same = pe.WindowEffect(w, 10, 0.18, 0.18, 1.0, 0, 0, 0.08, 0.081)
        lower = pe.WindowEffect(w, 10, 0.18, 0.12, 0.66, 9, 0, 0.08, 0.02)
        self.assertIn("optional", pe.EffectReport((same,), "m", 0.4, 1.0).verdict())
        self.assertIn("worth switching on", pe.EffectReport((lower,), "m", 0.4, 1.0).verdict())
        self.assertIn("-34", pe.EffectReport((lower,), "m", 0.4, 1.0).summary())


class RunTests(unittest.TestCase):
    WL = np.linspace(500.0, 700.0, 21)

    def _arrays(self, noise_px: float, cubes: list[int], rng) -> tuple[object, np.ndarray, np.ndarray]:
        """Two sample ROIs and one reference ROI; the sample's peak wanders with ``noise_px`` (nm) from cube to cube."""
        n = len(cubes)
        mean = np.full((n, 3, self.WL.size, 2), np.nan)
        for r in range(3):
            peaks = 600.0 + rng.normal(scale=noise_px, size=n)
            for c in range(n):
                absorbance = 0.3 * np.exp(-0.5 * ((self.WL - peaks[c]) / 30.0) ** 2) + 0.05
                mean[c, r, :, 1] = 1000.0  # rim
                mean[c, r, :, 0] = 1000.0 * 10 ** (-absorbance)
        valid = np.ones(mean.shape, dtype=np.int32)
        plan = SimpleNamespace(roi_ids=(1, 2, 3), wavelength_axis_nm=self.WL)
        return plan, mean, valid

    def test_scans_fits_and_compares(self) -> None:
        rng = np.random.default_rng(5)
        window = pe.Window(10, 49, tuple(range(10, 50)), 0.4)
        request = pe.EffectRequest(off=object(), on=object(), windows=(window,), extra_cubes=(), sample_ids=frozenset({1, 2}),
                                   formula_key="absorbance", metric=MetricSettings(fit_method="polynomial", poly_order=4), largest_shift_px=0.4)
        calls: list[str] = []

        def fake_scan(source, cubes, report, cancelled, span, label, processes):
            calls.append(label)
            return self._arrays(0.5 if source is request.off else 0.25, cubes, rng)

        seen: list[float] = []
        with mock.patch.object(pe, "_scan", fake_scan):
            report = pe.run_effect(request, None, progress=lambda f, _m: seen.append(f))
        self.assertEqual(len(calls), 2)
        (effect,) = report.windows
        self.assertEqual(effect.rois, 2)  # the reference ROI (3) is left out
        self.assertLess(effect.noise_on, effect.noise_off)
        self.assertLess(effect.noise_ratio, 0.8)
        self.assertEqual(seen[-1], 1.0)

    def test_refuses_the_response_metric_and_honours_stop(self) -> None:
        window = pe.Window(0, 9, tuple(range(10)), 0.4)
        request = pe.EffectRequest(object(), object(), (window,), (), frozenset({1}), "absorbance", MetricSettings(fit_method="response"), 0.4)
        with self.assertRaises(ValueError):
            pe.run_effect(request, None)
        request = pe.EffectRequest(object(), object(), (window,), (), frozenset({1}), "absorbance", MetricSettings(), 0.4)
        with self.assertRaises(Cancelled):
            pe.run_effect(request, None, cancelled=lambda: True)


if __name__ == "__main__":
    unittest.main()

"""LbL fit (`analysis/lbl_fit.py`): one saturating exponential per ROI, S0 = A / tau, on synthetic series with known numbers."""

from __future__ import annotations

import math
import unittest

import numpy as np

from lspr_imaging_app.analysis.lbl_fit import (
    END_ALL,
    END_LAST,
    FLAG_AT_LIMIT,
    FLAG_NOT_LEVELLED,
    FLAG_POOR_FIT,
    WEIGHT_EQUAL,
    LblFitOptions,
    fit_lbl,
    fit_window,
    mark_poor_fits,
)


def _series(a: float, tau: float, *, origin: int = 2, cycles: int = 30, b: float = 700.0, noise: float = 0.0, seed: int = 0,
            early: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Step means per cycle: flat-ish before the origin (`early` per cycle), then b + a (1 - exp(-n / tau)); SEM `noise` (or 0.01 for noiseless)."""
    rng = np.random.default_rng(seed)
    k = np.arange(cycles, dtype=np.float64)
    n = k - origin
    y = np.where(n >= 0, b + a * (1.0 - np.exp(-n / tau)), b + early * n)
    sem = np.full(cycles, noise if noise > 0 else 0.01)
    if noise > 0:
        y = y + rng.normal(0.0, noise, cycles)
    return y, sem


class LblFitTest(unittest.TestCase):
    def assertClose(self, value: float, expected: float, *, rel: float = 0.0, abs_tol: float = 0.0) -> None:
        self.assertTrue(math.isclose(value, expected, rel_tol=rel, abs_tol=abs_tol), f"{value!r} is not close to {expected!r} (rel {rel}, abs {abs_tol})")

    def test_recovers_known_numbers_noiseless(self) -> None:
        y, sem = _series(8.0, 4.0)
        fit = fit_lbl(y, sem, LblFitOptions(end_rule=END_ALL))
        self.assertTrue(fit.ok)
        self.assertEqual(fit.reason, "")
        self.assertClose(fit.a, 8.0, rel=1e-6)
        self.assertClose(fit.tau, 4.0, rel=1e-6)
        self.assertClose(fit.s0, 2.0, rel=1e-6)
        self.assertClose(fit.offset, 700.0, abs_tol=1e-6)
        self.assertEqual((fit.origin_cycle, fit.end_cycle, fit.n_points), (2, 29, 28))
        self.assertEqual(fit.flags, ())
        self.assertClose(fit.curve([2, 6])[1], 700.0 + 8.0 * (1 - math.exp(-1.0)), rel=1e-9)

    def test_falling_shift_is_signed_back(self) -> None:
        """An energy metric falls as the film grows: the fit works on the rise and gives A, S0 and the curve with the data's sign."""
        y, sem = _series(8.0, 4.0)
        fit = fit_lbl(-y, sem, LblFitOptions(end_rule=END_ALL))
        self.assertClose(fit.s0, -2.0, rel=1e-6)
        self.assertClose(fit.a, -8.0, rel=1e-6)
        self.assertClose(fit.tau, 4.0, rel=1e-6)
        self.assertClose(fit.curve([10])[0], -y[10], rel=1e-9)

    def test_end_rule_stops_before_two_falls_in_a_row(self) -> None:
        y, _sem = _series(8.0, 4.0)
        y[18:] = y[17] - 0.05 * np.arange(1, 13)  # falls from cycle 18 on
        y[12] = y[11] - 0.01  # one fall alone does not end the window
        self.assertEqual(fit_window(y, LblFitOptions()), (2, 17, 1))
        self.assertEqual(fit_window(y, LblFitOptions(falls_in_row=1))[1], 11)

    def test_last_cycle_caps_the_window(self) -> None:
        y, sem = _series(8.0, 4.0)
        self.assertEqual(fit_window(y, LblFitOptions(end_rule=END_LAST, last_cycle=12))[1], 12)
        self.assertEqual(fit_window(y, LblFitOptions(end_rule=END_ALL, last_cycle=12))[1], 12)
        with self.assertRaises(ValueError):
            fit_lbl(y, sem, LblFitOptions(end_rule=END_LAST))

    def test_missing_cycle_is_left_out_not_an_end(self) -> None:
        y, sem = _series(8.0, 4.0)
        y[9] = math.nan
        fit = fit_lbl(y, sem, LblFitOptions(end_rule=END_ALL))
        self.assertEqual((fit.end_cycle, fit.n_points), (29, 27))
        self.assertClose(fit.s0, 2.0, rel=1e-6)

    def test_too_few_points_and_no_origin_give_reasons(self) -> None:
        y, sem = _series(8.0, 4.0, cycles=6)
        fit = fit_lbl(y, sem)
        self.assertFalse(fit.ok)
        self.assertIn("needs 5", fit.reason)
        y2, sem2 = _series(8.0, 4.0)
        y2[2] = math.nan
        fit2 = fit_lbl(y2, sem2)
        self.assertFalse(fit2.ok)
        self.assertIn("origin cycle 2", fit2.reason)

    def test_not_levelled_off_flag_and_s0_still_holds(self) -> None:
        """Stopping at about one tau: A and tau trade off, S0 stays close (the trap of Item 17)."""
        y, sem = _series(8.0, 10.0, noise=0.02, seed=3)
        fit = fit_lbl(y, sem, LblFitOptions(end_rule=END_LAST, last_cycle=12))
        self.assertIn(FLAG_NOT_LEVELLED, fit.flags)
        self.assertClose(fit.s0, 0.8, rel=0.1)
        self.assertLess(fit.s0_u / abs(fit.s0), fit.tau_u / fit.tau)  # S0 is better defined than tau here

    def test_poor_fit_flag_is_relative_to_the_median(self) -> None:
        """A two-component ROI among ordinary ones is flagged; the ordinary ones are not, and a single fit is never flagged on its own."""
        options = LblFitOptions(end_rule=END_ALL)
        ordinary = [fit_lbl(*_series(8.0, 4.0, noise=0.02, seed=s), options) for s in range(9)]
        k = np.arange(30.0) - 2
        y = 700 + np.where(k >= 0, 5 * (1 - np.exp(-k / 1.0)) + 5 * (1 - np.exp(-k / 8.0)), 0.0)
        odd = fit_lbl(y, np.full(30, 0.02), options)
        self.assertNotIn(FLAG_POOR_FIT, odd.flags)  # per ROI no flag: it needs the others
        marked, median = mark_poor_fits([*ordinary, odd], options)
        self.assertClose(median, float(np.median([f.chi2_red for f in [*ordinary, odd]])), rel=1e-12)
        self.assertIn(FLAG_POOR_FIT, marked[-1].flags)
        self.assertFalse(any(FLAG_POOR_FIT in f.flags for f in marked[:-1]))
        self.assertEqual(mark_poor_fits(marked, options)[0], marked)  # marking twice adds nothing
        unweighted = [fit_lbl(*_series(8.0, 4.0, noise=0.02), LblFitOptions(weighting=WEIGHT_EQUAL))]
        self.assertTrue(math.isnan(mark_poor_fits(unweighted)[1]))

    def test_limit_flag(self) -> None:
        y, sem = _series(8.0, 4.0)
        fit = fit_lbl(y, sem, LblFitOptions(end_rule=END_ALL, tau_max=2.0))
        self.assertClose(fit.tau, 2.0, rel=1e-6)
        self.assertIn(FLAG_AT_LIMIT, fit.flags)

    def test_unweighted_fit_has_no_chi2_but_uncertainties(self) -> None:
        y, sem = _series(8.0, 4.0, noise=0.02, seed=5)
        fit = fit_lbl(y, sem, LblFitOptions(end_rule=END_ALL, weighting=WEIGHT_EQUAL))
        self.assertTrue(fit.ok)
        self.assertTrue(math.isnan(fit.chi2_red))
        self.assertTrue(math.isfinite(fit.s0_u) and fit.s0_u > 0)

    def test_bad_options_are_refused(self) -> None:
        self.assertEqual(LblFitOptions().problem(), "")
        for bad in (LblFitOptions(start_cycle=0), LblFitOptions(tau_min=5, tau_max=1), LblFitOptions(a_min=-1), LblFitOptions(min_points=2),
                    LblFitOptions(end_rule="x"), LblFitOptions(falls_in_row=0), LblFitOptions(poor_fit_factor=1.0)):
            self.assertTrue(bad.problem(), bad)

    def test_s0_uncertainty_covers_the_true_value(self) -> None:
        """Honest error bars: the true S0 lies within +/- s0_u in about 68 % of the runs (window ~3 tau, 20 points)."""
        runs, inside = 400, 0
        for seed in range(runs):
            y, sem = _series(6.0, 5.0, noise=0.05, seed=seed, cycles=22)
            fit = fit_lbl(y, sem, LblFitOptions(end_rule=END_ALL))
            inside += abs(fit.s0 - 1.2) <= fit.s0_u
        self.assertTrue(0.6 <= inside / runs <= 0.85, inside / runs)


if __name__ == "__main__":
    unittest.main()

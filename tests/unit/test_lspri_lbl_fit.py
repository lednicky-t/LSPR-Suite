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
    fit_many,
    fit_window,
    mark_poor_fits,
)


def _curve_fit_reference(y_all: np.ndarray, sem_all: np.ndarray, options: LblFitOptions) -> tuple[float, float, float, float, float]:
    """(S0, S0_u, A, tau, chi2) by scipy's `curve_fit` (trf, bounded) over the same window and points: the solver the fit used before 2026-12-31."""
    from scipy.optimize import curve_fit

    origin, end, sign = fit_window(y_all, options)
    weighted = options.weighting != WEIGHT_EQUAL
    y, s = y_all[origin:end + 1], sem_all[origin:end + 1]
    use = np.isfinite(y) & (np.isfinite(s) & (s > 0) if weighted else True)
    x = (np.arange(origin, end + 1)[use] - origin).astype(float)
    y, s = sign * y[use], s[use]

    def model(n, b, a, tau):
        return b + a * (1.0 - np.exp(-n / tau))

    p, cov = curve_fit(model, x, y, p0=[y[0], max(np.max(y) - y[0], 1e-3) * 1.2, min(4.0, options.tau_max * 0.9)], sigma=s if weighted else None,
                       absolute_sigma=weighted, bounds=([-np.inf, options.a_min, options.tau_min], [np.inf, options.a_max, options.tau_max]),
                       method="trf", maxfev=20000)
    b, a, tau = p
    sigma = s if weighted else np.ones_like(y)
    chi2 = float(np.sum(((y - model(x, b, a, tau)) / sigma) ** 2)) / (len(x) - 3)
    if weighted:
        cov = cov * max(1.0, chi2)
    var_s0 = cov[1, 1] / tau**2 + cov[2, 2] * a**2 / tau**4 - 2 * cov[1, 2] * a / tau**3
    return sign * a / tau, math.sqrt(var_s0), sign * a, tau, chi2


def _chi2_of(fit, y_all: np.ndarray, sem_all: np.ndarray, options: LblFitOptions) -> float:
    """The fit's sum of squares per degree of freedom over its own points, as `_curve_fit_reference` counts it (unweighted: plain squares)."""
    weighted = options.weighting != WEIGHT_EQUAL
    cycles = np.arange(fit.origin_cycle, fit.end_cycle + 1)
    y, s = y_all[cycles], sem_all[cycles]
    use = np.isfinite(y) & (np.isfinite(s) & (s > 0) if weighted else True)
    sigma = s[use] if weighted else 1.0
    return float(np.sum(((y[use] - fit.curve(cycles[use])) / sigma) ** 2)) / (fit.n_points - 3)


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

    def test_agrees_with_curve_fit_and_never_has_a_higher_chi2(self) -> None:
        """The variable-projection solver against scipy's `curve_fit` on noisy series of several shapes (fast / slow, levelled / not, falling, a tau limit,
        unweighted): the same minimum. Tolerance from the real-data comparison (`docs/lbl_fit_speed_2026-12-31.md`: max 2.6e-4 relative, where curve_fit stops
        early on a flat minimum, and there its chi2 is the higher one)."""
        cases = [
            (dict(a=8.0, tau=4.0, noise=0.03, seed=1), LblFitOptions()),
            (dict(a=6.0, tau=12.0, noise=0.05, seed=2), LblFitOptions(end_rule=END_ALL)),
            (dict(a=3.0, tau=1.5, noise=0.02, seed=3), LblFitOptions(end_rule=END_ALL)),
            (dict(a=-5.0, tau=6.0, noise=0.04, seed=4), LblFitOptions(end_rule=END_ALL)),
            (dict(a=8.0, tau=4.0, noise=0.03, seed=5), LblFitOptions(end_rule=END_ALL, tau_max=3.0)),
            (dict(a=8.0, tau=4.0, noise=0.03, seed=6), LblFitOptions(end_rule=END_ALL, weighting=WEIGHT_EQUAL)),
            (dict(a=8.0, tau=10.0, noise=0.03, seed=7), LblFitOptions(end_rule=END_LAST, last_cycle=12)),
        ]
        for kwargs, options in cases:
            with self.subTest(**kwargs, options=options):
                y, sem = _series(kwargs["a"], kwargs["tau"], noise=kwargs["noise"], seed=kwargs["seed"])
                fit = fit_lbl(y, sem, options)
                s0, s0_u, a, tau, chi2 = _curve_fit_reference(y, sem, options)
                self.assertTrue(fit.ok)
                for name, value, expected in (("s0", fit.s0, s0), ("s0_u", fit.s0_u, s0_u), ("a", fit.a, a), ("tau", fit.tau, tau)):
                    self.assertClose(value, expected, rel=5e-4, abs_tol=1e-9)
                self.assertLessEqual(_chi2_of(fit, y, sem, options), chi2 * (1 + 1e-9))

    def test_the_same_bits_whatever_the_batches(self) -> None:
        """ROIs are solved together but each on its own numbers: a ROI's fit is bit-for-bit the same alone, in a batch, or in another batch (the app cuts the ROIs
        into tasks of 250), also next to series of a different length or with nothing to fit."""
        options = LblFitOptions()
        series = [(i, *_series(4.0 + i % 5, 2.0 + i % 7, noise=0.02, seed=i)) for i in range(40)]
        series.append((99, *_series(8.0, 4.0, cycles=6)))  # too few points
        series.append((98, *_series(8.0, 4.0, cycles=24, noise=0.02, seed=98)))  # another series length
        alone = [(key, fit_lbl(y, sem, options)) for key, y, sem in series]
        together = fit_many(series, options)
        split = fit_many(series[:13], options) + fit_many(series[13:], options)
        self.assertEqual([k for k, _ in together], [k for k, _y, _s in series])
        for got in (together, split):
            for (_k, a), (_k2, b) in zip(alone, got):
                self.assertEqual(repr(a), repr(b))  # repr: NaN fields compare equal, every bit of every float shows

    def test_bad_options_are_refused(self) -> None:
        self.assertEqual(LblFitOptions().problem(), "")
        self.assertTrue(LblFitOptions(tau_max=math.inf).problem())  # the tau search runs over a finite range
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

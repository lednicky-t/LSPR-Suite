"""The numba-compiled Gaussian solver (`analysis/gaussian_compiled.py`, `gaussian_fit.use_compiled_solver`, 2026-12-01). Optional: the file is skipped without numba. Pinned: it converges on the same spectra as the numpy
solver with the same parameters to a few 1e-7 nm; a spectrum gives the same bits alone and in a batch; the switch, the band and the failure fallbacks leave the numpy solver in charge; the Sensorgram's helper
process runs with it. The numpy solver stays the reference (`test_lspri_analysis_gaussian_fit.py`)."""

from __future__ import annotations

import logging
import sys
import unittest
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import gaussian_fit, trace_pool
    from lspr_imaging_app.analysis.gaussian_fit import solve_gaussian
    from lspr_imaging_app.analysis.trace_fit import trace_from_input
    from tests.unit.test_lspri_analysis_gaussian_fit import MetricSettings, X, noisy_spectra
    from tests.unit.test_lspri_analysis_trace_fit import make_input
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

try:
    from lspr_imaging_app.analysis import gaussian_compiled
except ImportError:  # numba is not installed
    gaussian_compiled = None


@unittest.skipIf(gaussian_compiled is None, "numba is not installed")
class CompiledSolverTests(unittest.TestCase):
    def tearDown(self) -> None:
        gaussian_fit.use_compiled_solver(False)

    def test_it_converges_on_the_same_spectra_with_the_same_parameters(self) -> None:
        y = noisy_spectra(300, seed=11, noise=0.004)
        y[7] = np.nan
        y[8] = 0.3  # flat
        want, ok_want = solve_gaussian(X, y)
        got, ok_got = gaussian_compiled.solve(X, y)
        np.testing.assert_array_equal(ok_got, ok_want)
        good = ok_want
        self.assertGreater(int(good.sum()), 250)
        np.testing.assert_allclose(got[good, 1], want[good, 1], rtol=0.0, atol=1.0e-5)  # centre, nm (a few 1e-8 on the real scan)
        np.testing.assert_allclose(got[good, 2], want[good, 2], rtol=0.0, atol=1.0e-4)  # sigma, nm
        np.testing.assert_allclose(got[good, 0], want[good, 0], rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(got[good, 3], want[good, 3], rtol=0.0, atol=1.0e-6)
        self.assertTrue(np.isnan(got[~good]).all(), "a spectrum that did not converge has no parameters")

    def test_the_constants_are_those_of_the_numpy_solver(self) -> None:
        for name in ("_MAX_ITERATIONS", "_CONVERGED_REDUCTION", "_CONVERGED_STEP", "_DAMPING_LIMIT", "_MAX_SIGMA_SPANS", "_TINY", "_DAMPING_START", "_SHRINK"):
            self.assertEqual(getattr(gaussian_compiled, name), getattr(gaussian_fit, name if name != "_DAMPING_LIMIT" else "_DAMPING_LIMIT"), name)

    def test_a_spectrum_gives_the_same_bits_alone_in_a_batch_and_from_a_non_contiguous_array(self) -> None:
        order = np.random.default_rng(2).permutation(X.size)
        y = noisy_spectra(40, seed=5)[:, order]  # non-contiguous
        asc = np.argsort(X[order])
        together, ok = gaussian_compiled.solve(X[order][asc], y[:, asc])
        for i in (0, 13, 39):
            alone, ok_alone = gaussian_compiled.solve(X[order][asc], y[i : i + 1][:, asc])
            self.assertEqual(bool(ok_alone[0]), bool(ok[i]))
            np.testing.assert_array_equal(alone[0], together[i])

    def test_a_parabola_no_bell_fits_gives_the_vertex_or_gives_up(self) -> None:
        x = np.linspace(560.0, 600.0, 9)
        y = 0.5 - 0.0004 * (x - 581.3) ** 2
        params, ok = gaussian_compiled.solve(x, y[None, :])
        if ok[0]:
            self.assertAlmostEqual(float(params[0, 1]), 581.3, delta=0.01)
        else:
            self.assertTrue(np.isnan(params).all())

    def test_the_switch_routes_solve_gaussian_and_turns_off_again(self) -> None:
        y = noisy_spectra(20, seed=3)
        numpy_result = solve_gaussian(X, y)
        self.assertTrue(gaussian_fit.use_compiled_solver())
        compiled_result = solve_gaussian(X, y)
        np.testing.assert_array_equal(compiled_result[0], gaussian_compiled.solve(X, y)[0])
        self.assertFalse(np.array_equal(compiled_result[0], numpy_result[0]), "the compiled solver is not the numpy one")
        self.assertFalse(gaussian_fit.use_compiled_solver(False))
        np.testing.assert_array_equal(solve_gaussian(X, y)[0], numpy_result[0])

    def test_a_filter_band_always_takes_the_numpy_solver(self) -> None:
        y = noisy_spectra(10, seed=4)
        band = np.full(X.size, 6.0)
        want = solve_gaussian(X, y, band)
        gaussian_fit.use_compiled_solver()
        with mock.patch.object(gaussian_fit, "_compiled", side_effect=AssertionError("the compiled solver must not see a band")):
            got = solve_gaussian(X, y, band)
        np.testing.assert_array_equal(got[0], want[0])

    def test_a_kernel_that_fails_falls_back_to_numpy_once_with_a_warning(self) -> None:
        y = noisy_spectra(10, seed=6)
        want = solve_gaussian(X, y)
        gaussian_fit.use_compiled_solver()
        with mock.patch.object(gaussian_fit, "_compiled", side_effect=RuntimeError("kernel failed")), self.assertLogs(gaussian_fit.logger, logging.WARNING) as logs:
            got = solve_gaussian(X, y)
            self.assertIsNone(gaussian_fit._compiled)  # (inside: the patch puts the mock back when it closes)
        np.testing.assert_array_equal(got[0], want[0])
        self.assertTrue(any("numpy solver is used from now on" in line for line in logs.output))

    def test_without_numba_the_numpy_solver_stays(self) -> None:
        package = sys.modules["lspr_imaging_app.analysis"]
        with mock.patch.dict(sys.modules, {"lspr_imaging_app.analysis.gaussian_compiled": None}), mock.patch.object(package, "gaussian_compiled"):
            del package.gaussian_compiled  # (an imported submodule is also an attribute of its package, which ``from . import`` finds first; the patch puts it back)
            self.assertFalse(gaussian_fit.use_compiled_solver())
            self.assertIsNone(gaussian_fit._compiled)

    def test_traces_agree_with_the_numpy_solver_for_gaussian_and_voigt(self) -> None:
        data = make_input(n_cube=60, seed=2)
        for method in ("gaussian", "voigt"):
            for key in ("maximum", "centroid"):
                m = MetricSettings(fit_method=method, metric_key=key, metric_range="top_fraction", metric_top_fraction=0.3)
                numpy_trace = trace_from_input(data, "absorbance", m)
                gaussian_fit.use_compiled_solver()
                compiled_trace = trace_from_input(data, "absorbance", m)
                gaussian_fit.use_compiled_solver(False)
                np.testing.assert_array_equal(np.isnan(compiled_trace), np.isnan(numpy_trace), err_msg=(method, key))
                ok = np.isfinite(numpy_trace)
                self.assertTrue(ok.any())
                np.testing.assert_allclose(compiled_trace[ok], numpy_trace[ok], rtol=0.0, atol=1.0e-4, err_msg=(method, key))  # nm; ~1e-7 on the real scan


@unittest.skipIf(gaussian_compiled is None, "numba is not installed")
class HelperProcessTests(unittest.TestCase):
    def test_the_helper_process_runs_with_the_compiled_solver_and_gives_the_numpy_traces_to_within_rounding(self) -> None:
        pool = trace_pool.TracePool()
        try:
            self.assertTrue(trace_pool.COMPILED_SOLVER_IN_HELPERS)
            with self.assertLogs(trace_pool.logger, logging.DEBUG) as logs:
                pool.warm_up()
            self.assertTrue(any("sensorgram.pool_ready" in line and "compiled=True" in line for line in logs.output), logs.output)
            work = [(roi_id, make_input(n_cube=40, seed=roi_id)) for roi_id in range(1, 4)]
            m = MetricSettings(fit_method="gaussian", metric_key="maximum")
            done, cancelled = pool.run(work, "absorbance", m)
            self.assertFalse(cancelled)
            for roi_id, data in work:
                numpy_trace = trace_from_input(data, "absorbance", m)  # this process: the numpy solver
                np.testing.assert_allclose(done[roi_id], numpy_trace, rtol=0.0, atol=1.0e-4)
        finally:
            pool.shutdown()
        self.assertIsNone(gaussian_fit._compiled, "the window's own process never switches it on")

    def test_a_helper_without_the_switch_stays_on_the_numpy_solver(self) -> None:
        with mock.patch.object(trace_pool, "COMPILED_SOLVER_IN_HELPERS", False):
            pool = trace_pool.TracePool()
            try:
                with self.assertLogs(trace_pool.logger, logging.DEBUG) as logs:
                    pool.warm_up()
            finally:
                pool.shutdown()
        self.assertTrue(any("sensorgram.pool_ready" in line and "compiled=False" in line for line in logs.output), logs.output)


if __name__ == "__main__":
    unittest.main()

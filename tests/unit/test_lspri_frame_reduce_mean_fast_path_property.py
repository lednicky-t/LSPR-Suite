"""Property test (Hypothesis) for the mean-only fast path of `frame_reduce.reduce_frame`: on **randomly generated** frames it must give, bit for bit,
what the general path gives.

Companion of `test_lspri_frame_reduce_mean_fast_path.py`, which pins hand-picked situations. Here Hypothesis draws the ROI layout (count, sizes,
positions up to and over the image edge, sample / reference roles), the affine, the ignore mask, the NaN pixels and the exclusion mode, so a
combination nobody thought of is tried too. When a draw fails, Hypothesis shrinks it to the smallest failing case and prints it.

Reproducible on purpose: `derandomize=True` makes every run draw the same examples (a CI failure can be re-run locally), and `database=None` keeps
Hypothesis from writing a `.hypothesis/` folder. To search more widely once, raise `max_examples` by hand. No Qt, no files.
"""

from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError as exc:  # Hypothesis is a dev dependency (requirements-dev.txt)
    raise unittest.SkipTest(f"hypothesis is not installed: {exc}")

try:
    from lspr_imaging_app.analysis import frame_reduce as fr
    from lspr_imaging_app.domain.roi_model import AreaRoi
    from lspr_imaging_app.domain.roi_shapes import Border, Circle
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

HEIGHT, WIDTH = 90, 130
BORDER = Border(3.0, 3.0)

# The strategies below only describe *what* to draw; the arrays are built from a drawn seed so that a failing case prints as a few numbers.
_roi = st.tuples(
    st.floats(0.0, float(WIDTH)),  # centre x: anywhere, including on or past the edge
    st.floats(0.0, float(HEIGHT)),  # centre y
    st.floats(3.0, 30.0),  # diameter: tens of pixels (gathered) up to hundreds (taken block by block)
    st.sampled_from(("sample", "sample", "sample", "reference")),
)
_affine = st.tuples(*[st.floats(-0.01, 0.01)] * 4 + [st.floats(-3.0, 3.0)] * 2)  # a small chromatic-like shift, scale and shear


def _build(rois, affine, seed, nan_fraction, ignore_fraction, ignore_shape_ok, dtype, exclusion):
    rng = np.random.default_rng(seed)
    image = rng.normal(1000.0, 60.0, (HEIGHT, WIDTH)).astype(dtype)
    image[rng.random((HEIGHT, WIDTH)) < nan_fraction] = np.nan
    ignore = None
    if ignore_fraction > 0.0:
        shape = (HEIGHT, WIDTH) if ignore_shape_ok else (7, 9)  # a mask of another shape is ignored by both paths
        ignore = rng.random(shape) < ignore_fraction
    rois = [AreaRoi(k + 1, x, y, Circle(d), role=role) for k, (x, y, d, role) in enumerate(rois)]
    m = np.array([[1.0 + affine[0], affine[1], affine[4]], [affine[2], 1.0 + affine[3], affine[5]]])
    rs = fr.build_roi_set(rois, BORDER)
    layout = fr.build_layout(rs, m, image.shape, exclusion)
    general = fr.reduce_frame(rs, image, ignore, m, ("mean",), exclusion_mode=exclusion, layout=layout)
    fast = fr.reduce_frame(rs, None, ignore, m, ("mean",), exclusion_mode=exclusion, layout=layout, layout_values=image.reshape(-1)[layout.needed_flat])
    return general, fast


class MeanFastPathPropertyTests(unittest.TestCase):
    @settings(max_examples=150, deadline=None, derandomize=True, database=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        rois=st.lists(_roi, min_size=1, max_size=12),
        affine=_affine,
        seed=st.integers(0, 2**32 - 1),
        nan_fraction=st.sampled_from((0.0, 0.0, 0.01, 0.2, 0.9)),
        ignore_fraction=st.sampled_from((0.0, 0.0, 0.05, 0.5, 1.0)),
        ignore_shape_ok=st.booleans(),
        dtype=st.sampled_from((np.float32, np.float64)),
        exclusion=st.sampled_from((fr.EXCLUDE_ALL_SAMPLE_ROIS, "none")),
    )
    def test_fast_path_equals_general_path_bit_for_bit(self, rois, affine, seed, nan_fraction, ignore_fraction, ignore_shape_ok, dtype, exclusion):
        general, fast = _build(rois, affine, seed, nan_fraction, ignore_fraction, ignore_shape_ok, dtype, exclusion)
        self.assertEqual(general.methods, fast.methods)
        pairs = {"mean": (general.values["mean"], fast.values["mean"]), "std": (general.std, fast.std), "n_valid": (general.n_valid, fast.n_valid),
                 "n_nominal": (general.n_nominal, fast.n_nominal), "n_masked": (general.n_masked, fast.n_masked)}
        for name, (a, b) in pairs.items():
            self.assertEqual(a.dtype, b.dtype, name)
            self.assertEqual(a.shape, b.shape, name)
            self.assertEqual(a.tobytes(), b.tobytes(), f"{name} differs")  # bytes, not allclose: the claim is that nothing moved


if __name__ == "__main__":
    unittest.main()

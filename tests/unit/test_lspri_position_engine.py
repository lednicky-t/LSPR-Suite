"""The position engine (`image_tools/position`) on synthetic frames with a known shift and rotation: a spot array with texture, noise, an illumination
slope fixed to the camera, and the disturbances it must cope with (a bubble, dirt on the camera, blur, a large jump, an unusable frame)."""

from __future__ import annotations

import sys
import unittest
from itertools import combinations

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.image_tools.position import engine, rigid
    from lspr_imaging_app.image_tools.position.rigid import fit_rigid, rigid_matrix
    from lspr_imaging_app.progress import Cancelled
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

H, W = 480, 640
PAD = 80  # the scene is larger than the image, so that moved frames have real content at the edges


def _scene() -> np.ndarray:
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0 : H + 2 * PAD, 0 : W + 2 * PAD]
    scene = np.full(xx.shape, 600.0)
    for cy in range(20, H + 2 * PAD, 45):
        for cx in range(20, W + 2 * PAD, 50):
            scene[(xx - cx - rng.uniform(-3, 3)) ** 2 + (yy - cy - rng.uniform(-3, 3)) ** 2 < rng.uniform(8, 12) ** 2] = 350.0
    texture = cv2.GaussianBlur(rng.normal(0, 1, xx.shape).astype(np.float32), (0, 0), 3)
    return cv2.GaussianBlur((scene + 20 * texture / texture.std()).astype(np.float32), (0, 0), 1.2)


SCENE = _scene()


def frame(dx: float = 0.0, dy: float = 0.0, angle: float = 0.0, *, seed: int = 0, blur: float = 0.0, gain: float = 1.0,
          noise: float = 1.0) -> np.ndarray:
    """The sample moved by (dx, dy) px at the image centre and turned by `angle` rad; camera-fixed illumination slope and noise on top."""
    matrix = rigid_matrix((dx, dy), angle, ((W - 1) / 2, (H - 1) / 2))  # image coordinates, reference -> frame
    # Quintic spline resampling (scipy): OpenCV's warpAffine misplaces content by up to some hundredths of a pixel, as large as what is tested.
    back = np.linalg.inv(np.vstack((matrix, (0.0, 0.0, 1.0))))[:2]  # frame -> reference, (x, y)
    rows_columns = back[::-1][:, [1, 0]]
    offset = back[::-1, 2] + PAD + rows_columns @ np.zeros(2)
    moved = ndimage.affine_transform(SCENE.astype(np.float64), rows_columns, offset=offset, output_shape=(H, W), order=5, mode="reflect")
    if blur:
        moved = cv2.GaussianBlur(moved, (0, 0), blur)
    slope = 1.0 + 0.2 * (np.arange(W) / W - 0.5)
    out = moved * slope * gain
    rng = np.random.default_rng(1000 + seed)
    return (out + noise * rng.normal(0, 1, out.shape) * np.sqrt(np.maximum(out, 0) / 4)).astype(np.float32)


class MeasureFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = frame()
        cls.tiles = engine.select_tiles([cls.base])
        cls.reference = engine.prepare_reference(cls.base, cls.tiles)

    def measure(self, image: np.ndarray, reads: list | None = None) -> engine.FramePosition:
        def read(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
            self.assertTrue(0 <= y0 < y1 <= H and 0 <= x0 < x1 <= W)
            if reads is not None:
                reads.append((y1 - y0) * (x1 - x0))
            return image[y0:y1, x0:x1]

        return engine.measure_frame(self.reference, read)

    def test_patches_are_spread_over_the_image(self) -> None:
        self.assertEqual(len(self.tiles), 12)
        xs, ys = np.array([t.centre for t in self.tiles]).T
        self.assertGreater(np.ptp(xs), 0.6 * W)
        self.assertGreater(np.ptp(ys), 0.5 * H)

    def test_a_subpixel_shift_is_measured_and_only_the_patches_are_read(self) -> None:
        for dx, dy in ((0.0, 0.0), (0.1, -0.05), (0.25, 0.6), (-0.75, 0.5), (3.3, -2.6), (9.4, 7.7)):
            reads: list[int] = []
            found = self.measure(frame(dx, dy, seed=1), reads)
            np.testing.assert_allclose(found.shift, (dx, dy), atol=0.03, err_msg=f"{dx}, {dy}")
            self.assertEqual(found.flags, ())
            self.assertFalse(found.searched)
            self.assertEqual(len(reads), len(self.tiles))

    def test_a_rotation_is_measured_with_the_shift(self) -> None:
        found = self.measure(frame(0.4, -0.3, 0.004, seed=2))  # 0.004 rad moves a corner by 1.6 px
        np.testing.assert_allclose(found.shift, (0.4, -0.3), atol=0.03)
        self.assertAlmostEqual(found.angle_rad, 0.004, delta=0.0002)
        self.assertAlmostEqual(found.scale, 1.0, delta=0.001)
        self.assertGreaterEqual(found.n_used, 10)

    def test_patches_that_a_rotation_carries_far_are_looked_for_again(self) -> None:
        found = self.measure(frame(12.0, 6.0, 0.008, seed=10))  # the corners move 2.5 px more or less than the centre
        np.testing.assert_allclose(found.shift, (12.0, 6.0), atol=0.05)
        self.assertAlmostEqual(found.angle_rad, 0.008, delta=0.0003)
        self.assertEqual(found.flags, ())

    def test_a_brightness_change_is_not_position(self) -> None:
        found = self.measure(frame(seed=3, gain=0.6))
        np.testing.assert_allclose(found.shift, (0.0, 0.0), atol=0.03)
        self.assertGreater(found.correlation, 0.9)

    def test_a_large_jump_is_found_by_searching_the_whole_plane(self) -> None:
        found = self.measure(frame(46.3, -31.6, seed=4))
        np.testing.assert_allclose(found.shift, (46.3, -31.6), atol=0.05)
        self.assertTrue(found.searched)

    def test_something_appearing_in_part_of_the_image_is_left_out(self) -> None:
        image = frame(0.3, 0.4, seed=5)
        cv2.circle(image, (110, 100), 90, 900.0, -1)  # a bubble over the top left
        found = self.measure(image)
        np.testing.assert_allclose(found.shift, (0.3, 0.4), atol=0.04)
        self.assertLess(found.n_used, len(self.tiles))

    def test_dirt_that_stays_with_the_camera_does_not_hold_the_measurement_back(self) -> None:
        def dirty(image: np.ndarray, tile: engine.Tile) -> np.ndarray:
            out = image.copy()
            rng = np.random.default_rng(21)
            for _ in range(25):  # strong specks over one patch, at the same camera pixels in every frame
                cv2.circle(out, (int(tile.x + rng.uniform(5, tile.size - 5)), int(tile.y + rng.uniform(5, tile.size - 5))), 4, 40.0, -1)
            return out

        tile = self.tiles[5]
        reference = engine.prepare_reference(dirty(self.base, tile), self.tiles)
        image = dirty(frame(1.4, -0.9, seed=9), tile)
        found = engine.measure_frame(reference, lambda y0, y1, x0, x1: image[y0:y1, x0:x1])
        np.testing.assert_allclose(found.shift, (1.4, -0.9), atol=0.03)
        self.assertFalse(found.tile_used[5])

    def test_blur_lowers_the_sharpness(self) -> None:
        sharp = self.measure(frame(0.2, 0.2, seed=6))
        blurred = self.measure(frame(0.2, 0.2, seed=6, blur=1.5))
        self.assertLess(blurred.sharpness, 0.85 * sharp.sharpness)
        np.testing.assert_allclose(blurred.shift, (0.2, 0.2), atol=0.06)

    def test_a_frame_without_the_sample_is_reported_not_guessed(self) -> None:
        noise = np.random.default_rng(7).normal(500, 40, (H, W)).astype(np.float32)
        found = self.measure(noise)
        self.assertEqual(found.flags, (engine.NOT_MEASURED,))
        self.assertTrue(np.isnan(found.shift).all())

    def test_the_planes_handed_in_are_not_changed(self) -> None:
        base, moved = self.base.copy(), frame(20.0, 0.0, seed=8)  # a jump, so that the whole-plane search runs too
        kept = moved.copy()
        self.measure(moved)
        engine.prepare_reference(self.base, self.tiles)
        np.testing.assert_array_equal(moved, kept)
        np.testing.assert_array_equal(self.base, base)


def _one_hypothesis_at_a_time(p: np.ndarray, q: np.ndarray, o: np.ndarray, tolerance: float) -> np.ndarray:
    """The choice of agreeing tiles written out plainly, one hypothesis after the other: what `fit_rigid` does with arrays."""
    hypotheses = [(0.0, q[i] - p[i]) for i in range(len(p))]
    for i, j in combinations(range(len(p)), 2):
        a, b = p[[i, j]] - p[[i, j]].mean(axis=0), q[[i, j]] - q[[i, j]].mean(axis=0)
        angle = float(np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b)))
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        hypotheses.append((angle, q[[i, j]].mean(axis=0) - o - turn @ (p[[i, j]].mean(axis=0) - o)))
    best, used = None, None
    for angle, shift in hypotheses:
        matrix = rigid_matrix((shift[0], shift[1]), angle, (o[0], o[1]))
        far = np.hypot(*(p @ matrix[:, :2].T + matrix[:, 2] - q).T)
        inside = far <= tolerance
        key = (int(inside.sum()), -float(np.sum(np.minimum(far, tolerance) ** 2)))
        if best is None or key > best:
            best, used = key, inside
    return used


class RigidFitTests(unittest.TestCase):
    def test_the_array_form_chooses_the_same_tiles_as_one_hypothesis_at_a_time(self) -> None:
        rng = np.random.default_rng(31)
        centre = np.array((719.5, 539.5))
        for case in range(300):
            n = int(rng.integers(1, 14))
            centres = rng.uniform((50, 50), (1390, 1030), (n, 2))
            truth = rigid_matrix(tuple(rng.uniform(-5, 5, 2)), float(rng.uniform(-0.005, 0.005)), tuple(centre))
            shifts = centres @ truth[:, :2].T + truth[:, 2] - centres + rng.normal(0, rng.choice((0.01, 0.08, 0.3)), (n, 2))
            wild = rng.random(n) < 0.25
            shifts[wild] = rng.uniform(-30, 30, (int(wild.sum()), 2))
            expected = _one_hypothesis_at_a_time(centres, centres + shifts, centre, 0.15)
            if not expected.any():
                continue
            np.testing.assert_array_equal(rigid._most_agreed(centres, centres + shifts, centre, 0.15), expected, err_msg=f"case {case}, {n} tiles")

    def test_one_tile_and_two_tiles_at_the_same_place(self) -> None:
        one = fit_rigid(np.array([(100.0, 100.0)]), np.array([(1.5, -2.0)]), (400.0, 200.0), 0.15)
        np.testing.assert_allclose(one.shift, (1.5, -2.0))
        self.assertEqual(one.angle_rad, 0.0)
        twice = fit_rigid(np.array([(100.0, 100.0)] * 2), np.array([(0.5, 0.5)] * 2), (400.0, 200.0), 0.15)
        np.testing.assert_allclose(twice.shift, (0.5, 0.5))
        self.assertEqual(twice.angle_rad, 0.0)

    def test_tiles_that_do_not_move_with_the_others_are_left_out(self) -> None:
        centres = np.array([(x, y) for y in (100.0, 300.0) for x in (100.0, 300.0, 500.0, 700.0)])
        truth = rigid_matrix((2.0, -1.0), 0.003, (400.0, 200.0))
        shifts = centres @ truth[:, :2].T + truth[:, 2] - centres
        shifts[1] = (0.0, 0.0)  # fixed to the camera
        shifts[6] += (4.0, 4.0)  # something else
        fit = fit_rigid(centres, shifts, (400.0, 200.0), 0.15)
        self.assertEqual(list(np.flatnonzero(~fit.used)), [1, 6])
        np.testing.assert_allclose(fit.shift, (2.0, -1.0), atol=1e-9)
        self.assertAlmostEqual(fit.angle_rad, 0.003, delta=1e-9)


class MeasureRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.wavelengths = (550.0, 620.0)
        cls.cubes = tuple(range(8))
        cls.truth = {c: (0.1 * c, -0.05 * c) for c in cls.cubes}
        cls.truth[5] = (6.2, 3.1)  # one cube knocked
        cls.planes = {}
        for c in cls.cubes:
            for k, w in enumerate(cls.wavelengths):
                offset = (1.7 * k, 0.9 * k)  # the chromatic offset, the same in every cube
                blur = 1.8 if (c, w) == (3, 620.0) else 0.0
                cls.planes[(c, w)] = frame(cls.truth[c][0] + offset[0], cls.truth[c][1] + offset[1], seed=50 + 10 * c + k,
                                           gain=1.0 - 0.3 * k, blur=blur)
        cls.run_result = engine.measure_run(list(cls.planes), lambda c, w: cls.planes[(c, w)], 0)

    def test_every_frame_is_measured_against_its_own_wavelength(self) -> None:
        self.assertEqual(len(self.run_result.records), 16)
        for record in self.run_result.records:
            np.testing.assert_allclose(record.position.shift, self.truth[record.cube_index], atol=0.06,
                                       err_msg=f"cube {record.cube_index} at {record.wavelength_nm}")

    def test_only_the_blurred_frame_is_flagged(self) -> None:
        flagged = {(r.cube_index, r.wavelength_nm): r.position.flags for r in self.run_result.records if r.position.flags}
        self.assertEqual(list(flagged), [(3, 620.0)])
        self.assertIn(engine.BLURRED, flagged[(3, 620.0)])

    def test_the_order_of_the_frames_does_not_matter(self) -> None:
        again = engine.measure_run(list(self.planes)[::-1], lambda c, w: self.planes[(c, w)], 0)
        for a, b in zip(self.run_result.records, again.records):
            np.testing.assert_array_equal(a.position.matrix, b.position.matrix)

    def test_progress_and_cancel(self) -> None:
        seen: list[float] = []
        with self.assertRaises(Cancelled):
            engine.measure_run(list(self.planes), lambda c, w: self.planes[(c, w)], 0, progress=lambda f, _m: seen.append(f),
                               cancelled=lambda: len(seen) > 4)
        self.assertEqual(seen, sorted(seen))

    def test_a_missing_reference_cube_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            engine.measure_run(list(self.planes), lambda c, w: self.planes[(c, w)], 99)


if __name__ == "__main__":
    unittest.main()

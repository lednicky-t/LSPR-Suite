"""Chosen parts of another session merged into this one (`storage/session_parts.py`). Pure logic, no Qt.

What is worth pinning: an imported ROI placed "on the same camera pixels" sits on the same feature of the rendered image under the
other geometry (not only by algebra); "by numbers" keeps the numbers; a new geometry moves what this session keeps (or not, by
choice); Add never renumbers an existing ROI and skips ROIs that lie on one; parts tied to another dataset's cubes are refused;
masks come from the first masked cube, left-out ones are named; the inputs are never changed.
Design: apps/LSPRi/eva/docs/session_parts_import_design_2026-12-22.md.
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace

import numpy as np

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.domain.roi_model import AreaRoi, AreaRoiGroup, RoiGeometry, RoiTimeline
    from lspr_imaging_app.domain.roi_shapes import Circle
    from lspr_imaging_app.image_tools.chromatic.model import ChromaticSettings, ChromaticTransformModel
    from lspr_imaging_app.image_tools.chromatic.model_table import ModelTable
    from lspr_imaging_app.image_tools.geometry.model import CropDefinition, GeometrySettings
    from lspr_imaging_app.image_tools.geometry.transform import apply_spatial_preprocessing
    from lspr_imaging_app.image_tools.mask.model import MaskChange
    from lspr_imaging_app.storage import session_parts as sp
    from lspr_imaging_app.storage.session import SessionState
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

RAW = (300, 400)  # (height, width)
WAVELENGTHS = (500.0, 600.0, 700.0)
TARGET = sp.DatasetFacts(RAW, {0: WAVELENGTHS, 1: WAVELENGTHS, 2: WAVELENGTHS})
TILTED = GeometrySettings(image_tools_enabled=True, rotation_angle_deg=1.4, crop=CropDefinition(x=8, y=6, width=370, height=270, enabled=True))
STRAIGHT = GeometrySettings(image_tools_enabled=True)


def _roi(roi_id: int, x: float, y: float, **kwargs) -> AreaRoi:
    return AreaRoi(area_roi_id=roi_id, center_x=x, center_y=y, shape=Circle(10.0), **kwargs)


def _spot(x: float, y: float) -> np.ndarray:
    yy, xx = np.mgrid[0 : RAW[0], 0 : RAW[1]]
    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.0**2)).astype(np.float32)


def _centroid(image: np.ndarray) -> tuple[float, float]:
    """The spot's centre, sub-pixel: intensity-weighted over a small box round the brightest pixel."""
    finite = np.nan_to_num(image, nan=0.0)
    y, x = np.unravel_index(np.argmax(finite), finite.shape)
    box = finite[y - 5 : y + 6, x - 5 : x + 6]
    yy, xx = np.mgrid[y - 5 : y + 6, x - 5 : x + 6]
    return float((box * xx).sum() / box.sum()), float((box * yy).sum() / box.sum())


def _merge(current: SessionState, source: SessionState, parts, *, same_dataset: bool = True, source_facts=None, **choices):
    return sp.merge_parts(
        current, source, sp.ImportChoices(parts=frozenset(parts), **choices),
        same_dataset=same_dataset, source_facts=source_facts if source_facts is not None else TARGET, target=TARGET,
    )


class PlacementTests(unittest.TestCase):
    def test_an_imported_roi_sits_on_the_same_feature_of_the_rendered_image(self) -> None:
        raw = _spot(201.3, 148.7)
        source_spot = _centroid(apply_spatial_preprocessing(raw, TILTED))
        target_spot = _centroid(apply_spatial_preprocessing(raw, STRAIGHT))
        source = SessionState(geometry=TILTED, rois=(_roi(0, *source_spot),))
        merged = _merge(SessionState(geometry=STRAIGHT), source, {sp.Part.ROIS})
        roi = merged.state.rois[0]
        self.assertLess(np.hypot(roi.center_x - target_spot[0], roi.center_y - target_spot[1]), 0.3)
        self.assertGreater(np.hypot(source_spot[0] - target_spot[0], source_spot[1] - target_spot[1]), 3.0)  # the test means something

    def test_by_numbers_keeps_the_numbers(self) -> None:
        source = SessionState(geometry=TILTED, rois=(_roi(0, 120.0, 80.0),))
        merged = _merge(SessionState(geometry=STRAIGHT), source, {sp.Part.ROIS}, placement=sp.PLACE_BY_NUMBERS)
        self.assertEqual((merged.state.rois[0].center_x, merged.state.rois[0].center_y), (120.0, 80.0))

    def test_the_prompt_is_needed_only_when_the_geometries_differ(self) -> None:
        source = SessionState(geometry=TILTED)
        rois_only = sp.ImportChoices(parts=frozenset({sp.Part.ROIS}))
        with_geometry = sp.ImportChoices(parts=frozenset({sp.Part.ROIS, sp.Part.GEOMETRY}))
        self.assertTrue(sp.geometries_differ(source, SessionState(geometry=STRAIGHT), rois_only, RAW, RAW))
        self.assertFalse(sp.geometries_differ(source, SessionState(geometry=STRAIGHT), with_geometry, RAW, RAW))
        self.assertFalse(sp.geometries_differ(source, SessionState(geometry=TILTED), rois_only, RAW, RAW))

    def test_a_new_geometry_moves_this_sessions_rois_unless_told_not_to(self) -> None:
        raw = _spot(150.0, 120.0)
        spot_straight = _centroid(apply_spatial_preprocessing(raw, STRAIGHT))
        spot_tilted = _centroid(apply_spatial_preprocessing(raw, TILTED))
        current = SessionState(geometry=STRAIGHT, rois=(_roi(3, *spot_straight),))
        source = SessionState(geometry=TILTED)
        followed = _merge(current, source, {sp.Part.GEOMETRY})
        roi = followed.state.rois[0]
        self.assertLess(np.hypot(roi.center_x - spot_tilted[0], roi.center_y - spot_tilted[1]), 0.3)
        self.assertIn(sp.TOUCH_ROIS, followed.touched)
        kept = _merge(current, source, {sp.Part.GEOMETRY}, existing_rois_follow=False)
        self.assertEqual((kept.state.rois[0].center_x, kept.state.rois[0].center_y), spot_straight)
        self.assertEqual(current.rois[0].center_x, spot_straight[0])  # the input is untouched


class AddTests(unittest.TestCase):
    def test_add_keeps_every_existing_id_skips_rois_on_existing_ones_and_follows_links_and_groups(self) -> None:
        current = SessionState(rois=(_roi(0, 50.0, 50.0), _roi(1, 100.0, 50.0)),
                               groups=(AreaRoiGroup(group_id="group_1", name="Spots", area_roi_ids=[0, 1]),))
        source = SessionState(
            rois=(
                _roi(0, 52.0, 51.0),  # on the existing ROI 0: skipped
                _roi(1, 200.0, 100.0, role="reference"),
                _roi(2, 240.0, 100.0, reference_roi_ids=(1,)),
                _roi(3, 280.0, 100.0, reference_roi_ids=(0,)),  # its reference is skipped: the link goes
            ),
            groups=(AreaRoiGroup(group_id="group_1", name="Spots", area_roi_ids=[0, 1, 2, 3]),),
        )
        merged = _merge(current, source, {sp.Part.ROIS}, rois_mode=sp.ADD)
        rois = {roi.area_roi_id: roi for roi in merged.state.rois}
        self.assertEqual(sorted(rois), [0, 1, 2, 3, 4])
        self.assertEqual((rois[0].center_x, rois[1].center_x), (50.0, 100.0))
        self.assertEqual(rois[3].reference_roi_ids, (2,))  # source 2 -> 3, linked to source 1 -> 2
        self.assertEqual(rois[4].reference_roi_ids, ())
        self.assertEqual(merged.report.rois_skipped_on_existing, 1)
        self.assertEqual(merged.report.links_dropped, 1)
        added_group = merged.state.groups[1]
        self.assertEqual((added_group.name, added_group.area_roi_ids), ("Spots (imported)", [2, 3, 4]))
        self.assertNotEqual(added_group.group_id, "group_1")
        self.assertNotIn(sp.TOUCH_SELECTION, merged.touched)  # Add keeps the selection

    def test_replace_takes_the_source_ids_and_clears_the_selection(self) -> None:
        current = SessionState(rois=(_roi(0, 50.0, 50.0),), selected_roi_ids=(0,))
        merged = _merge(current, SessionState(rois=(_roi(7, 1.0, 2.0),)), {sp.Part.ROIS})
        self.assertEqual([roi.area_roi_id for roi in merged.state.rois], [7])
        self.assertEqual(merged.state.selected_roi_ids, ())


class RoiDetailTests(unittest.TestCase):
    def test_nudges_at_images_this_dataset_lacks_are_left_out_and_counted(self) -> None:
        roi = _roi(0, 10.0, 10.0, per_wavelength={(0, 500.0): (11.0, 10.0), (0, 650.0): (12.0, 10.0)})
        merged = _merge(SessionState(), SessionState(rois=(roi,)), {sp.Part.ROIS, sp.Part.ROI_NUDGES}, same_dataset=False)
        self.assertEqual(merged.state.rois[0].per_wavelength, {(0, 500.0): (11.0, 10.0)})
        self.assertEqual(merged.report.nudges_dropped, 1)
        without = _merge(SessionState(), SessionState(rois=(roi,)), {sp.Part.ROIS})
        self.assertIsNone(without.state.rois[0].per_wavelength)

    def test_without_per_cube_moves_a_roi_keeps_its_first_cube_geometry(self) -> None:
        moved_at_start = RoiGeometry(30.0, 40.0, Circle(12.0), None)
        timeline = RoiTimeline().with_change(0, "persistent", moved_at_start).with_change(2, "persistent", RoiGeometry(90.0, 90.0, Circle(12.0), None))
        source = SessionState(rois=(_roi(0, 10.0, 10.0, timeline=timeline),))
        merged = _merge(SessionState(), source, {sp.Part.ROIS}, same_dataset=False)
        roi = merged.state.rois[0]
        self.assertEqual((roi.center_x, roi.center_y, roi.timeline), (30.0, 40.0, None))
        kept = _merge(SessionState(), source, {sp.Part.ROIS, sp.Part.ROI_TIMELINE})
        self.assertEqual(kept.state.rois[0].timeline, timeline)


class AvailabilityTests(unittest.TestCase):
    def test_parts_tied_to_the_source_dataset_are_refused_for_another_dataset(self) -> None:
        source = SessionState(rois=(_roi(0, 1.0, 1.0),), position_correction={"enabled": True, "table": {}})
        other = sp.part_availability(source, False, None, TARGET)
        same = sp.part_availability(source, True, None, TARGET)
        for part in sp.SAME_DATASET_ONLY:
            self.assertTrue(other[part], part)
        self.assertEqual(same[sp.Part.POSITION_CORRECTION], "")
        self.assertTrue(other[sp.Part.MASK])  # nothing to import: said why
        merged = _merge(SessionState(), replace(source, frame_roles=source.frame_roles), {sp.Part.POSITION_CORRECTION}, same_dataset=False)
        self.assertNotIn(sp.TOUCH_CORRECTIONS, merged.touched)


class ChromaticTests(unittest.TestCase):
    def _models(self) -> ModelTable:
        shifted = ChromaticTransformModel(spectral_cube_index=0, wavelength_nm=500.0, affine_matrix=[[1.0, 0.0, 1.5], [0.0, 1.0, -0.5]],
                                          global_shift_x_px=1.5, global_shift_y_px=-0.5)
        return ModelTable.from_fit({500.0: [0, 1, 2, 3, 4], 900.0: [0, 1]}, lambda wl, cube: replace(shifted, wavelength_nm=wl, spectral_cube_index=cube))

    def test_another_datasets_fits_are_spread_over_this_datasets_cubes(self) -> None:
        source = SessionState(chromatic_settings=ChromaticSettings(chromatic_correction_enabled=True), chromatic_models=self._models())
        merged = _merge(SessionState(), source, {sp.Part.CHROMATIC}, same_dataset=False)
        models = merged.state.chromatic_models
        self.assertEqual(models.model_at(2, 500.0).affine_matrix, [[1.0, 0.0, 1.5], [0.0, 1.0, -0.5]])
        self.assertIsNone(models.model_at(3, 500.0))  # this dataset has cubes 0..2 only
        self.assertIsNone(models.model_at(0, 600.0))  # no fit there: named in the report
        self.assertTrue(any("600" in note for note in merged.report.notes))

    def test_a_kept_fit_follows_a_new_geometry_as_the_image_tools_tab_does(self) -> None:
        current = SessionState(geometry=STRAIGHT, chromatic_models=self._models())
        merged = _merge(current, SessionState(geometry=TILTED), {sp.Part.GEOMETRY})
        self.assertIn(sp.TOUCH_CHROMATIC, merged.touched)
        before = np.array(current.chromatic_models.model_at(0, 500.0).affine_matrix)
        after = np.array(merged.state.chromatic_models.model_at(0, 500.0).affine_matrix)
        self.assertFalse(np.allclose(before, after))
        self.assertTrue(np.allclose(np.linalg.det(before[:, :2]), np.linalg.det(after[:, :2])))  # the same physical map, other coordinates


class MaskTests(unittest.TestCase):
    def _change(self, cube, wavelength, scope="persistent", *, box=(10, 20), shape=RAW, whole_cube=False) -> MaskChange:
        plane = np.zeros(shape, dtype=bool)
        plane[box[0] : box[0] + 5, box[1] : box[1] + 5] = True
        return MaskChange((cube, wavelength), scope, plane, whole_cube=whole_cube)

    def test_the_first_masked_cube_goes_to_this_datasets_first_cube_and_missing_wavelengths_are_named(self) -> None:
        source = SessionState(mask_changes=(
            self._change(3, 600.0), self._change(3, 650.0), self._change(3, 700.0, "individual"), self._change(5, 500.0),
        ))
        current = SessionState(mask_changes=(self._change(0, 500.0), self._change(1, 500.0)))
        merged = _merge(current, source, {sp.Part.MASK}, same_dataset=False)
        frames = sorted((c.frame, c.scope) for c in merged.state.mask_changes)
        self.assertEqual(frames, [((0, 600.0), "persistent"), ((1, 500.0), "persistent")])
        self.assertEqual(merged.report.masks_left_out, 1)
        self.assertTrue(any("650 nm" in note for note in merged.report.notes))
        with_individual = _merge(current, source, {sp.Part.MASK}, same_dataset=False, include_individual_masks=True)
        self.assertIn(((0, 700.0), "individual"), [(c.frame, c.scope) for c in with_individual.state.mask_changes])

    def test_a_smaller_source_image_is_padded(self) -> None:
        source = SessionState(mask_changes=(self._change(0, 500.0, shape=(200, 300)),))
        merged = _merge(SessionState(), source, {sp.Part.MASK}, same_dataset=False)
        change = merged.state.mask_changes[0]
        self.assertEqual(tuple(change.shape), RAW)
        self.assertEqual(int(change.mask.sum()), 25)

    def test_one_mask_goes_to_the_nearest_wavelength_from_the_start_of_the_cube(self) -> None:
        source = SessionState(mask_changes=(self._change(0, 520.0), self._change(0, 690.0, box=(50, 50))))
        merged = _merge(SessionState(), source, {sp.Part.MASK}, same_dataset=False, mask_source=sp.MASK_ONE, one_mask_key=(0, 690.0))
        (change,) = merged.state.mask_changes
        self.assertEqual((change.frame, change.whole_cube), ((0, 700.0), True))
        self.assertTrue(change.mask[52, 52])
        self.assertTrue(any("700 nm" in note for note in merged.report.notes))

    def test_add_ors_the_mask_into_every_change_from_the_first_cube_on(self) -> None:
        source = SessionState(mask_changes=(self._change(0, 500.0, box=(100, 100)),))
        current = SessionState(mask_changes=(self._change(0, 600.0), self._change(2, 500.0, "individual")))
        merged = _merge(current, source, {sp.Part.MASK}, same_dataset=False, mask_source=sp.MASK_ONE, mask_mode=sp.ADD,
                        one_mask_key=(0, 500.0))
        self.assertEqual(merged.state.mask_changes, current.mask_changes)  # the OR is the wiring's (it needs the warp)
        self.assertIsNotNone(merged.mask_add)
        added = sp.add_mask(current.mask_changes, merged.mask_add, 0, lambda plane, a, b: plane)
        by_frame = {(c.frame, c.scope, c.whole_cube): c for c in added}
        for change in by_frame.values():
            self.assertTrue(change.mask[102, 102])  # the imported pixels everywhere
        self.assertTrue(by_frame[((0, 600.0), "persistent", False)].mask[12, 22])  # its own pixels kept
        self.assertIn(((0, 500.0), "persistent", True), by_frame)  # the start of the cube had no mask: the imported one holds there


class GeometryTests(unittest.TestCase):
    def test_a_crop_past_a_smaller_image_is_cut_to_it(self) -> None:
        big_crop = GeometrySettings(image_tools_enabled=True, crop=CropDefinition(x=100, y=50, width=400, height=200, enabled=True))
        merged = _merge(SessionState(), SessionState(geometry=big_crop), {sp.Part.GEOMETRY}, same_dataset=False)
        crop = merged.state.geometry.crop
        self.assertEqual((crop.x, crop.y, crop.width, crop.height), (100, 50, 300, 200))
        self.assertTrue(merged.report.notes)


if __name__ == "__main__":
    unittest.main()

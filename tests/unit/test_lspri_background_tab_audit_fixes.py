"""Background tab audit fixes (2026-12-16, `apps/LSPRi/eva/docs/background_tab_audit_2026-12-16.md`).

B1 "Exclude mask" works without `ignore_marked_pixels`; B2 reference ROIs stay in the estimate; B3 the scan recipe ignores the
Background fields while removal is off; B4 a run of Sigma steps is one undo step; P1/S1 the dilatation grows an exact disk, the ROI
part once; S4 a stored binning that is not an option is shown and used as one.
"""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import asdict, replace

import numpy as np
from scipy import ndimage

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis.provenance import background_exclusion_digest
    from lspr_imaging_app.analysis.scan_fingerprint import BACKGROUND_METHOD_VERSION, BACKGROUND_OFF_RECIPE, background_recipe
    from lspr_imaging_app.domain.roi_model import AreaRoi, AreaRoiDetectionSettings
    from lspr_imaging_app.domain.roi_shapes import Circle, Rectangle
    from lspr_imaging_app.image_tools.background.estimate import (
        RoiExclusion,
        flatten_background,
        grow_exclusion,
        grown_roi_exclusion,
        roi_exclusion_mask,
    )
    from lspr_imaging_app.image_tools.background.model import BackgroundSettings
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

_SHAPE = (240, 320)


def _lamp() -> np.ndarray:
    yy, xx = np.mgrid[: _SHAPE[0], : _SHAPE[1]].astype(np.float32)
    return (3000.0 * (1.0 + 0.3 * xx / _SHAPE[1] + 0.2 * yy / _SHAPE[0])).astype(np.float32)


class TestExcludeMask(unittest.TestCase):
    """B1: the ignore mask is kept out of the estimate whenever it is passed, whatever `ignore_marked_pixels` says."""

    def test_the_mask_is_excluded_with_the_apps_own_detection_settings(self) -> None:
        image = _lamp()
        image[90:150, 120:200] = 60000.0  # a bright patch the user masked
        mask = np.zeros(_SHAPE, dtype=bool)
        mask[85:155, 115:205] = True
        detection = AreaRoiDetectionSettings()  # what `RoiToolbox` holds: ignore_marked_pixels False
        self.assertFalse(detection.ignore_marked_pixels)
        kept = flatten_background(image, sigma_px=16.0, binning=2, mask_settings=detection, external_mask=mask)
        ignored = flatten_background(image, sigma_px=16.0, binning=2, mask_settings=detection)
        lamp_only = flatten_background(_lamp(), sigma_px=16.0, binning=2, mask_settings=detection, external_mask=mask)
        # Beside the patch the substrate flattens as if the patch were not there; without the mask it is dragged far down.
        self.assertLess(abs(kept[120, 220] - lamp_only[120, 220]) / lamp_only[120, 220], 0.01)
        self.assertLess(ignored[120, 220], 0.7 * lamp_only[120, 220])

    def test_a_mask_of_another_size_is_no_mask(self) -> None:
        image = _lamp()
        wrong = np.ones((10, 10), dtype=bool)
        np.testing.assert_array_equal(
            flatten_background(image, sigma_px=16.0, binning=2, external_mask=wrong),
            flatten_background(image, sigma_px=16.0, binning=2),
        )


class TestReferenceRoisStayIn(unittest.TestCase):
    """B2: only sample ROIs are cut out of the estimate."""

    def setUp(self) -> None:
        self.sample = AreaRoi(1, 80.0, 120.0, Circle(16.0))
        self.reference = AreaRoi(2, 220.0, 120.0, Rectangle(80.0, 80.0), role="reference")

    def test_the_mask_leaves_reference_rois_out(self) -> None:
        both = roi_exclusion_mask(_SHAPE, [self.sample, self.reference])
        np.testing.assert_array_equal(both, roi_exclusion_mask(_SHAPE, [self.sample]))
        self.assertFalse(both[120, 220])
        self.assertTrue(both[120, 80])

    def test_the_provenance_digest_ignores_reference_rois(self) -> None:
        settings = BackgroundSettings(flatten_background_enabled=True)
        moved = replace(self.reference, center_x=200.0)
        self.assertEqual(
            background_exclusion_digest([self.sample, self.reference], settings, None),
            background_exclusion_digest([self.sample, moved], settings, None),
        )
        self.assertNotIn("ignore_marked_pixels", background_exclusion_digest(
            [self.sample], replace(settings, flatten_background_exclude_mask=True), AreaRoiDetectionSettings(ignore_marked_pixels=True),
        ))


class TestDilatation(unittest.TestCase):
    """S1 / P1: an exact disk; the ROI part grown once gives the same image as growing everything per frame."""

    def test_the_grown_zone_is_the_exact_euclidean_disk(self) -> None:
        rng = np.random.default_rng(3)
        mask = rng.random(_SHAPE) > 0.995
        mask[:, :12] = True
        for n in (1, 3, 8, 25):
            expected = ndimage.distance_transform_edt(~mask) <= n
            np.testing.assert_array_equal(grow_exclusion(mask, n), expected, err_msg=f"n={n}")
        one = np.zeros((61, 61), dtype=bool)
        one[30, 30] = True
        grown = grow_exclusion(one, 20)
        self.assertTrue(grown[30 + 14, 30 + 14])  # 19.8 px along the diagonal: inside a 20 px disk (the old diamond stopped at 14.1 px)
        self.assertFalse(grown[30 + 15, 30 + 15])  # 21.2 px: outside

    def test_nothing_to_grow_returns_the_mask_itself(self) -> None:
        mask = np.zeros(_SHAPE, dtype=bool)
        self.assertIs(grow_exclusion(mask, 10), mask)
        mask[3, 3] = True
        self.assertIs(grow_exclusion(mask, 0), mask)

    def test_the_cached_roi_part_gives_the_same_image(self) -> None:
        image = _lamp()
        image[:20, :] = np.nan  # rotation corners: the per-frame part
        mask = np.zeros(_SHAPE, dtype=bool)
        mask[150:170, 30:60] = True
        rois = [AreaRoi(1, 100.0, 100.0, Circle(14.0)), AreaRoi(2, 250.0, 60.0, Circle(10.0)),
                AreaRoi(3, 250.0, 180.0, Rectangle(60.0, 40.0), role="reference")]
        for dilation in (0, 4, 17):
            kwargs = dict(sigma_px=16.0, binning=2, external_mask=mask, exclusion_dilation_px=dilation)
            np.testing.assert_array_equal(
                flatten_background(image, roi_exclusion=grown_roi_exclusion(_SHAPE, rois, dilation), **kwargs),
                flatten_background(image, rois=rois, **kwargs),
                err_msg=f"dilation={dilation}",
            )

    def test_a_roi_part_grown_for_another_dilatation_is_refused(self) -> None:
        grown = grown_roi_exclusion(_SHAPE, [AreaRoi(1, 100.0, 100.0, Circle(14.0))], 4)
        self.assertFalse(grown.mask.flags.writeable)
        with self.assertRaises(ValueError):
            flatten_background(_lamp(), sigma_px=16.0, binning=2, roi_exclusion=grown, exclusion_dilation_px=5)
        with self.assertRaises(ValueError):
            flatten_background(_lamp(), sigma_px=16.0, binning=2, roi_exclusion=RoiExclusion(np.zeros((5, 5), bool), 0))


class TestRecipe(unittest.TestCase):
    """B3: removal off records one fixed entry; removal on records every setting and the method version."""

    def test_the_off_record_is_the_2026_12_16_defaults_and_never_changes(self) -> None:
        self.assertEqual(BACKGROUND_OFF_RECIPE, {
            "flatten_background_enabled": False, "flatten_background_sigma_px": 48.0, "flatten_background_binning": 8,
            "flatten_background_exclude_area_rois": True, "flatten_background_exclude_mask": False,
            "flatten_background_exclusion_dilation_px": 0, "flatten_background_mode": "divide",
        })
        # The defaults' own record: a cell stored with removal off and default settings keeps its hash.
        self.assertEqual(background_recipe(BackgroundSettings()), asdict(BackgroundSettings()))

    def test_fields_do_not_matter_while_removal_is_off(self) -> None:
        tuned = BackgroundSettings(flatten_background_sigma_px=24.0, flatten_background_binning=4,
                                   flatten_background_exclude_mask=True, flatten_background_exclusion_dilation_px=6)
        self.assertEqual(background_recipe(tuned), background_recipe(BackgroundSettings()))

    def test_removal_on_records_every_field_and_the_method_version(self) -> None:
        on = BackgroundSettings(flatten_background_enabled=True)
        self.assertEqual(background_recipe(on)["method_version"], BACKGROUND_METHOD_VERSION)
        self.assertNotEqual(background_recipe(on), background_recipe(replace(on, flatten_background_sigma_px=24.0)))


class TestTab(unittest.TestCase):
    """B4 and S4, on the real tab (offscreen, no picture)."""

    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from lspr_imaging_app.image_tools import BackgroundModule
        from lspr_imaging_app.panels.image.background_tab import BackgroundTab
        from lspr_imaging_app.undo import undo_manager

        self.undo = undo_manager
        self.undo.clear()
        self.module = BackgroundModule()
        self.tab = BackgroundTab(self.module)

    def tearDown(self) -> None:
        self.tab.deleteLater()
        self.undo.clear()

    def test_a_run_of_sigma_steps_is_one_undo_step(self) -> None:
        for _ in range(6):
            self.tab._sigma_spin.stepBy(-1)
        self.assertEqual(self.module.settings().flatten_background_sigma_px, 42.0)
        self.undo.undo()
        self.assertEqual(self.module.settings().flatten_background_sigma_px, 48.0)
        self.assertFalse(self.undo.can_undo)

    def test_another_field_is_its_own_step(self) -> None:
        self.tab._sigma_spin.stepBy(-1)
        self.tab._dilation_spin.stepBy(2)
        self.undo.undo()
        self.assertEqual(self.module.settings().flatten_background_exclusion_dilation_px, 0)
        self.assertEqual(self.module.settings().flatten_background_sigma_px, 47.0)

    def test_a_binning_that_is_not_an_option_is_shown_and_used_as_one(self) -> None:
        with self.assertLogs("lspr_imaging_app.image_tools.background.module", level="WARNING"):
            self.module.restore_settings(BackgroundSettings(flatten_background_binning=3))
        self.assertEqual(self.module.settings().flatten_background_binning, 2)
        self.assertEqual(self.tab._binning_combo.currentData(), 2)


if __name__ == "__main__":
    unittest.main()


class TestWorkingFieldIndicator(unittest.TestCase):
    """The λ indicator (`background_tab.py`): in use only with the chromatic correction active (on and fitted) and "Exclude mask" on; it
    follows both, and its tooltip says which case it is. Not a button: nothing to click."""

    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from PyQt6.QtCore import QObject, pyqtSignal

        from lspr_imaging_app.image_tools import BackgroundModule
        from lspr_imaging_app.panels.image.background_tab import BackgroundTab
        from lspr_imaging_app.undo import undo_manager

        class _Chromatic(QObject):  # what the tab reads of ChromaticModule
            chromatic_model_changed = pyqtSignal(object)

            def __init__(self) -> None:
                super().__init__()
                self.enabled, self.has_fitted_models = False, True

            def settings(self):
                return type("S", (), {"chromatic_correction_enabled": self.enabled})()

        self.undo = undo_manager
        self.undo.clear()
        self.chromatic = _Chromatic()
        self.module = BackgroundModule()
        self.module.restore_settings(BackgroundSettings(flatten_background_enabled=True, flatten_background_exclude_mask=True))
        self.tab = BackgroundTab(self.module, chromatic=self.chromatic)

    def tearDown(self) -> None:
        self.tab.deleteLater()
        self.undo.clear()

    def _switch_correction(self, enabled: bool) -> None:
        self.chromatic.enabled = enabled
        self.chromatic.chromatic_model_changed.emit(None)

    def test_follows_the_correction(self) -> None:
        self.assertFalse(self.tab.working_field_in_use())
        self.assertIn("chromatic correction is off", self.tab.working_field_indicator().toolTip())
        self._switch_correction(True)
        self.assertTrue(self.tab.working_field_in_use())
        self.assertIn("in use", self.tab.working_field_indicator().toolTip())
        self._switch_correction(False)
        self.assertFalse(self.tab.working_field_in_use())

    def test_a_correction_with_nothing_fitted_does_not_count(self) -> None:
        self.chromatic.has_fitted_models = False
        self._switch_correction(True)
        self.assertFalse(self.tab.working_field_in_use())

    def test_follows_exclude_mask(self) -> None:
        self._switch_correction(True)
        self.tab._ignore_mask_button.click()
        self.assertFalse(self.module.settings().flatten_background_exclude_mask)
        self.assertFalse(self.tab.working_field_in_use())
        self.assertIn("\"Exclude mask\" is off", self.tab.working_field_indicator().toolTip())

    def test_the_recipe_records_it_only_with_exclude_mask_on(self) -> None:
        on = BackgroundSettings(flatten_background_enabled=True, flatten_background_exclude_mask=True)
        self.assertIn("working_field_version", background_recipe(on))
        self.assertNotIn("working_field_version", background_recipe(replace(on, flatten_background_exclude_mask=False)))

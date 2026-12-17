"""Session save/load round trip for the LSPRimaging Evaluation rewrite.

**Only runs on the `apps/LSPRi/eva` submodule's `rewrite` branch** - see
`tests/unit/test_lspri_rewrite_analysis_core.py`'s docstring for why.

The format is new rather than a port of the old `processing_profile.json`
(the maintainer's 2026-09-23 decision - `PreprocessingSettings` no longer
exists, so there was nothing to keep the old shape for), which means there
is no legacy file to test against and the round trip *is* the contract.

What is pinned here is mostly the things that fail quietly:

- The two ROI fields that need real encoders rather than `asdict()`
  (`RoiMask`, `per_wavelength`'s tuple keys) - JSON has no tuples, so a
  naive encoder loses the per-wavelength nudges with no error at all.
- Id counters resuming past what was restored. If they reset, the first ROI
  or group created after opening a session silently *replaces* an existing
  one.
- The undo stack being cleared. Otherwise Ctrl+Z immediately after opening
  a dataset rewinds into a half-restored state that never existed.
- Re-saving unchanged state producing a byte-identical file, which is what
  lets an autosave's "did anything change" check be a plain comparison.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from PyQt6 import QtWidgets

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402
from tests._session_files import without_save_time  # noqa: E402
from lspr_imaging_app.domain.roi_shapes import MaskShape

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import AnalysisSettingsModule
    from lspr_imaging_app.frame_naming import FrameNamingScheme
    from lspr_imaging_app.analysis.settings import LEGACY_METRIC_DEFAULTS, MetricSettings, StatisticsSettings
    from lspr_imaging_app.app_wiring.session import SessionParts, apply_session, capture_session
    from lspr_imaging_app.image_tools import (
        BackgroundModule,
        ChromaticModule,
        GeometryModule,
        MaskModule,
    )
    from lspr_imaging_app.image_tools.chromatic.model import (
        ChromaticLandmarkObservation,
        ChromaticTransformModel,
    )
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.domain.roi_model import RoiMask
    from lspr_imaging_app.selection import SelectionModule
    from lspr_imaging_app.image_tools.mask.model import MaskChange
    from lspr_imaging_app.storage.session import (
        SESSION_SCHEMA_NAME,
        SESSION_SCHEMA_VERSION,
        SessionWriter,
        load_session,
        prepare_session,
        save_session,
        session_path,
    )
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402


def _modules() -> SessionParts:
    return SessionParts(
        geometry=GeometryModule(), mask=MaskModule(), chromatic=ChromaticModule(), background=BackgroundModule(),
        roi_toolbox=RoiToolbox(), selection=SelectionModule(), analysis_settings=AnalysisSettingsModule(),
    )


class RewriteSessionRoundTripTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.naming = FrameNamingScheme.for_dataset([0, 1], [500.0, 550.0, 600.0])
        self.parts = _modules()
        p = self.parts
        (self.geometry, self.mask, self.chromatic, self.background, self.roi_toolbox, self.selection, self.analysis_settings) = (
            p.geometry, p.mask, p.chromatic, p.background, p.roi_toolbox, p.selection, p.analysis_settings,
        )
        self.patch = np.zeros((5, 6), dtype=bool)
        self.patch[1:4, 1:5] = True
        self._populate()

    def tearDown(self) -> None:
        undo_manager.clear()
        self._tmp.cleanup()

    def _populate(self) -> None:
        """A deliberately non-default state touching every persisted block."""
        self.geometry.set_image_tools_enabled(True)
        self.geometry.set_rotation(11.5)
        self.geometry.set_crop(8, 6, 48, 40)
        self.geometry.set_flip(horizontal=True, vertical=False)
        self.background.set_flatten_background_settings(
            enabled=True, sigma_px=42.0, binning=3, exclude_area_rois=True,
            exclude_mask=False, exclusion_dilation_px=2,
        )

        persistent = np.zeros((64, 80), dtype=bool)
        persistent[0:6, 0:6] = True
        individual = np.zeros((64, 80), dtype=bool)
        individual[10:14, 10:14] = True
        self.mask.set_mask_change((0, 500.0), "persistent", persistent)
        self.mask.set_mask_change((1, 600.0), "individual", individual)

        self.chromatic.restore_state(
            # The correction must be switched on for `affine_for` to apply a model
            # (gated since 2026-10-04, the Chromatic tab's "Apply correction" switch).
            replace(self.chromatic.settings(), chromatic_correction_enabled=True),
            (ChromaticTransformModel(
                spectral_cube_index=0, wavelength_nm=550.0,
                affine_matrix=[[1.0, 0.0, 2.5], [0.0, 1.0, -1.5]], rmse_px=0.31),),
            (ChromaticLandmarkObservation(
                landmark_id=7, spectral_cube_index=0, wavelength_nm=550.0, x_px=12.0, y_px=34.0),),
        )

        self.roi_a = self.roi_toolbox.add_roi(40.0, 30.0, sample_diameter_px=10.0)
        self.roi_b = self.roi_toolbox.add_roi(60.0, 45.0, sample_diameter_px=14.0)
        self.group_id = self.roi_toolbox.create_group("Row A", sample_color_hex="#112233")
        self.roi_toolbox.add_to_group(self.roi_a, self.group_id)
        # Give one ROI mask geometry and a per-wavelength nudge - the two
        # fields a naive JSON encoder loses silently.
        self.roi_toolbox.restore_state(
            replace(self.roi_toolbox.detection_settings(),
                    reduction_method="median", border_thickness_px=7.0),
            tuple(
                replace(roi, shape=MaskShape(RoiMask(x0=3, y0=4, mask=self.patch)),
                        per_wavelength={(0, 550.0): (41.5, 31.5)})
                if roi.area_roi_id == self.roi_a else roi
                for roi in self.roi_toolbox.rois()
            ),
            self.roi_toolbox.groups(),
            self.roi_toolbox.array_groups(),
        )
        self.analysis_settings.set_metric_settings(MetricSettings(
            fit_method="gaussian", poly_order=5, fit_wl_min=520.0,
            fit_wl_max=590.0, metric_key="centroid",
        ))
        self.analysis_settings.set_statistics_settings(StatisticsSettings(
            smoothing_method="savgol", smoothing_window=11, smoothing_polyorder=3, smooth_within_steps=False,
            spike_rejection_enabled=True, spike_rejection_method="running_median",
            baseline_enabled=True, baseline_window_start=1.0, baseline_window_end=4.0,
            sensorgram_display_mode="average_by_group", sensorgram_aggregation="median",
            sensorgram_band="sem",
        ))
        self.selection.set_cube(1)
        self.selection.set_wavelength(600.0)
        self.selection.set_roi_selection({self.roi_b})

    def _save(self) -> Path:
        return save_session(
            self.root,
            capture_session(self.parts),
            self.naming,
        )

    def _reload(self):
        """Save, then apply into a completely fresh set of modules - what
        reopening a dataset in a new process actually does."""
        self._save()
        restored = _modules()
        state = load_session(self.root)
        self.assertIsNotNone(state)
        apply_session(state, restored)
        return restored

    # -- on-disk shape --------------------------------------------------

    def test_file_layout_and_schema(self) -> None:
        path = self._save()
        self.assertEqual(path, session_path(self.root))
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_name"], SESSION_SCHEMA_NAME)
        self.assertLessEqual(
            {"geometry", "background", "mask", "chromatic", "roi", "analysis", "selection"},
            set(payload),
        )

    def test_mask_pixels_go_to_pngs_not_into_the_json(self) -> None:
        path = self._save()
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(list((self.root / "session" / "masks").glob("*.png")))
        for entry in payload["mask"]["changes"]:
            marked = {"from_frame"} if entry["scope"] == "persistent" else set()  # schema 1.21
            self.assertEqual(set(entry), {"cube_index", "wavelength_nm", "scope", "version"} | marked)
        # MaskSettings' two ndarray fields are never persisted - see
        # image_tools/mask/module.py's finding 1.
        self.assertNotIn("histogram_mask", payload["mask"]["settings"])
        self.assertLess(path.stat().st_size, 20_000)

    def test_resaving_unchanged_state_is_byte_identical(self) -> None:
        first = json.loads(self._save().read_text(encoding="utf-8"))
        pngs = sorted(p.name for p in (self.root / "session" / "masks").glob("*.png"))
        second = json.loads(self._save().read_text(encoding="utf-8"))
        self.assertEqual(first, second)
        self.assertEqual(pngs, sorted(p.name for p in (self.root / "session" / "masks").glob("*.png")))

    # -- round trip -----------------------------------------------------

    def test_settings_round_trip(self) -> None:
        parts = self._reload()
        geometry = parts.geometry
        background = parts.background
        restored, original = geometry.settings(), self.geometry.settings()
        self.assertEqual(restored.rotation_angle_deg, original.rotation_angle_deg)
        self.assertEqual(restored.flip_horizontal, original.flip_horizontal)
        self.assertEqual(restored.crop.x, original.crop.x)
        self.assertEqual(restored.crop.width, original.crop.width)
        self.assertEqual(
            background.settings().flatten_background_sigma_px,
            self.background.settings().flatten_background_sigma_px,
        )

    def test_mask_timeline_round_trip(self) -> None:
        mask = self._reload().mask
        self.assertEqual(len(mask.mask_changes()), 2)

        original = self.mask.resolve_mask_source((0, 500.0))
        restored = mask.resolve_mask_source((0, 500.0))
        self.assertIsNotNone(restored)
        self.assertTrue(np.array_equal(original[1], restored[1]))
        self.assertEqual(restored[2], "persistent")

        # An individual change must still win over the persistent one that
        # would otherwise carry forward into its cube.
        individual = mask.resolve_mask_source((1, 600.0))
        self.assertEqual(individual[2], "individual")

    def test_chromatic_round_trip(self) -> None:
        chromatic = self._reload().chromatic
        self.assertEqual(len(chromatic.models()), 1)
        self.assertTrue(np.allclose(
            chromatic.affine_for((0, 550.0)), np.array([[1.0, 0.0, 2.5], [0.0, 1.0, -1.5]])
        ))
        self.assertEqual([m.landmark_id for m in chromatic.landmarks()], [7])

    def test_roi_round_trip_including_mask_geometry_and_nudges(self) -> None:
        roi_toolbox = self._reload().roi_toolbox
        self.assertEqual(len(roi_toolbox.rois()), 2)
        self.assertEqual(roi_toolbox.detection_settings().reduction_method, "median")
        self.assertEqual(roi_toolbox.detection_settings().border_thickness_px, 7.0)

        restored = roi_toolbox.roi_by_id(self.roi_a)
        self.assertEqual(restored.center_x, 40.0)
        self.assertIsInstance(restored.shape, MaskShape)
        self.assertEqual((restored.shape.mask.x0, restored.shape.mask.y0), (3, 4))
        self.assertTrue(np.array_equal(restored.shape.mask.mask, self.patch))
        # JSON has no tuple keys - this is the field a naive encoder loses.
        self.assertEqual(restored.per_wavelength, {(0, 550.0): (41.5, 31.5)})

        self.assertEqual(len(roi_toolbox.groups()), 1)
        self.assertEqual(roi_toolbox.groups()[0].sample_color_hex, "#112233")
        self.assertIsNotNone(roi_toolbox.group_for_roi(self.roi_a))

    def test_selection_round_trip(self) -> None:
        selection = self._reload().selection
        self.assertEqual(selection.current_cube(), 1)
        self.assertEqual(selection.current_wavelength(), 600.0)
        self.assertEqual(selection.selected_roi_ids(), frozenset({self.roi_b}))

    def test_the_roi_selection_lock_is_saved_with_the_session_and_comes_back_with_it(self) -> None:
        """Schema 1.10 (2026-11-16, maintainer: the lock "should be saved in session, to load with a new one")."""
        self.selection.set_roi_selection_locked(True)
        selection = self._reload().selection
        self.assertTrue(selection.roi_selection_locked())
        self.assertEqual(selection.selected_roi_ids(), frozenset({self.roi_b}), "with the selection it holds")

    def test_a_session_without_a_lock_writes_no_lock_key_and_opens_unlocked(self) -> None:
        payload = json.loads(self._save().read_text(encoding="utf-8"))
        self.assertNotIn("locked", payload["selection"], "written exactly as before")
        selection = self._reload().selection
        self.assertFalse(selection.roi_selection_locked())

    def test_a_session_load_brings_its_own_lock_over_the_one_that_was_on(self) -> None:
        """Opening another dataset / session replaces the lock as it replaces the selection: an unlocked session unlocks a locked app."""
        self._save()
        state = load_session(self.root)
        modules = _modules()
        modules.selection.set_roi_selection_locked(True)  # the app was locked on another dataset
        apply_session(state, modules)
        self.assertFalse(modules.selection.roi_selection_locked())
        self.assertEqual(modules.selection.selected_roi_ids(), frozenset({self.roi_b}), "the loaded selection passes a lock")

    def test_a_schema_1_9_file_loads_unlocked(self) -> None:
        self.selection.set_roi_selection_locked(True)
        path = self._save()
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["schema_version"] = "1.9"
        del payload["selection"]["locked"]
        path.write_text(json.dumps(payload), encoding="utf-8")
        state = load_session(self.root)
        self.assertFalse(state.selection_locked)
        self.assertEqual(state.selected_roi_ids, (self.roi_b,))

    def test_analysis_settings_round_trip(self) -> None:
        """Added with the query layer (2026-09-23). Before it,
        `statistics_settings` had no owner at all and nothing persisted it -
        so a baseline window set in one session was silently gone on the
        next open, and the trace it produced read as an absolute value
        rather than a relative shift, with nothing on screen to say so."""
        analysis = self._reload().analysis_settings
        metric = analysis.metric_settings()
        self.assertEqual(metric.fit_method, "gaussian")
        self.assertEqual(metric.poly_order, 5)
        self.assertEqual((metric.fit_wl_min, metric.fit_wl_max), (520.0, 590.0))
        self.assertEqual(metric.metric_key, "centroid")

        statistics = analysis.statistics_settings()
        self.assertEqual(statistics.smoothing_method, "savgol")
        self.assertFalse(statistics.smooth_within_steps)  # the "smooth inside steps" switch (2026-10-26) is remembered with the session
        self.assertTrue(statistics.spike_rejection_enabled)
        self.assertEqual(statistics.spike_rejection_method, "running_median")
        self.assertTrue(statistics.baseline_enabled)
        self.assertEqual((statistics.baseline_window_start, statistics.baseline_window_end), (1.0, 4.0))
        self.assertEqual(statistics.sensorgram_display_mode, "average_by_group")
        self.assertEqual(statistics.sensorgram_band, "sem")

    def test_a_session_written_before_the_smooth_inside_steps_switch_reads_it_as_on(self) -> None:
        """Additive field of the statistics block (2026-10-26, no schema bump: a missing field is the default, as for the template-shift fields)."""
        path = self._save()
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertIs(payload["analysis"]["statistics"]["smooth_within_steps"], False)
        del payload["analysis"]["statistics"]["smooth_within_steps"]
        path.write_text(json.dumps(payload), encoding="utf-8")
        state = load_session(self.root)
        self.assertTrue(state.statistics_settings.smooth_within_steps)
        self.assertEqual(state.statistics_settings.smoothing_method, "savgol")  # the rest of the block is intact

    def test_roi_geometry_timeline_round_trips_through_the_file(self) -> None:
        """Schema 1.2: a ROI's geometry changes by cube (persistent / individual) survive a save and a fresh load."""
        self.roi_toolbox.move_roi(self.roi_a, 45.0, 33.0, cube=1)
        self.roi_toolbox.resize_rois([self.roi_b], sample_diameter_px=12.0, cube=0, scope="individual")  # roi_a is a mask ROI: no diameter
        roi_toolbox = self._reload().roi_toolbox
        restored = roi_toolbox.roi_by_id(self.roi_a)
        self.assertEqual(restored.center_x, 40.0)  # the base is untouched
        self.assertEqual(roi_toolbox.geometry_at(self.roi_a, 1).center_x, 45.0)
        self.assertEqual(roi_toolbox.geometry_at(self.roi_b, 0).shape.diameter_px, 12.0)
        self.assertEqual(roi_toolbox.timeline_cubes(), (0, 1))
        self.assertEqual(len(roi_toolbox.roi_by_id(self.roi_a).timeline.persistent), 1)  # the move
        self.assertEqual(len(roi_toolbox.roi_by_id(self.roi_b).timeline.individual), 1)  # the resize

    def test_a_session_without_a_timeline_writes_none_and_stays_byte_identical(self) -> None:
        first = self._save().read_bytes()
        self.assertEqual(without_save_time(self._save().read_bytes()), without_save_time(first))
        payload = json.loads(first)
        self.assertEqual(payload["schema_version"], SESSION_SCHEMA_VERSION)
        self.assertTrue(all(entry.get("timeline") is None for entry in payload["roi"]["rois"]))

    def test_a_schema_1_1_file_loads_without_a_timeline(self) -> None:
        path = self._save()
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["schema_version"] = "1.1"
        for entry in payload["roi"]["rois"]:
            entry.pop("timeline", None)
        path.write_text(json.dumps(payload), encoding="utf-8")
        state = load_session(self.root)
        self.assertEqual(len(state.rois), 2)
        self.assertTrue(all(roi.timeline is None for roi in state.rois))

    def test_a_schema_1_0_file_still_loads_with_default_analysis_settings(self) -> None:
        """The additive-minor-bump contract, exercised rather than assumed:
        1.0 files predate the analysis block entirely, and must open with
        defaults rather than being rejected."""
        path = self._save()
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["schema_version"] = "1.0"
        del payload["analysis"]
        path.write_text(json.dumps(payload), encoding="utf-8")

        state = load_session(self.root)
        self.assertIsNotNone(state)
        self.assertEqual(state.metric_settings, LEGACY_METRIC_DEFAULTS)  # an old file keeps the old defaults, so its numbers do not change
        self.assertEqual(state.statistics_settings, StatisticsSettings())
        # The rest of a 1.0 file still has to come back intact.
        self.assertEqual(len(state.rois), 2)

    # -- the traps ------------------------------------------------------

    def test_restore_clears_the_undo_stack(self) -> None:
        self._reload()
        self.assertFalse(undo_manager.can_undo)

    def test_id_counters_resume_past_what_was_restored(self) -> None:
        """If they reset, the next ROI or group created replaces an
        existing one instead of being added."""
        roi_toolbox = self._reload().roi_toolbox
        new_roi = roi_toolbox.add_roi(1.0, 2.0)
        self.assertEqual(new_roi, 3)
        self.assertEqual(len(roi_toolbox.rois()), 3)

        new_group = roi_toolbox.create_group("Row B")
        self.assertNotEqual(new_group, self.group_id)
        self.assertEqual(len(roi_toolbox.groups()), 2)

    # -- absent and unreadable files ------------------------------------

    def test_no_session_returns_none(self) -> None:
        self.assertIsNone(load_session(self.root / "never-used"))

    def test_foreign_schema_is_rejected(self) -> None:
        other = self.root / "other"
        (other / "session").mkdir(parents=True)
        (other / "session" / "session.json").write_text(
            json.dumps({"schema_name": "something_else", "schema_version": "1.0"}), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            load_session(other)

    def test_future_major_version_is_rejected(self) -> None:
        """Silently starting from defaults would look identical to "this
        dataset was never set up" - which is the wrong thing to show
        someone whose afternoon of ROI placement is in that file."""
        future = self.root / "future"
        (future / "session").mkdir(parents=True)
        (future / "session" / "session.json").write_text(
            json.dumps({"schema_name": SESSION_SCHEMA_NAME, "schema_version": "2.0"}), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            load_session(future)

    # -- the first save after a load ------------------------------------

    def test_a_load_reports_which_version_each_mask_came_from(self) -> None:
        self._save()
        state = load_session(self.root)
        self.assertEqual(len(state.mask_versions), len(state.mask_changes))
        for change in state.mask_changes:
            self.assertIn(change, state.mask_versions)

    def test_a_seeded_writer_reuses_the_loaded_masks_instead_of_reading_them_back(self) -> None:
        """2026-10-21: the first save after opening a session read every mask PNG back to work out which version
        it already was - 411 masks cost 11 s on the maintainer's machine, blocking nothing but holding the GIL
        the whole time. The versions were in the JSON the load had just read."""
        self._save()
        state = load_session(self.root)
        writer = SessionWriter()
        writer.seed(self.root, self.naming, state.mask_versions)
        writer.write(self.root, prepare_session(state, self.naming))
        stats = writer.last_stats
        self.assertEqual((stats.verified, stats.written), (0, 0), "nothing should be read back or rewritten")
        self.assertEqual(stats.reused, stats.masks)

        # Without the seed, the same save reads every mask back - the behaviour the fix replaces.
        cold = SessionWriter()
        cold.write(self.root, prepare_session(state, self.naming))
        self.assertEqual(cold.last_stats.verified, cold.last_stats.masks)

    def test_a_seeded_writer_still_notices_an_edited_mask_and_a_deleted_file(self) -> None:
        """The seed is a memory of what is on disk, not a licence to skip checking: an edited mask still gets a
        new version, and a file that has gone missing is written again."""
        self._save()
        state = load_session(self.root)
        writer = SessionWriter()
        writer.seed(self.root, self.naming, state.mask_versions)

        edited = list(state.mask_changes)
        plane = edited[0].mask.copy()
        plane[1:4, 1:4] = ~plane[1:4, 1:4]
        edited[0] = MaskChange(frame=edited[0].frame, scope=edited[0].scope, mask=plane)
        writer.write(self.root, prepare_session(replace(state, mask_changes=tuple(edited)), self.naming))
        self.assertEqual(writer.last_stats.written, 1)
        self.assertEqual(writer.last_stats.reused, writer.last_stats.masks - 1)

        writer.seed(self.root, self.naming, state.mask_versions)
        missing = sorted((self.root / "session" / "masks").glob("*.png"))[0]
        missing.unlink()
        writer.write(self.root, prepare_session(state, self.naming))
        self.assertEqual(writer.last_stats.written, 1, "a mask whose file is gone must be written again")
        # Whatever version the JSON now names for that change really exists on disk.
        payload = json.loads(session_path(self.root).read_text(encoding="utf-8"))
        for entry in payload["mask"]["changes"]:
            tag = "persi" if entry["scope"] == "persistent" else "indiv"
            frame = self.naming.frame_tag(entry["cube_index"], entry["wavelength_nm"])
            self.assertTrue((self.root / "session" / "masks" / f"mask_{frame}_{tag}_v{entry['version']}.png").is_file())

    def test_many_masks_keep_their_order_and_a_hole_is_skipped(self) -> None:
        """The mask PNGs are decoded on a thread pool (2026-10-21: 411 of them cost 4 s of frozen window on the
        GUI thread, now ~0.7 s). The changes must still come back in the file's order, and a missing file in the
        middle must still be the only one dropped."""
        for cube in range(2):
            for wavelength in (500.0, 550.0, 600.0, 650.0, 700.0):
                plane = np.zeros((8, 10), dtype=bool)
                plane[cube, int(wavelength) % 10] = True  # a different mask for every frame
                self.mask.set_mask_change((cube, wavelength), "individual", plane)
        self._save()

        state = load_session(self.root)
        expected = [change.frame for change in self.mask.mask_changes()]
        self.assertEqual([change.frame for change in state.mask_changes], expected)
        self.assertGreater(len(expected), 8)

        doomed = state.mask_changes[len(state.mask_changes) // 2]
        tag = "indiv" if doomed.scope == "individual" else "persi"
        frame = self.naming.frame_tag(doomed.frame[0], doomed.frame[1])
        removed = next((self.root / "session" / "masks").glob(f"mask_{frame}_{tag}_v*.png"))
        removed.unlink()

        after = load_session(self.root)
        self.assertEqual([c.frame for c in after.mask_changes], [f for f in expected if f != doomed.frame])
        self.assertEqual(len(after.mask_versions), len(after.mask_changes))

    def test_a_missing_mask_png_drops_that_change_and_keeps_the_rest(self) -> None:
        payload = json.loads(self._save().read_text(encoding="utf-8"))
        orphaned = self.root / "orphaned"
        (orphaned / "session").mkdir(parents=True)
        (orphaned / "session" / "session.json").write_text(json.dumps(payload), encoding="utf-8")

        state = load_session(orphaned)  # its masks/ folder does not exist
        self.assertIsNotNone(state)
        self.assertEqual(state.mask_changes, ())
        self.assertEqual(len(state.rois), 2)


if __name__ == "__main__":
    unittest.main()

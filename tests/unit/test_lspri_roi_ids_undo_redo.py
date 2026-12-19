"""ROI ids through every ROI-making command, mixed with undo / redo and the other ROI tools (ROIs tab audit 2026-12-16, B1-B4:
`apps/LSPRi/eva/docs/roi_tab_audit_2026-12-16.md`).

B1: a stored id counter that undo / redo did not always rewind handed out an id already in use, and the new ROI silently replaced that one.
B2: Add, Undo, Add left a gap. B3: Undo of Delete put the restored ROIs at the end of the list. B4: any delete removed every empty group.

The long test is a fixed-seed random walk over the commands the app's tools call (Add ROI, rectangle, Add from selection, Paste, Array, Find*'s
`place_found_array`, Rim into linked reference, Delete, Reorder, groups, roles, links, rims, moves, session restore) with undo and redo in between.
After every step: the ids are 1..N in `rois()` order, every ROI object is stored once, and an undo / redo gives back exactly the state recorded for
that point. Pure logic and the toolbox; no window, no files.
"""

from __future__ import annotations

import copy
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _array_synth import synth  # noqa: E402

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.domain.roi_shapes import Border, Circle, Rectangle
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.roi.array_finder import FinderSeed, FinderSettings, build_array, find_candidates
    from lspr_imaging_app.roi.array_layout import ArraySpec
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

IMAGE_SHAPE = (200, 260)


def snapshot(toolbox: RoiToolbox) -> tuple:
    """Everything a ROI command can change, by value: ROIs in `rois()` order, groups, arrays."""
    rois = tuple(
        (
            roi.area_roi_id, roi.center_x, roi.center_y, repr(roi.shape), roi.border, roi.role, tuple(roi.reference_roi_ids), roi.array_id,
            roi.sample_color_hex, roi.label, repr(roi.timeline), roi.ignored,
        )
        for roi in toolbox.rois()
    )
    groups = tuple((g.group_id, g.name, tuple(g.area_roi_ids)) for g in toolbox.groups())
    arrays = tuple((a.array_id, tuple(a.member_area_roi_ids)) for a in toolbox.array_groups())
    return rois, groups, arrays


class RoiIdTestCase(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.toolbox = RoiToolbox()

    def tearDown(self) -> None:
        undo_manager.clear()

    def assert_ids_sound(self) -> None:
        rois = self.toolbox.rois()
        self.assertEqual([roi.area_roi_id for roi in rois], list(range(1, len(rois) + 1)), "ids must run 1..N in rois() order")
        self.assertEqual(len({id(roi) for roi in rois}), len(rois), "every ROI object is stored once")
        for roi in rois:
            for ref in roi.reference_roi_ids:
                self.assertIn(ref, {r.area_roi_id for r in rois}, f"ROI {roi.area_roi_id} links a ROI that does not exist")
        for group in self.toolbox.groups():
            self.assertTrue(set(group.area_roi_ids) <= {r.area_roi_id for r in rois})


class ReportedCasesTest(RoiIdTestCase):
    def _four(self) -> None:
        for i in range(4):
            self.toolbox.add_roi(10.0 * i + 10.0, 10.0)

    def test_b1_add_after_undo_redo_of_paste_and_add_replaces_nothing(self) -> None:
        self._four()
        self.toolbox.paste_rois(self.toolbox.copy_rois([1]), 100.0, 100.0)  # id 5
        self.toolbox.add_roi(200.0, 200.0)  # id 6
        undo_manager.undo()
        undo_manager.undo()
        undo_manager.redo()
        undo_manager.redo()
        new = self.toolbox.add_roi(300.0, 300.0)
        self.assertEqual(new, 7)
        self.assertEqual(len(self.toolbox.rois()), 7)
        self.assertEqual(self.toolbox.roi_by_id(6).center_x, 200.0)  # the redone ROI is still there
        self.assert_ids_sound()

    def test_b1_add_after_undo_redo_of_an_array_replaces_nothing(self) -> None:
        self._four()
        self.toolbox.stamp_array([4], ArraySpec(rows=1, cols=3, pitch_x_px=20.0, pitch_y_px=20.0))  # ids 5, 6
        self.toolbox.add_roi(200.0, 200.0)  # id 7
        undo_manager.undo()
        undo_manager.undo()
        undo_manager.redo()
        undo_manager.redo()
        self.assertEqual(self.toolbox.add_roi(250.0, 250.0), 8)
        self.assertEqual(self.toolbox.roi_by_id(7).center_x, 200.0)
        self.assert_ids_sound()

    def test_b2_add_undo_add_leaves_no_gap(self) -> None:
        self._four()
        self.toolbox.add_roi(60.0, 10.0)
        undo_manager.undo()
        self.assertEqual(self.toolbox.add_roi(70.0, 10.0), 5)
        self.assertEqual(self.toolbox.add_mask_rois(np.pad(np.ones((3, 3), bool), ((50, 50), (50, 50))), together=True), (6,))
        undo_manager.undo()
        self.assertEqual(self.toolbox.add_shaped_roi(80.0, 10.0, Rectangle(10.0, 8.0, 0.0)), 6)
        self.assert_ids_sound()

    def test_b2_undo_of_rim_into_reference_leaves_no_gap(self) -> None:
        self._four()
        self.toolbox.rims_to_references([2], IMAGE_SHAPE)  # reference 5
        undo_manager.undo()
        self.assertEqual(self.toolbox.add_roi(90.0, 90.0), 5)
        self.assert_ids_sound()

    def test_b3_undo_of_delete_keeps_id_order(self) -> None:
        for i in range(5):
            self.toolbox.add_roi(10.0 * i + 10.0, 10.0)
        before = snapshot(self.toolbox)
        self.toolbox.delete_rois((2, 4))
        undo_manager.undo()
        self.assertEqual([r.area_roi_id for r in self.toolbox.rois()], [1, 2, 3, 4, 5])
        self.assertEqual(snapshot(self.toolbox), before)

    def test_b4_delete_keeps_an_empty_group_made_on_purpose(self) -> None:
        self._four()
        empty = self.toolbox.create_group("Later")
        emptied = self.toolbox.group_rois([3], "Only three")
        self.toolbox.group_rois([1, 2], "One and two")
        self.toolbox.delete_rois((3,))
        ids = {g.group_id for g in self.toolbox.groups()}
        self.assertIn(empty, ids)  # made empty on purpose: stays
        self.assertNotIn(emptied, ids)  # emptied by this delete: goes
        undo_manager.undo()
        self.assertIn(emptied, {g.group_id for g in self.toolbox.groups()})

    def test_session_restore_then_add_takes_the_next_id(self) -> None:
        self._four()
        rois = tuple(copy.deepcopy(r) for r in self.toolbox.rois())
        other = RoiToolbox()
        other.restore_state(self.toolbox.detection_settings(), rois, (), ())
        self.assertEqual(other.add_roi(1.0, 1.0), 5)


class RandomWalkTest(RoiIdTestCase):
    """Every ROI-making command and the other ROI tools, mixed with undo and redo (fixed seeds, so a failure repeats)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.image, cls.centres = synth(rows=3, cols=4, missing=(), tilt_deg=0.5)

    def _find_result(self, seed_id: int):
        roi = self.toolbox.roi_by_id(seed_id)
        seed = FinderSeed(roi.center_x, roi.center_y, 20.0, Circle(20.0), Border(2.0, 3.0))
        settings = FinderSettings()
        return build_array(find_candidates(self.image, (seed,), settings), settings), settings

    def _commands(self, rng: random.Random):
        t = self.toolbox

        def ids():
            return [r.area_roi_id for r in t.rois()]

        def some(k=None):
            have = ids()
            if not have:
                raise ValueError("no ROI")
            return rng.sample(have, min(len(have), k or rng.randint(1, 3)))

        def free(roi_ids):
            return [i for i in roi_ids if not t.roi_by_id(i).array_id]

        def stamp():
            seeds = free(some(2))
            if not seeds:
                raise ValueError("all in arrays")
            t.stamp_array(seeds, ArraySpec(rows=rng.randint(1, 3), cols=rng.randint(1, 3), pitch_x_px=25.0, pitch_y_px=25.0, number_by=rng.choice(("rows", "columns"))))

        def find():
            """A seed ROI on a spot, then Find*'s command: one undo step for the walk's bookkeeping (taken back whole when Find* refuses)."""
            x, y = self.centres[(0, 0)]
            undo_manager.begin_batch("Find")
            try:
                seed = t.add_shaped_roi(x, y, Circle(20.0), border=Border(2.0, 3.0))
                result, settings = self._find_result(seed)
                t.place_found_array(result, settings, [seed], ArraySpec(number_by=rng.choice(("rows", "columns"))))
            except (ValueError, KeyError):
                undo_manager.end_batch()
                undo_manager.undo()
                undo_manager._redo_stack.clear()
                raise
            undo_manager.end_batch()

        def mask():
            plane = np.zeros(IMAGE_SHAPE, dtype=bool)
            for _ in range(rng.randint(1, 3)):
                y, x = rng.randint(5, 180), rng.randint(5, 240)
                plane[y : y + 4, x : x + 5] = True
            t.add_mask_rois(plane, together=rng.random() < 0.5)

        def rim_to_reference():
            candidates = [i for i in ids() if t.rim_refusal(i) is None]
            if not candidates:
                raise ValueError("none")
            t.rims_to_references(rng.sample(candidates, 1), IMAGE_SHAPE)

        def link():
            samples = [r.area_roi_id for r in t.rois() if r.role == "sample"]
            refs = [r.area_roi_id for r in t.rois() if r.role == "reference"]
            if not samples or not refs:
                raise ValueError("none")
            t.link_references(rng.sample(samples, 1), rng.sample(refs, 1))

        def reorder():
            order = ids()
            rng.shuffle(order)
            t.reorder_rois(order)

        return [
            ("add", lambda: t.add_roi(rng.uniform(10, 240), rng.uniform(10, 180))),
            ("rectangle", lambda: t.add_shaped_roi(rng.uniform(10, 240), rng.uniform(10, 180), Rectangle(12.0, 8.0, 15.0))),
            ("mask", mask),
            ("paste", lambda: t.paste_rois(t.copy_rois(some()), rng.uniform(20, 230), rng.uniform(20, 170))),
            ("stamp", stamp),
            ("find", find),
            ("rim_to_reference", rim_to_reference),
            ("delete", lambda: t.delete_rois(tuple(some()))),
            ("reorder", reorder),
            ("reorder_subset", lambda: t.reorder_subset(list(reversed(sorted(some(3)))))),
            ("move_in_order", lambda: t.move_in_order(some(1), 0)),
            ("group", lambda: t.group_rois(some(), "G")),
            ("empty_group", lambda: t.create_group("Empty")),
            ("ungroup", lambda: t.remove_rois_from_groups(some())),
            ("role", lambda: t.set_roi_role(some(), rng.choice(("sample", "reference")))),
            ("link", link),
            ("unlink", lambda: t.unlink_references([i for i in some() if t.roi_by_id(i).role == "sample"] or [])),
            ("ignore", lambda: t.set_roi_ignored(some(), rng.choice((True, False)))),
            ("rim_off", lambda: t.turn_rim_off(some())),
            ("add_rim", lambda: t.add_rim(some())),
            ("move", lambda: t.translate_rois(some(), 3.0, -2.0)),
            ("move_on_cube", lambda: t.translate_rois(some(), 1.0, 1.0, cube=rng.randint(1, 4), scope=rng.choice(("persistent", "individual")))),
        ]

    def _walk(self, seed: int, steps: int) -> None:
        rng = random.Random(seed)
        commands = self._commands(rng)
        done = [snapshot(self.toolbox)]  # the state after each command still on the undo stack (the first: the start)
        undone: list[tuple] = []
        used: set[str] = set()
        for step in range(steps):
            roll = rng.random()
            where = f"seed {seed}, step {step}"
            if roll < 0.18 and len(done) > 1:
                undo_manager.undo()
                undone.append(done.pop())
                self.assertEqual(snapshot(self.toolbox), done[-1], f"undo did not give back the earlier state ({where})")
            elif roll < 0.30 and undone:
                undo_manager.redo()
                done.append(undone.pop())
                self.assertEqual(snapshot(self.toolbox), done[-1], f"redo did not give back the later state ({where})")
            else:
                name, run = rng.choice(commands)
                depth = len(undo_manager._undo_stack)
                try:
                    run()
                except (ValueError, KeyError):
                    self.assertEqual(len(undo_manager._undo_stack), depth, f"{name} refused but left an undo step ({where})")
                    self.assertEqual(snapshot(self.toolbox), done[-1], f"{name} refused but changed something ({where})")
                    continue
                if len(undo_manager._undo_stack) == depth:  # nothing to change: no step, no change
                    self.assertEqual(snapshot(self.toolbox), done[-1], f"{name} pushed no step but changed something ({where})")
                    continue
                used.add(name)
                done.append(snapshot(self.toolbox))
                undone.clear()
            self.assert_ids_sound()
        while len(done) > 1:  # everything undone gives the start back
            undo_manager.undo()
            undone.append(done.pop())
            self.assertEqual(snapshot(self.toolbox), done[-1])
        while undone:  # and everything redone gives the end back
            undo_manager.redo()
            done.append(undone.pop())
            self.assertEqual(snapshot(self.toolbox), done[-1])
            self.assert_ids_sound()
        self.assertGreaterEqual(len(used), 12, f"the walk used too few kinds of command: {sorted(used)}")

    def test_random_walks(self) -> None:
        for seed in range(6):
            with self.subTest(seed=seed):
                undo_manager.clear()
                self.toolbox = RoiToolbox()
                for i in range(3):
                    self.toolbox.add_roi(30.0 + 40.0 * i, 40.0)
                undo_manager.clear()
                self._walk(seed, 220)


if __name__ == "__main__":
    unittest.main()

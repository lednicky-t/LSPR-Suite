"""A persistent mask starts at a frame (2026-12-04, session schema 1.21), and the Scope rule behind the toggles.

Pure module logic. The part that protects data: an older session (a persistent mask applied from the start of its cube,
`MaskChange.whole_cube`) must resolve to the same mask on every frame as it did before.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.frame_naming import FrameNamingScheme
    from lspr_imaging_app.image_tools.mask.frame_order import DatasetFrameOrder, acquisition_order
    from lspr_imaging_app.image_tools.mask.model import MaskChange
    from lspr_imaging_app.image_tools.mask.module import MaskModule
    from lspr_imaging_app.image_tools.mask_scope import MaskScope, MaskScopeModule
    from lspr_imaging_app.storage.session import SessionState, load_session, save_session, session_path
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

SHAPE = (8, 8)
WAVELENGTHS = (500.0, 550.0, 600.0)


def _spot(*pixels: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=bool)
    for pixel in pixels:
        mask[pixel] = True
    return mask


A, B = (1, 1), (5, 5)


class _Case(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.mask = MaskModule()
        self.mask.set_wavelength_order(lambda _cube: WAVELENGTHS)

    def tearDown(self) -> None:
        undo_manager.clear()

    def pixels(self, cube: int, wavelength: float) -> list[tuple[int, int]]:
        found = self.mask.resolve_mask_source((cube, wavelength))
        return [] if found is None else [(int(r), int(c)) for r, c in np.argwhere(found[1])]

    def add(self, frame: tuple[int, float], scope: str, pixel: tuple[int, int]) -> None:
        found = self.mask.resolve_mask_source(frame)
        base = np.zeros(SHAPE, dtype=bool) if found is None else found[1]
        self.mask.apply_candidate(base, _spot(pixel), target_frame=frame, scope=scope)


class FrameStartTests(_Case):
    def test_a_persistent_mask_applies_from_its_frame_on(self) -> None:
        self.add((3, 550.0), "persistent", A)
        self.assertEqual(self.pixels(3, 500.0), [])
        self.assertEqual([self.pixels(3, 550.0), self.pixels(3, 600.0), self.pixels(4, 500.0)], [[A]] * 3)

    def test_a_cube_can_hold_several_and_a_later_cube_follows_the_last(self) -> None:
        self.add((3, 500.0), "persistent", A)
        self.add((3, 600.0), "persistent", B)
        self.assertEqual((self.pixels(3, 550.0), self.pixels(3, 600.0), self.pixels(9, 500.0)), ([A], [A, B], [A, B]))
        self.assertEqual(self.mask.persistent_points(), {3: (500.0, 600.0)})

    def test_from_here_on_follows_the_recording_order_not_the_wavelength(self) -> None:
        self.mask.set_wavelength_order(lambda _cube: (600.0, 550.0, 500.0))  # recorded downwards
        self.add((3, 550.0), "persistent", A)
        self.assertEqual((self.pixels(3, 600.0), self.pixels(3, 550.0), self.pixels(3, 500.0)), ([], [A], [A]))

    def test_recording_order_uses_times_only_when_every_frame_of_the_cube_has_one(self) -> None:
        times = {(0, 500.0): 30, (0, 550.0): 20, (0, 600.0): 10, (1, 500.0): 40}
        self.assertEqual(acquisition_order(0, WAVELENGTHS, times), (600.0, 550.0, 500.0))
        self.assertEqual(acquisition_order(1, WAVELENGTHS, times), WAVELENGTHS)
        order = DatasetFrameOrder(lambda _cube: WAVELENGTHS, lambda: times)
        self.assertEqual(order.of_cube(0), (600.0, 550.0, 500.0))

    def test_a_persistent_edit_of_a_frame_with_an_individual_mask_is_what_the_frame_then_reads(self) -> None:
        self.add((3, 500.0), "individual", A)
        self.add((3, 500.0), "persistent", B)
        self.assertEqual((self.pixels(3, 500.0), self.pixels(9, 600.0)), ([A, B], [A, B]))
        self.assertEqual(self.mask.individual_wavelengths(3), ())
        undo_manager.undo()  # one step
        self.assertEqual((self.pixels(3, 500.0), self.pixels(9, 600.0)), ([A], []))

    def test_adding_before_or_after_switching_to_persistent_gives_the_same(self) -> None:
        self.add((3, 500.0), "individual", A)
        self.add((3, 500.0), "individual", B)
        self.mask.make_mask_persistent((3, 500.0))
        first = self.mask.mask_changes()

        other = MaskModule()
        other.set_wavelength_order(lambda _cube: WAVELENGTHS)
        self.mask = other
        self.add((3, 500.0), "individual", A)
        self.mask.make_mask_persistent((3, 500.0))
        self.add((3, 500.0), "persistent", B)
        self.assertEqual(self.mask.mask_changes(), first)

    def test_an_event_on_one_frame_with_a_lasting_mask_from_the_next(self) -> None:
        self.add((3, 500.0), "individual", A)
        self.add((3, 500.0), "individual", B)
        self.mask.set_mask_change((3, 550.0), "persistent", _spot(B))
        self.assertEqual((self.pixels(3, 500.0), self.pixels(3, 550.0), self.pixels(4, 500.0)), ([A, B], [B], [B]))


class ExtendToCubeStartTests(_Case):
    """2026-12-22 (maintainer): an ignore mask drawn at the reference wavelength must also cover the wavelengths recorded before it."""

    def test_the_mask_then_covers_the_frames_before_it_and_its_pixels_stay_where_drawn(self) -> None:
        self.add((0, 550.0), "persistent", A)
        self.assertEqual(self.pixels(0, 500.0), [])
        extended = self.mask.extend_mask_to_cube_start((0, 550.0))
        self.assertTrue(extended.whole_cube)
        self.assertEqual(extended.frame, (0, 550.0))  # the geometry of its pixels
        self.assertEqual([self.pixels(0, 500.0), self.pixels(0, 600.0), self.pixels(1, 500.0)], [[A]] * 3)
        self.assertEqual(self.mask.resolve_mask_source((0, 500.0))[0], (0, 550.0))  # warped from where it was drawn
        self.assertEqual(self.mask.persistent_points(), {0: (500.0,)})
        self.assertEqual(self.mask.own_scope((0, 500.0)), "persistent")

    def test_it_is_one_undo_step(self) -> None:
        self.add((0, 550.0), "persistent", A)
        before = self.mask.mask_changes()
        self.mask.extend_mask_to_cube_start((0, 600.0))  # any frame that reads it
        undo_manager.undo()
        self.assertEqual(self.mask.mask_changes(), before)
        undo_manager.redo()
        self.assertEqual(self.pixels(0, 500.0), [A])

    def test_it_follows_the_recording_order(self) -> None:
        self.mask.set_wavelength_order(lambda _cube: (600.0, 550.0, 500.0))  # recorded downwards: 600 nm is the cube's start
        self.add((0, 550.0), "persistent", A)
        self.assertEqual(self.pixels(0, 600.0), [])
        self.mask.extend_mask_to_cube_start((0, 550.0))
        self.assertEqual(self.pixels(0, 600.0), [A])
        self.assertEqual(self.mask.cube_start_wavelength(0), 600.0)

    def test_not_offered_when_it_would_change_nothing_or_hide_another_mask(self) -> None:
        self.add((0, 500.0), "persistent", A)  # starts at the cube's first frame already
        self.assertIsNone(self.mask.extendable_to_cube_start((0, 500.0)))
        self.add((0, 600.0), "persistent", B)  # a second one in the cube: extending it would hide the first
        self.assertIsNone(self.mask.extendable_to_cube_start((0, 600.0)))
        self.assertIsNone(self.mask.extend_mask_to_cube_start((0, 600.0)))
        self.assertIsNone(self.mask.extendable_to_cube_start((2, 550.0)))  # reads a mask of an earlier cube
        self.mask.extend_mask_to_cube_start((1, 500.0))  # nothing starts in cube 1: nothing happens
        self.assertEqual(self.mask.persistent_points(), {0: (500.0, 600.0)})

    def test_an_individual_mask_before_it_stays_the_exception(self) -> None:
        self.add((0, 500.0), "individual", B)
        self.add((0, 550.0), "persistent", A)
        self.mask.extend_mask_to_cube_start((0, 550.0))
        self.assertEqual((self.pixels(0, 500.0), self.pixels(0, 550.0)), ([B], [A]))

    def test_a_saved_session_reads_it_back_as_starting_at_the_cube(self) -> None:
        self.add((0, 550.0), "persistent", A)
        self.mask.extend_mask_to_cube_start((0, 550.0))
        naming = FrameNamingScheme.for_dataset([0], list(WAVELENGTHS))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            save_session(root, SessionState(mask_changes=self.mask.mask_changes()), naming)
            entries = json.loads(session_path(root).read_text(encoding="utf-8"))["mask"]["changes"]
            self.assertNotIn("from_frame", entries[0])  # the whole-cube form every build since 1.21 (and older ones) reads
            self.assertEqual(load_session(root).mask_changes, self.mask.mask_changes())


class DeleteHereTests(_Case):
    def test_persistent_deletes_from_this_frame_on_and_earlier_frames_keep_theirs(self) -> None:
        self.add((1, 500.0), "persistent", A)
        self.mask.delete_mask_here((3, 550.0), "persistent")
        self.assertEqual((self.pixels(3, 500.0), self.pixels(3, 550.0), self.pixels(9, 600.0)), ([A], [], []))
        self.assertEqual(self.mask.own_scope((3, 550.0)), "persistent")  # an empty mask: the earlier one stops here
        undo_manager.undo()
        self.assertEqual(self.pixels(9, 600.0), [A])

    def test_individual_deletes_on_this_frame_only(self) -> None:
        self.add((1, 500.0), "persistent", A)
        self.mask.delete_mask_here((3, 550.0), "individual")
        self.assertEqual((self.pixels(3, 500.0), self.pixels(3, 550.0), self.pixels(3, 600.0)), ([A], [], [A]))

    def test_nothing_empty_is_stored_where_taking_the_own_mask_away_is_enough(self) -> None:
        self.add((3, 550.0), "persistent", A)
        self.mask.delete_mask_here((3, 550.0), "persistent")
        self.assertEqual(self.mask.mask_changes(), ())
        self.add((3, 550.0), "individual", B)
        self.mask.delete_mask_here((3, 550.0), "individual")
        self.assertEqual(self.mask.mask_changes(), ())

    def test_deleting_a_start_stops_the_earlier_mask_there_too(self) -> None:
        self.add((1, 500.0), "persistent", A)
        self.add((3, 500.0), "persistent", B)
        self.mask.delete_mask_here((3, 500.0), "persistent")
        self.assertEqual((self.pixels(2, 600.0), self.pixels(3, 500.0), self.pixels(9, 600.0)), ([A], [], []))

    def test_a_frame_with_no_mask_is_left_alone(self) -> None:
        self.mask.delete_mask_here((3, 550.0), "persistent")
        self.assertEqual(self.mask.mask_changes(), ())
        self.assertFalse(undo_manager.can_undo)


class OlderSessionTests(_Case):
    """`whole_cube` changes: what every persistent mask of a 1.20 or older session is."""

    def _whole(self, cube: int, wavelength: float, pixel: tuple[int, int]) -> MaskChange:
        return MaskChange((cube, wavelength), "persistent", _spot(pixel), whole_cube=True)

    def test_every_frame_resolves_as_the_old_cube_rule_did(self) -> None:
        rng = random.Random(7)
        cubes = range(12)
        for _trial in range(60):
            persistent = {c: self._whole(c, rng.choice(WAVELENGTHS), (rng.randrange(8), rng.randrange(8))) for c in rng.sample(cubes, rng.randrange(6))}
            frames = rng.sample([(c, w) for c in cubes for w in WAVELENGTHS], rng.randrange(6))
            individual = {f: MaskChange(f, "individual", _spot((rng.randrange(8), 0))) for f in frames}
            self.mask.restore_state(self.mask.settings(), (*persistent.values(), *individual.values()))
            for cube in range(14):
                for wavelength in WAVELENGTHS:
                    earlier = [c for c in persistent if c <= cube]
                    expected = individual.get((cube, wavelength)) or (persistent[max(earlier)] if earlier else None)
                    self.assertIs(self.mask.resolve_mask_change((cube, wavelength)), expected, (cube, wavelength))

    def test_an_edit_later_in_the_cube_leaves_the_earlier_frames_on_the_old_mask(self) -> None:
        self.mask.restore_state(self.mask.settings(), (self._whole(3, 600.0, A),))
        self.add((3, 550.0), "persistent", B)
        self.assertEqual((self.pixels(3, 500.0), self.pixels(3, 550.0), self.pixels(3, 600.0)), ([A], [A, B], [A, B]))

    def test_a_mask_written_at_the_cubes_first_frame_takes_the_old_one_with_it(self) -> None:
        old = self._whole(3, 600.0, A)
        self.mask.restore_state(self.mask.settings(), (old,))
        self.add((3, 500.0), "persistent", B)
        self.assertEqual(len(self.mask.mask_changes()), 1)
        undo_manager.undo()
        self.assertEqual(self.mask.mask_changes(), (old,))

    def test_the_old_mask_starts_at_the_cubes_first_frame(self) -> None:
        self.mask.restore_state(self.mask.settings(), (self._whole(3, 600.0, A),))
        self.assertEqual(self.mask.persistent_starts(3), (500.0,))
        self.assertEqual([self.mask.own_scope((3, w)) for w in WAVELENGTHS], ["persistent", None, None])


class SessionFileTests(unittest.TestCase):
    def test_old_entries_stay_whole_cube_and_new_ones_keep_their_start(self) -> None:
        changes = (
            MaskChange((1, 600.0), "persistent", _spot(A), whole_cube=True),
            MaskChange((1, 600.0), "persistent", _spot(B)),
            MaskChange((2, 500.0), "individual", _spot(A, B)),
        )
        naming = FrameNamingScheme.for_dataset([1, 2], list(WAVELENGTHS))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            save_session(root, SessionState(mask_changes=changes), naming)
            entries = json.loads(session_path(root).read_text(encoding="utf-8"))["mask"]["changes"]
            self.assertEqual([entry.get("from_frame", False) for entry in entries], [False, True, False])
            self.assertEqual(load_session(root).mask_changes, changes)

            payload = json.loads(session_path(root).read_text(encoding="utf-8"))  # as a 1.20 build wrote it
            payload["schema_version"] = "1.20"
            payload["mask"]["changes"] = [{k: v for k, v in entries[0].items()}]
            session_path(root).write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(load_session(root).mask_changes, changes[:1])


class ScopeRuleTests(_Case):
    """`ScopeChoice` bound to a real mask: the toggle shows what the frame has, else the choice."""

    def setUp(self) -> None:
        super().setUp()
        self.frame = (3, 500.0)
        self.scope = MaskScopeModule()
        self.converted: list[MaskScope] = []
        self.scope.bind(self._own, self._convert)

    def _own(self, frame):
        own = self.mask.own_scope(self.frame if frame is None else frame)
        return None if own is None else MaskScope(own)

    def _convert(self, target: MaskScope) -> bool:
        self.converted.append(target)
        if target is MaskScope.PERSISTENT:
            self.mask.make_mask_persistent(self.frame)
        else:
            self.mask.make_mask_individual(self.frame)
        return True

    def test_a_frame_with_nothing_of_its_own_shows_the_choice_and_a_click_changes_no_data(self) -> None:
        self.scope.pick(MaskScope.INDIVIDUAL)
        self.assertEqual((self.scope.scope(), self.converted, self.mask.has_mask_changes()), (MaskScope.INDIVIDUAL, [], False))

    def test_a_frame_with_its_own_mask_shows_its_kind_and_leaves_the_choice_alone(self) -> None:
        self.add(self.frame, "individual", A)
        self.assertEqual((self.scope.scope(), self.scope.choice()), (MaskScope.INDIVIDUAL, MaskScope.PERSISTENT))
        self.assertEqual(self.scope.scope((8, 500.0)), MaskScope.PERSISTENT)

    def test_a_click_on_the_other_kind_converts_both_ways(self) -> None:
        self.add(self.frame, "individual", A)
        self.scope.pick(MaskScope.PERSISTENT)
        self.assertEqual((self.mask.own_scope(self.frame), self.pixels(9, 600.0)), ("persistent", [A]))
        self.scope.pick(MaskScope.INDIVIDUAL)
        self.assertEqual((self.mask.own_scope(self.frame), self.pixels(9, 600.0)), ("individual", []))

    def test_a_refused_conversion_keeps_the_choice(self) -> None:
        self.add(self.frame, "individual", A)
        self.scope.bind(self._own, lambda _target: False)
        self.scope.pick(MaskScope.PERSISTENT)
        self.assertEqual((self.scope.scope(), self.scope.choice()), (MaskScope.INDIVIDUAL, MaskScope.PERSISTENT))


if __name__ == "__main__":
    unittest.main()

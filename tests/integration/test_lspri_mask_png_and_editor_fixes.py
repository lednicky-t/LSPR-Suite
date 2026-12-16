"""The Mask tab's PNG group and selection editor after the 2026-12-16 audit (`apps/LSPRi/eva/docs/mask_tab_audit_2026-12-16.md`).

- B1: Save writes the mask **as it applies at the frame on screen** (warped in when it was drawn at another frame), so Save then Load
  at that frame gives the same mask back. A stand-in corrections module shifts masks by 3 px between frames, so a save of the pixels
  as drawn would show.
- D2: Load is one undo step and the status bar says how many pixels it masked (and warns when none).
- D1: a persistent edit says how many later frames keep their own individual mask.

Real widgets, stand-ins for the modules they only read from; the file dialogs are patched. No screen coordinates.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PyQt6 import QtWidgets
from PyQt6.QtCore import QObject, pyqtSignal

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.image_tools.mask.io import read_mask_image, write_mask_image
    from lspr_imaging_app.image_tools.mask.module import MaskModule
    from lspr_imaging_app.image_tools.mask_scope import MaskScope
    from lspr_imaging_app.panels.image import mask_file_actions
    from lspr_imaging_app.panels.image.mask_file_actions import MaskPngActions
    from lspr_imaging_app.panels.mask_selection_editor import MaskSelectionEditor
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

RAW = (40, 50)
DRAWN_AT = (0, 500.0)
ON_SCREEN = (1, 600.0)


class _Corrections:
    """Masks move 3 px right from any frame to any later one (stands in for the chromatic + position map)."""

    def warp_mask_between(self, mask: np.ndarray, from_key: tuple[int, float], to_key: tuple[int, float]) -> np.ndarray:
        shift = 3 if to_key > from_key else -3 if to_key < from_key else 0
        return np.roll(mask, shift, axis=1)


class _Panel(QObject):
    image_rendered = pyqtSignal(object, int, float)
    image_cleared = pyqtSignal()
    tool_status_changed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.selection_regions = _Regions()


class _Regions:
    def __init__(self) -> None:
        self.selected: np.ndarray | None = None

    def selected_raw_mask(self, raw_shape: tuple[int, int]) -> np.ndarray | None:
        return self.selected

    def lock_raw_mask(self, raw_shape: tuple[int, int]) -> np.ndarray | None:
        return None

    def region_to_raw(self, region: np.ndarray, raw_shape: tuple[int, int]) -> np.ndarray:
        return region  # no rotation in these tests: displayed = raw


class _Dataset:
    def __init__(self, home: Path) -> None:
        self._home = home

    def raw_plane_shape(self) -> tuple[int, int]:
        return RAW

    def dataset_home(self) -> Path:
        return self._home


class _Scope:
    def __init__(self, scope: MaskScope) -> None:
        self.value = scope

    def scope(self, _frame: object = None) -> MaskScope:
        return self.value


def _drawn() -> np.ndarray:
    plane = np.zeros(RAW, dtype=bool)
    plane[10:20, 10:20] = True
    return plane


class PngActionsTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.folder = Path(self._tmp.name)
        self.mask = MaskModule()
        self.mask.set_mask_change(DRAWN_AT, "persistent", _drawn())
        self.panel = _Panel()
        self.scope = _Scope(MaskScope.PERSISTENT)
        self.actions = MaskPngActions(self.mask, _Dataset(self.folder), self.scope, self.panel, corrections=_Corrections())
        self.messages: list[str] = []
        self.panel.tool_status_changed.connect(self.messages.append)
        self.panel.image_rendered.emit(None, *ON_SCREEN)

    def tearDown(self) -> None:
        self.actions.deleteLater()
        undo_manager.clear()
        self._tmp.cleanup()

    def _save(self) -> Path:
        target = self.folder / "saved.png"
        with patch.object(mask_file_actions.QFileDialog, "getSaveFileName", return_value=(str(target), "")):
            self.actions._on_save()
        return target

    def _load(self, path: Path) -> None:
        with patch.object(mask_file_actions.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            self.actions._on_load()

    def test_save_writes_the_mask_as_it_applies_at_the_frame_on_screen(self) -> None:
        saved = read_mask_image(self._save(), expected_shape=RAW)
        np.testing.assert_array_equal(saved, np.roll(_drawn(), 3, axis=1))  # moved into the frame on screen, not as drawn

    def test_save_then_load_at_the_same_frame_changes_nothing_on_screen(self) -> None:
        path = self._save()
        self.scope.value = MaskScope.INDIVIDUAL
        self._load(path)
        frame, pixels, _scope = self.mask.resolve_mask_source(ON_SCREEN)
        self.assertEqual(frame, ON_SCREEN)
        np.testing.assert_array_equal(pixels, np.roll(_drawn(), 3, axis=1))  # what the frame read before the load

    def test_load_is_one_undo_step_and_says_how_many_pixels(self) -> None:
        loaded = np.zeros(RAW, dtype=bool)
        loaded[0:2, 0:5] = True
        path = self.folder / "other.png"
        write_mask_image(loaded, path)
        self._load(path)
        self.assertTrue(self.messages and "10 px masked" in self.messages[-1] and "Ctrl+Z" in self.messages[-1], self.messages)
        np.testing.assert_array_equal(self.mask.resolve_mask_source(ON_SCREEN)[1], loaded)
        undo_manager.undo()
        self.assertEqual(self.mask.resolve_mask_source(ON_SCREEN)[0], DRAWN_AT)  # back to the inherited persistent mask

    def test_an_empty_file_is_flagged(self) -> None:
        path = self.folder / "empty.png"
        write_mask_image(np.zeros(RAW, dtype=bool), path)
        self._load(path)
        self.assertTrue(self.messages and "masks no pixel" in self.messages[-1], self.messages)


class SelectionEditorMessagesTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.mask = MaskModule()
        self.mask.set_mask_change(DRAWN_AT, "persistent", np.zeros(RAW, dtype=bool))
        for later in ((0, 600.0), (2, 500.0)):
            self.mask.set_mask_change(later, "individual", np.zeros(RAW, dtype=bool))
        self.panel = _Panel()
        self.messages: list[str] = []
        self.scope = _Scope(MaskScope.PERSISTENT)
        self.editor = MaskSelectionEditor(self.mask, _Corrections(), _Dataset(Path(".")), self.panel, self.scope, self.messages.append)
        self.panel.image_rendered.emit(None, *DRAWN_AT)
        self.panel.selection_regions.selected = _drawn()

    def tearDown(self) -> None:
        undo_manager.clear()

    def test_a_persistent_add_says_which_later_frames_it_does_not_reach(self) -> None:
        self.assertGreater(self.editor.apply(subtract=False), 0)
        self.assertIn("2 later frames have an individual mask", self.messages[-1])

    def test_an_individual_add_says_nothing_about_later_frames(self) -> None:
        self.scope.value = MaskScope.INDIVIDUAL
        self.editor.apply(subtract=False)
        self.assertNotIn("later frame", self.messages[-1])

    def test_remove_blob_takes_the_whole_blob(self) -> None:
        self.editor.apply(subtract=False)
        footprint = np.zeros(RAW, dtype=bool)
        footprint[11:19, 11:19] = True  # one pixel short of the blob on every side, as a footprint mapped back can be
        self.assertEqual(self.editor.remove_region(footprint), 100)
        self.assertFalse(self.mask.resolve_mask_source(DRAWN_AT)[1].any())


if __name__ == "__main__":
    unittest.main()

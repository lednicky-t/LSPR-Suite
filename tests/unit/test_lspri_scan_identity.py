"""A ROI number that now names another ROI than the scan file's row of that number (2026-12-19). No Qt, no files.

The case that made it: three masked ROIs were deleted, the ids after them moved down, `scan.h5` kept the old numbers until Update, and "ROI 1041" showed the
deleted ROI's numbers (a spectrum ending at 530 nm, nothing on the other cubes). Covers `analysis/scan_identity.py` (which numbers changed), `pair_scan`
(`changed_identity`: those ROIs, and samples linked to them, are left out with a note) and the Spectra reader's note for a ROI that is left out.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis.reference_pairing import RENUMBERED_NOTE, RENUMBERED_REFERENCE_NOTE, pair_scan
    from lspr_imaging_app.analysis.scan_identity import ids_with_changed_identity
    from lspr_imaging_app.analysis.display_scan import display_scan_of
    from lspr_imaging_app.analysis.scan_store import StoredScan, layout_entry
    from lspr_imaging_app.analysis.scan_view import SpectraRequest, prepare_spectra
    from lspr_imaging_app.analysis.settings import MetricSettings
    from lspr_imaging_app.domain.roi_model import AreaRoi
    from lspr_imaging_app.domain.roi_shapes import Circle
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

import numpy as np  # noqa: E402

N_CUBE, N_WL = 2, 3
WL = (500.0, 510.0, 520.0)


def _roi(roi_id: int, at: int | None = None, role: str = "sample", links: tuple[int, ...] = ()) -> AreaRoi:
    """The ROI with number ``roi_id`` standing at the place of the ROI ``at`` (default: its own place: x = 10 * number)."""
    return AreaRoi(area_roi_id=roi_id, center_x=10.0 * (roi_id if at is None else at), center_y=20.0, shape=Circle(6.0), role=role, reference_roi_ids=links)


def _layout(rois: list[AreaRoi]) -> str:
    border = {"gap_px": 4.0, "thickness_px": 4.0, "enabled": True}
    return json.dumps({"default_border": border, "rois": [layout_entry(r, r.role == "reference") for r in rois]}, indent=1)


def _stored(rois: list[AreaRoi]) -> StoredScan:
    """A scan of ``rois`` (the numbers the scan was made with) whose every value says which ROI it is: the ROI's number."""
    ids = tuple(r.area_roi_id for r in rois)
    shape = (N_CUBE, len(ids), N_WL, 2)
    values = np.empty(shape)
    for k, roi_id in enumerate(ids):
        values[:, k] = 1000.0 + roi_id
    n = np.full(shape, 100, dtype=np.uint32)
    return StoredScan(
        path=Path("memory.h5"), attrs={}, cube_indices=tuple(range(N_CUBE)), roi_ids=ids, wavelength_nm=WL,
        acquired_at_unix_ms=np.zeros((N_CUBE, N_WL), dtype=np.int64), values={"mean": values}, std=np.full(shape, 30.0), n_valid=n, n_nominal=n + 5,
        n_masked=np.zeros(shape, dtype=np.uint32), cell_hash=np.full((N_CUBE, len(ids)), 7, dtype=np.uint64),
        recipe_id=np.ones((N_CUBE, len(ids)), dtype=np.int32), layout_id=np.ones(N_CUBE, dtype=np.int32), layouts={1: _layout(rois)},
    )


def _after_deleting_2() -> tuple[list[AreaRoi], list[AreaRoi]]:
    """(the ROIs the scan was made with: 1, 2, 3, 4; the ROIs now: 1, then old 3 as number 2 and old 4 as number 3)."""
    return [_roi(1), _roi(2), _roi(3), _roi(4)], [_roi(1), _roi(2, at=3), _roi(3, at=4)]


class WhichNumbersChangedTests(unittest.TestCase):
    def test_numbers_that_moved_down_after_a_delete_are_reported_and_the_ones_before_it_are_not(self) -> None:
        scanned, now = _after_deleting_2()
        self.assertEqual(ids_with_changed_identity(_stored(scanned), now), frozenset({2, 3}))

    def test_nothing_changed_nothing_is_reported(self) -> None:
        scanned, _now = _after_deleting_2()
        self.assertEqual(ids_with_changed_identity(_stored(scanned), list(scanned)), frozenset())

    def test_a_reordered_pair_is_reported_both_ways(self) -> None:
        scanned = [_roi(1), _roi(2), _roi(3)]
        swapped = [_roi(1), _roi(2, at=3), _roi(3, at=2)]
        self.assertEqual(ids_with_changed_identity(_stored(scanned), swapped), frozenset({2, 3}))

    def test_a_roi_that_was_moved_or_resized_keeps_its_number_and_is_not_reported(self) -> None:
        scanned = [_roi(1), _roi(2), _roi(3)]
        edited = [_roi(1), AreaRoi(area_roi_id=2, center_x=25.5, center_y=21.0, shape=Circle(9.0)), _roi(3)]  # matches no stored ROI exactly
        self.assertEqual(ids_with_changed_identity(_stored(scanned), edited), frozenset())

    def test_a_roi_added_after_the_scan_is_not_reported(self) -> None:
        scanned = [_roi(1), _roi(2)]
        self.assertEqual(ids_with_changed_identity(_stored(scanned), [_roi(1), _roi(2), _roi(9)]), frozenset())

    def test_a_file_without_a_layout_record_reports_nothing(self) -> None:
        scanned, now = _after_deleting_2()
        stored = _stored(scanned)
        stored.layouts.clear()
        self.assertEqual(ids_with_changed_identity(stored, now), frozenset())

    def test_a_reference_roi_that_moved_is_reported_too(self) -> None:
        scanned = [_roi(1, links=(3,)), _roi(2), _roi(3, role="reference"), _roi(4, role="reference")]
        now = [_roi(1, links=(3,)), _roi(2), _roi(3, at=4, role="reference")]  # old reference 3 was deleted: old 4 is number 3 now
        self.assertEqual(ids_with_changed_identity(_stored(scanned), now), frozenset({3}))


class LeftOutUntilUpdateTests(unittest.TestCase):
    def test_a_renumbered_roi_shows_nothing_instead_of_another_rois_numbers(self) -> None:
        scanned, now = _after_deleting_2()
        stored = _stored(scanned)
        changed = ids_with_changed_identity(stored, now)
        paired = pair_scan(stored, now, changed)
        self.assertEqual(paired.stored.roi_ids, (1,))  # numbers 2 and 3 are left out: their rows are old ROIs 2 and 3 (one of them deleted)
        self.assertEqual(paired.problems[2], RENUMBERED_NOTE)
        self.assertEqual(paired.problems[3], RENUMBERED_NOTE)
        self.assertNotIn(1, paired.problems)

    def test_without_the_check_the_other_rois_row_is_what_would_be_shown(self) -> None:
        scanned, now = _after_deleting_2()
        paired = pair_scan(_stored(scanned), now)  # the old behaviour: rows are looked up by number
        row = paired.stored.roi_ids.index(2)
        self.assertEqual(float(paired.stored.values["mean"][0, row, 0, 0]), 1002.0)  # ROI "2" now carries the deleted old ROI 2's numbers

    def test_the_spectra_reader_says_why_the_roi_is_empty(self) -> None:
        scanned, now = _after_deleting_2()
        stored = _stored(scanned)
        paired = display_scan_of(stored, now, ids_with_changed_identity(stored, now))
        request = SpectraRequest(roi_ids=(2,), cube=1, formula_key="absorbance", metric=MetricSettings())
        (spectrum,) = prepare_spectra(paired, request, reference_notes=paired.problems)
        self.assertEqual(spectrum.values.size, 0)
        self.assertEqual(spectrum.note, RENUMBERED_NOTE)

    def test_a_sample_linked_to_a_renumbered_reference_is_left_out_with_its_own_note(self) -> None:
        scanned = [_roi(1, links=(3,)), _roi(2), _roi(3, role="reference"), _roi(4, role="reference")]
        now = [_roi(1, links=(3,)), _roi(2), _roi(3, at=4, role="reference")]
        stored = _stored(scanned)
        paired = pair_scan(stored, now, ids_with_changed_identity(stored, now))
        self.assertEqual(paired.stored.roi_ids, (2,))  # sample 1's reference is another ROI's: it is left out; sample 2 has no link and stays
        self.assertEqual(paired.problems[1], RENUMBERED_REFERENCE_NOTE)

    def test_an_unpaired_scan_is_still_handed_back_as_it_is_when_no_number_changed(self) -> None:
        scanned = [_roi(1), _roi(2)]
        stored = _stored(scanned)
        self.assertIs(pair_scan(stored, scanned, ids_with_changed_identity(stored, scanned)).stored, stored)

    def test_the_raw_scan_is_never_changed(self) -> None:
        scanned, now = _after_deleting_2()
        stored = _stored(scanned)
        before = stored.values["mean"].copy()
        pair_scan(stored, now, ids_with_changed_identity(stored, now))
        np.testing.assert_array_equal(stored.values["mean"], before)


if __name__ == "__main__":
    unittest.main()

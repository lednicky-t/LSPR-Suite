---
paths:
  - "apps/LSPRi/eva/src/lspr_imaging_app/image_tools/mask/**"
  - "apps/LSPRi/eva/src/lspr_imaging_app/image_tools/mask_*"
  - "apps/LSPRi/eva/src/lspr_imaging_app/panels/feature_map_task.py"
  - "apps/LSPRi/eva/src/lspr_imaging_app/panels/image/mask*"
---

# LSPRi: Mask tab (Scan, Auto mask, Feature map), mask undo

Docs: `docs/auto_transient_scan_and_mask_plan_2026-10-16.md`, `docs/feature_map_as_selection_2026-11-23.md`, `docs/roi_feature_detection_2026-10-29.md` (§12: controls), lifecycle audit `docs/transient_scan_automask_slider_audit_2026-10-17.md`.

- A mask Scan or Auto mask run belongs to the dataset, session and mask it started with.
- **Timeline** (`docs/mask_frame_persistence_2026-12-04.md`): individual = exception for one frame; persistent holds from its frame on in recording order (`frame_order.py`); `whole_cube` = from the start of its cube (a pre-1.21 persistent mask, or one extended with `MaskModule.extend_mask_to_cube_start`, 2026-12-22; no format change). The Scope buttons (`ScopeChoice`) show what the frame / cube has, else the user's choice; only a click (`pick`) converts, `set_scope` never changes data.
- Mask pointers (`MaskPointersModule`) are cosmetic, never a mask. Auto mask turns standing pointers into masks as **one undo step**. Only border-sitting, going-nowhere objects are `artefact` (never masked); a particle that arrives and rests is masked.
- Feature map (`image_tools/mask/feature_map.py`, `panels/feature_map_task.py`) uses **no ROIs and never the mask**: moving ROIs keeps its result; new rotation / crop / chromatic model drops it. Averages cubes, no background flattening. `prepare` (slow, processes) and `score` (limits, ~2 s) stay separate: limits out of `prepare` (`stage_a_key`). Faint dirt is found, not masked by default.
- **Kinds and margin are not search settings**: ribbon row, act on a finished result (`FeatureMapTask.set_kinds` / `set_margin`; margin regrown on a thread; the run's selection follows while untouched). New "what to add" controls stay out of `prepare` / `score`; search settings stay off the ribbon row.
- **`MaskModule` undo**: Mask-row commands, the Auto mask batch (`set_mask_changes`) and every edit (`apply_candidate`, Load PNG `load_mask`, via `_commit_edit`) are undoable (Load since 2026-12-16, maintainer). Clearing all masks, session load and the plain setter `set_mask_change` (tests, set-up) are not, so every entry carries a version token and is skipped with a message if the mask changed since. Masks stored compressed (`MaskChange`; `.mask` read-only). **Don't make clearing masks undoable without checking in.**
- **Selection -> raw pixels** (`preprocess.area_selection_to_raw`, 2026-12-16): a raw pixel the display draws takes what is shown there (`transform.raw_pixels_drawn`, the display's rounding), one no displayed pixel draws is pulled: no holes under a rotation, and Selection from mask -> Replace gives the mask back. Remove blob grows the footprint one pixel over mask pixels (`raster_tools.blob_in_mask`). A mask saved as PNG is the mask as it applies at the frame on screen. (`docs/mask_tab_audit_2026-12-16.md`)

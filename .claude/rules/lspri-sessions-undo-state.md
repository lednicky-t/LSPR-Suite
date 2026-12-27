---
paths:
  - "apps/LSPRi/eva/src/lspr_imaging_app/storage/**"
  - "apps/LSPRi/eva/src/lspr_imaging_app/undo/**"
  - "apps/LSPRi/eva/src/lspr_imaging_app/panels/ui_state.py"
  - "apps/LSPRi/eva/src/lspr_imaging_app/app_rewrite.py"
  - "apps/LSPRi/eva/src/lspr_imaging_app/threaded_task.py"
  - "apps/LSPRi/eva/src/lspr_imaging_app/app_wiring/session.py"
  - "apps/LSPRi/eva/src/lspr_imaging_app/panels/session_prompts.py"
  - "apps/LSPRi/eva/src/lspr_imaging_app/atomic_files.py"
---

# LSPRi: sessions, autosave, undo / redo, remembered UI state

## Sessions

A **dataset** (raw images + metadata) is never written. A **session** is one reproducible working copy of everything derived (ROIs, masks, settings, `analysis/scan.h5`); `storage/session_coordinator.py` knows the active one.

- **Autosave never writes on the GUI thread.** The GUI thread runs `prepare_session` (copies live module objects into plain data; must not move to the worker); one `threading.Thread` runs `SessionWriter.write`. `flush()` waits for disk, `set_root()` doesn't: code reading a session folder back calls `autosave.wait_until_written(root)`. A new session field goes through `prepare_session`, never read live by the writer. (`docs/session_autosave_blocking_analysis_2026-10-17.md`)
- **Autosave waits for running tasks** (2026-11-26): when the debounce elapses while the `TaskIndicator` has a running task (`SessionAutosave.set_busy_check(task_indicator.has_running)`), the save re-checks every 0.5 s, at most `MAX_HOLD_S` (60 s), then goes ahead. `flush()` / `set_root()` (quit, dataset switch) never wait. A new long task must report to the indicator (it does anyway: rule in `lspri-panels-wiring.md`), or it is not waited for. Why: capture (GUI thread, 0.2-0.7 s) + the write (holds the interpreter lock ~0.7 s) landed inside Sensorgram runs and cost them 1-2 s (`docs/scan_check_and_fit_speed_2026-11-26.md`).
- **Loading never reads on the GUI thread.** `active_session_changed` -> `restore` blanks the modules and starts `SessionLoadTask`; **autosave stays off for that root until the load is applied**, and stays off after a failed / cancelled load (never write blank over saved). Code that opens a dataset then reads session state waits for the load (tests: `_settle()` in `test_lspri_rewrite_session_autosave.py`). Shared thread / signal / Cancel wrapper: `threaded_task.py` `ThreadedTask`. (`docs/session_load_off_gui_thread_2026-10-22.md`)
- **Recent / Find Sessions** (2026-12-03, `docs/recent_and_find_sessions_2026-12-03.md`): to open a session of a dataset that is not loaded, go through `FileMenu.open_session` (it leaves the wish with `SessionCoordinator.open_on_next_bind`). `dataset/session_search.py` only reads; a new fact about a session is read from `session.json` there, never by loading the session.
- **Save / load safety** (2026-12-17, `docs/session_save_load_audit_2026-12-17.md`):
  - every file write goes through `atomic_files.py` (fsync, then rename); never `write_text` / `cv2.imwrite` to a final name.
  - A lenient reader that leaves something out **logs a WARNING**: `session.LoadNotes` collects them as `SessionState.load_notes`, the load task keeps `session_as_read_<time>.json`, the user is told. A silent skip is a bug.
  - `SessionCoordinator` never raises into a slot (failures -> `failed`); no session = modules blanked (`restore(None)`), never the previous session left in place.
  - `.session.lock` (`storage/session_lock.py`): one running app per session; a held one asks (new / read-only / take over for another computer).
  - Editing is paused while a session loads (`on_loading` -> `panels/session_prompts.SessionPrompts`); a new menu that changes session state while a load runs joins its gated menus.
  - Autosave off always carries a reason (`set_root(enabled=False, reason=...)`), shown as the lasting "Session not saved" mark; the window's close asks when edits are unsaved.
  - New metadata for the loaded dataset is `DatasetModule.metadata_changed`, **not** `dataset_loaded` (which means a new dataset: session restore, scan stop). A subscriber that shows or uses metadata connects to both.
- **Pixel grid** (2026-12-25, `docs/measured_area_reader_crop_2026-12-25.md`): the readers hand out a dataset's `pixel_grid.PixelGrid` (an export's measured window, without padding); a session records the grid its positions are counted in (schema 1.26) and is moved once on load when it differs (`storage/session_grid.move_session`, copy kept). Code that writes a session stamps the grid. A new `SessionState` field goes into `session_grid.MOVED_FIELDS` (and is moved) or `UNMOVED_FIELDS`; a test fails otherwise.
- New sessions start blank; the exceptions are the export's Session carry (`storage/session_carry.py`, `docs/session_carry_export_2026-10-22.md`) and File > Import > Session Package (`storage/session_package.py`, `docs/packages_2026-12-15.md`, approved 2026-12-15).

## Undo / redo

- One shared `undo.undo_manager` (design: `undo/manager.py` docstring). Each mutating command pushes one `FunctionCommand` (label + `undo()`/`redo()` closures over its own state), not a deep clone. `begin_batch(label)` / `end_batch()` merge a gesture; `UndoManager` does nothing while a batch is open.
- **A listener that pushes its own command in answer to a change** (`RoiGeometrySync`: rotation -> ROI move) does nothing while `undo_manager.replaying` (the replayed step already holds it; otherwise ROIs moved twice, 2026-12-16), and the command that triggers it runs in `undo_manager.step(label)` (joins an open batch) so both are one step.
- **`SelectionModule` (ROI / cube selection) is never undoable. `AreaSelectionModule` is**: one step per change; `reset()` (rotate / flip / crop) is not a step and voids older steps (version token). Picking a tool is not a step.
- UI: Edit -> Undo / Redo, Ctrl+Z, Ctrl+Y / Ctrl+Shift+Z (`app_rewrite._wire_edit_menu`). Wired: `RoiToolbox`, `GeometryModule`, `ChromaticModule`, `BackgroundModule`, `AreaSelectionModule`, `MaskModule` (`lspri-mask.md`), `FrameRolesModule`, `ReferenceFrameModule` (Set / Find reference; a session load is not a step), `ExperimentPlanModule` (plan-step edits; drags batch in `panels/sensorgram/plan_actions.py`).

## Remembering UI state

- Every user-changeable control is remembered unless the maintainer says otherwise: `ui_state.bind("area/name", widget)` (`panels/ui_state.py`; store passed as optional `ui_state` or via `restore_ui_state(store)`); non-widget state via `store.get` / `store.set`.
- **The app settings file is written off the GUI thread**: `app_rewrite.main` passes `BackgroundSettingsFile.save` (`storage/app_settings.py`; bytes built on the GUI thread, written by one thread, newest wins, `close()` at quit waits 5 s). Never call `save_app_settings` from app code (it writes on the calling thread; tests and tools only). (`docs/settings_write_off_gui_thread_2026-12-27.md`)
- A hand-wired value = one row in `storage/ui_state_keys.py` + its wiring in `app_rewrite.py`, **never a new `AppSettings` field** (`AppSettings` = last dataset, theme, layout, presets, `ui_state`).
- Per-dataset state (highlight range, manual reference frame, fixed display range) is saved with the dataset folder. Armed canvas tools and the area-selection mode are deliberately not restored.

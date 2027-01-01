---
paths:
  - "apps/LSPRi/eva/src/lspr_imaging_app/analysis/scan*"
  - "apps/LSPRi/eva/src/lspr_imaging_app/analysis/frame_reduce*"
  - "apps/LSPRi/eva/src/lspr_imaging_app/analysis/reference_pairing*"
  - "apps/LSPRi/eva/src/lspr_imaging_app/analysis/display_scan*"
  - "apps/LSPRi/eva/src/lspr_imaging_app/analysis/tasks*"
  - "apps/LSPRi/eva/src/lspr_imaging_app/analysis/reduction*"
  - "apps/LSPRi/eva/src/lspr_imaging_app/analysis/provenance*"
  - "apps/LSPRi/eva/src/lspr_imaging_app/analysis/query*"
  - "apps/LSPRi/eva/src/lspr_imaging_app/analysis/worker*"
  - "apps/LSPRi/eva/tools/**"
---

# LSPRi: scan (analysis step 1), stored numbers

Docs: `docs/analysis_redesign_plan_2026-10-19.md` §15-17, `docs/spectra_analysis_methods.md`, `docs/roi_shapes_and_linking_plan_2026-11-18.md`. ROI shapes / rims: `lspri-roi-model.md`.

## Cell hash and stored numbers

- **Bump `SCAN_ALGORITHM_VERSION` when a change can alter a stored number** (a change to the background estimate alone: `scan_fingerprint.BACKGROUND_METHOD_VERSION`, which makes stale only cells computed with removal on; with removal off the recipe holds the fixed `BACKGROUND_OFF_RECIPE`). The working field (`corrections/field_of_view.py`: the border not every wavelength of the cube sees, left out of the estimate with "Exclude mask" on) has its own `FIELD_OF_VIEW_VERSION`, in the recipe only with removal and "Exclude mask" on; scan, `compute_cell` and the Image panel build it from the same frames (`WorkingField.of(frame affine, cube's spectral affines)`).
- The staleness check hashes only the cubes holding a cell of the current recipe (`scan_store.cubes_to_hash`, the file's per-recipe `digest` attribute); that is exact only while the recipe digest is an input of every cell hash. The previous-formula pass runs only where the two formulas can differ (`scan_fingerprint.previous_formula_is_the_same`). Existing stamps are pinned by `tests/unit/test_lspri_scan_check_process.py` (`CellHashFormulaTest`): a changed hash formula needs old-stamp recognition, as `stamped_by_previous_formula` does (`docs/startup_staleness_check_cost_2027-01-01.md`).
- Keep "same hash => same numbers" (`tests/unit/test_lspri_scan_local_mask_keys.py`). Anything that makes one ROI's pixels depend on another ROI goes into `frame_reduce.local_roi_keys` and `ring_reach_matrix` (shared with `build_subset_layout`; `scan_neighbours` uses the same `ring_reaches`). The hash falls back to whole layout / whole mask when background removal uses ROIs or masks (`masks_are_global`), with no mask resolver, and for free-form ROIs.
- Circle ring radii come only from `roi_shapes.ring_radii` (the hash holds float64 bytes: one ulp makes a cell stale). Circle pixels / numbers / radii are pinned bit for bit by `tests/unit/test_lspri_scan_circle_golden.py`; only `golden_rois()` may change, a moved pin needs the maintainer.
- Never remove `stamped_by_previous_formula` recognition (`ScanStore.restamp`) without a migration (old files would rescan every masked cube).
- Scan file schema `lspri_scan` 1.2: `mean` / `std` stored float32 (read back float64 by `read_scan`), per-cube arrays shuffle + gzip 1, persisted free space (readers need HDF5 1.10+); a 1.1 file is converted once by `prepare` (hashes kept), a 1.0 file is replaced by a rescan. Comparing file content with a fresh scan: compare with the float32 rounding (`as_stored`), still bit for bit (`docs/scan_file_compression_2026-12-23.md`).

## Sample / reference

- A reference ROI is scanned as one region (pixels in the `SAMPLE` column, no ring, minus every sample ROI's pixels). Pairing is decided **afterwards on stored numbers** (`analysis/reference_pairing.py`: linked references pooled by pixel, else the ring, else none), so link / unlink needs no scan.
- **`ScanResultsModule.stored()` is the display's view** (`analysis/display_scan.DisplayScan`: one row per sample ROI, `mean` plus flags, built by streaming the file block by block; `std` / counts per cube through `cube_detail`, which refuses a cube rewritten since (`ScanFileChanged`); the pairing is planned once per file (`reference_pairing.plan_pairing`) and each block paired on a small pool while the next is read, each block writing only its own cubes: the view is the same at any thread count, pinned by `tests/unit/test_lspri_display_scan.py`); `_file` is the file's header (`ScanHeader`: axes, cell hashes) for the staleness check only. The raw file is never held in memory whole (`docs/scan_results_memory_design_2026-12-23.md`). Role is in the hash only for reference ROIs.
- **Any ROI list that feeds a calculation (Spectra, Sensorgram, step table, groups, Signal map, S_bulk) comes from `RoiToolbox.sample_ids(ids)`.**

## Threads, files, workers

- Finished cubes are written by `scan_store.ScanWriter` (own thread), never by the result-collecting thread. One compressed chunk per cube; `write_batch` never writes outside its batch.
- **A run that saves to `scan.h5` holds no whole-run arrays**: each cube's `scan_arrays.CubeNumbers` go to the writer (bounded queue, `MAX_QUEUED`) and are dropped once written (whole-run arrays were ~16 GB at 3,754 ROIs x 2,921 cubes). `ScanArrays` only for a run without a file (tests, tools); `on_result` gets `None` after a saving run. Loaded results: only the compact display view (above).
- **Every opening of `scan.h5` goes through `scan_store._open` / `scan_file_access`** (one re-entrant lock per file): HDF5 refuses to open for writing while the same process has it open for reading. Per-cube arrays are read through `scan_chunks.read_rows` (raw chunks unpacked on a few threads; same bytes as h5py, pinned by `tests/unit/test_lspri_scan_chunks.py`): a new per-cube array read for the display uses it too.
- After a load the staleness check starts from the header while the view is built; its answer is held until the view is shown and redone when the view's cell hashes differ (`ScanResultsModule._pending_check`).
- **Room before a run** (`analysis/scan_disk_space.py`, 2026-12-23): `ScanTask` bounds what the run adds (`ScanStore.bytes_to_add`: compressed chunks at their largest size, every time they are written) and refuses without that + `SPARE_BYTES` free; a failure on a full drive is `ScanDiskFull`, shown as is. A new big per-cube array is counted automatically (any chunked array with the cube axis first).
- `snapshot_source` runs on the GUI thread, everything else off-thread (`scan_jobs.py`). Partial OME-Zarr reads are bit-identical to whole-plane reads (`ScanSettings.partial_reads` turns them off). Known bottleneck (later): CRC32C of every shard index (ideas above `_SHARD_INDEX_CACHE_SHARDS` in `plane_reader.py`).
- The app always keeps a warm pool (Performance mode, set by `main()` only; a bare `ScanTask` and test windows stay Normal, so tests start no workers); ~150 MB per idle worker, closed after `IDLE_CLOSE_SECONDS` without a scan and woken by an out-of-date change (`ScanTask.wake_pool`); workers exit when the app is gone (`scan._start_parent_watch`). The UI has one Update button (click = only stale cells; right-click menu = Complete scan); no mode control since 2026-12-04.
- **Tools that build app modules (`tools/analysis_stage_timing.py` `build_modules`) keep autosave suspended** (a script once saved into the real session).

## Analysis rules

- A scan runs **only** on explicit action (Update, Complete scan); selection or navigation never computes ("not yet analyzed"). With ROIs selected both cover those only, plus their linked references (`analysis/scan_scope.py`), plus the ROIs the selected ones' edit put out of date (`analysis/scan_neighbours.py`; only those rows are written); with none selected, all. **Out-of-date marks are per ROI**: a display asks `ScanResultsModule.stale_cubes(its ROI ids)` / `stale_rois`, never the whole-cube answer for a subset. Ticked "Follow the cube range" limits both to the Range's cubes through `ScanTask.start(compute_cubes=)`, never `cubes=` (that restricts the plan, so a changed ROI list would drop the other cubes' results); the wavelength range is never applied to a scan.
- **An added, deleted or reordered ROI keeps the other ROIs' numbers**: a cell is carried into the new file only when its stored hash, remade under the old id and row, matches (`analysis/scan_carry.py`); never carry by geometry or id alone (`docs/scan_selection_and_carry_2026-12-04.md`).
- Any change to a cell's inputs recomputes that cell; no materiality or pixel-selection comparison.
- Formula, Fit method, Metric settings are **never** stored or put in provenance; recomputed live. One approved exception (2026-11-28): the Sensorgram's fitted traces have a **disk copy** `sensorgram_traces.npz` beside `scan.h5` (`analysis/trace_disk_cache.py`): a start-up speed-up only, one scan and one setup, traces used only when `scan_trace.scan_fingerprint` (`DisplayScan.content_key`: file schema, axes, cell hashes, method, pairing) and the setup (incl. the fit modules' source hash) are equal; `scan.h5` is untouched. A change outside the hashed fit modules that alters a trace needs `CACHE_VERSION` bumped.
- One `scan.h5` per session (`analysis/scan_store.py`).
- `analysis/tasks.compute_cell`, `provenance.py`, `reduction.py` are the independent **reference implementation** the scan is checked against (inputs: `tools/reference_inputs.py`).
- Fractional pixel weighting is built (`rasterize_fractional`, weighted reductions) but **not wired** (tests only): `compute_cell` still uses binary `rasterize_sample`/`rasterize_reference`. A weighted reduction must equal the unweighted one when all weights are equal.
- Qt-free modules (`tasks`, `provenance`, `reduction`, `roi/rasterize`) test with zero Qt / dataset; contract `lspri-science-no-qt` in `.importlinter` (add new pure modules there).

## ROI position tuning (retired 2026-11-30)

- The lattice / compass search ranked by S/N, its crosses overlay and Accept were **removed** (git tag `roi-tuning-final` in the eva repository): on the real LbL session the S/N picks were not reproducible, the placed ROIs were within ~0.2 px of their blobs, and the spectrum amplitude that does follow the overlap is available from the image without a scan. Record: `docs/roi_tuning_objective_vs_blob_2026-11-30.md`. Only `panels/image/tuning_tab.py` stays (an empty "Position tuning" section, **not attached** to the ROIs tab since 2026-12-01; its docstring says how to attach it), as the home of a method that centres a ROI from the image (planned: an edge-based centre, and an edge-based seed refinement for Find*).
- *Tune toggle / pixel cache / preview* stays **shelved** (`docs/single_roi_tuning_design_2026-10-28.md`).

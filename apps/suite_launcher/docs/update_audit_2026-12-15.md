# Suite Launcher and update audit, 2026-12-15

Read-only audit of the launcher, the release pipeline and the in-place updater, focused on LSPRi eva.
Checked against the published release `v0.2.366` (downloaded and inspected; the portable GUI was not driven).

## Works

- Release pipeline: every submodule bump on `main` auto-bumps `version.py`, tags it and publishes a zip (`.github/workflows/auto-release.yml`, `_build-and-publish.yml`); recent runs all succeeded.
  The zip contains the current LSPRi eva source (0.5.0).
- Update check / download / swap: the check runs off the GUI thread; truncated downloads are detected (`updater.py` `download_release`).
  The folder swap is all-or-nothing with rollback (`updater/updater_main.py` `swap_in_place`); it refuses while hub-launched apps are running.
- User settings live in `platformdirs.user_config_dir("lspr-suite")` and in QSettings, outside the folder the update replaces, so an update does not delete them.
- Launcher tests: 66 pass (`test_*launcher*.py`, `test_updater*.py`).

## Broken: LSPRi eva cannot start from the portable bundle

1. `targets.py` LSPRi eva `python_candidates` looks only in `apps/LSPRi/eva/.venv`, which the bundle never has.
   `resolve_python()` then falls back to `sys.executable`. In the frozen build that is `LSPR Suite Launcher.exe`, so the launcher starts itself; the single-instance guard swallows it.
   From source it works only because `sys.executable` happens to be the suite `.venv` Python.
2. The LSPRi eva target has no `extra_paths`. The bundled `.venv` has `__editable__.*.pth` files that point at the CI machine (`D:\a\LSPR-Suite\LSPR-Suite\packages\...`).
   Test: bundled `python.exe`, cwd `apps/LSPRi/eva`, no PYTHONPATH gives `ModuleNotFoundError: lspr_ui` (same for `lspr_core` and `lspr_io`).
   With the sLSPR-acq-style PYTHONPATH, all imports succeed.
3. The Start-menu shortcut for LSPRi eva (`start_menu_shortcuts.py`) uses the same `resolve_python()`. A shortcut cannot carry PYTHONPATH, so fixing `targets.py` alone does not fix the shortcut.

Fix (built 2026-12-15):
- `portable_package_links.py`, run by `build_portable.ps1` after pip: rewrites the `.pth` lines into relative paths to the bundle's own copies (Python resolves relative `.pth` lines against site-packages).
  It stops the build if a link cannot be made portable, then checks with `python -I` (PYTHONPATH ignored) that all 9 Suite packages resolve inside the bundle. This fixes launcher and shortcuts alike.
- `targets.py` LSPRi eva: the suite `.venv` added as last Python candidate, plus `extra_paths` for lspr_ui / lspr_core / lspr_io.
- Tests: `tests/unit/test_portable_package_links.py` (includes a real `site.addsitedir` run), `test_lspri_eva_runs_on_the_suite_python_with_the_shared_packages` in `tests/integration/test_launcher.py`.
- Verified on the real v0.2.366 zip: before, `lspr_ui` and `lspr_imaging_app` were not found; after, all 9 resolve and `lspr_imaging_app.app_rewrite` imports with no PYTHONPATH.
  The first import after an unzip took about 30 s, later ones 3-4 s (see "Slow first launch" below).
- The full `build_portable.ps1` was not run locally (parse check only); the next CI release exercises it.

## Smaller findings

- `updater_main.py` `run_update`: a leftover `lspr_update_extracted` folder from an interrupted earlier update is not cleared before extracting, so stale files could merge into the new version.
- `Updater.exe` itself is never replaced by an update (only the launcher folder is swapped).
- The running-app check only knows apps started from this hub; an app started from a Start-menu shortcut (or its helper processes) makes the swap fail. It rolls back safely, but the message does not say why.
- No checksum check of the downloaded zip (HTTPS only).
- `auto-release.yml` has no `concurrency:` group; two pushes close together can race on the version bump.
- The per-app card compares with the app repo's own latest tag: LSPRi eva is 0.5.0 locally, but its latest release is v0.4.0, so the card says "up to date" even though 0.5.0 was never tagged (informational by design).

## Slow first launch after an unzip (measured 2026-12-15; checked-hash added)

LSPRi eva's module import, bundled Python, fresh `zipfile.extractall` (what Updater.exe does); one run per row, so the numbers are rough:

| Variant | First import | `.pyc` rewritten | Later imports |
|---|---|---|---|
| A, v0.2.366 as released | 30.5 s, 29.6 s | ~1,820 | 3.7 s |
| C, `compileall -f --invalidation-mode checked-hash`, re-zipped, fresh unzip | 30.5 s, 21.8 s | 0 | 4.5 s |

- Cause 1, confirmed: `zipfile.extractall` does not keep file times, so every timestamp-based `.pyc` looks stale and Python recompiles (~1,820 files). Hash-based `.pyc` stops that.
  It needs `-f`: without it, compileall skips the standard-library modules that its own process just imported and refreshed.
- Cause 2, the larger one, not proven: the first read of thousands of newly written files (Windows Defender real-time scanning is on on this PC). A build step cannot change that.
- Trade-off of checked-hash: saves about 0-8 s once per install or update, but costs about 0.5-0.8 s on every launch (Python hashes each source file); the zip grows 564 -> 580 MB and the build takes ~50 s longer.
  `unchecked-hash` has no per-launch cost, but a `.py` edited inside the bundle would then be silently ignored.
- Maintainer chose checked-hash (2026-12-15): `build_portable.ps1` runs `compileall -q -f -j 0 --invalidation-mode checked-hash` over `.venv\Lib`, `apps` and `packages` as its last Python step, and stops the build if it fails.
  On the v0.2.366 contents it exits 0 (one pywin32 test-file SyntaxWarning) and leaves 7,992 checked-hash `.pyc`.
  The only 3 timestamp ones are `.venv\Scripts` command helpers (`jp`, `pywin32_postinstall`, `pywin32_testall`), which no app imports.

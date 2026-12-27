"""Put an app's own source folder, then the shared packages, at the front of ``sys.path`` (each app's ``run.py`` calls this).

**Front, even when already present.** Every app has a top-level ``main.py``, and the project's environment installs every app in editable
mode, so all their ``src`` folders are already on ``sys.path`` in an order nobody chose (singleLSPR Acquisition's came before LSPRi
Evaluation's). A folder left where it was let ``from main import run`` in one app's ``run.py`` load another app's ``main.py``. So each
folder is moved to the front, and any other spelling of it (case, slashes, ``..``) is taken out.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SHARED_SRC_DIRS = [
    REPO_ROOT / "packages" / "lspr_ui" / "src",
    REPO_ROOT / "packages" / "lspr_core" / "src",
    REPO_ROOT / "packages" / "lspr_io" / "src",
]


def _same_folder(entry: str) -> str:
    return os.path.normcase(os.path.abspath(entry)) if entry else entry


def bootstrap_app_environment(app_src_dir: str | Path, extra_src_dirs: Iterable[str | Path] = ()) -> None:
    """``sys.path`` starts with the app's folder, then `extra_src_dirs`, then the shared packages, in that order."""
    paths = [REPO_ROOT / Path(app_src_dir)]
    paths.extend(REPO_ROOT / Path(extra) for extra in extra_src_dirs)
    paths.extend(SHARED_SRC_DIRS)
    for path in reversed(paths):
        path_str = str(path)
        key = _same_folder(path_str)
        sys.path[:] = [entry for entry in sys.path if _same_folder(entry) != key]
        sys.path.insert(0, path_str)

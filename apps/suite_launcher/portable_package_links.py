"""Make the portable bundle's links to the Suite's own packages work on any PC.

`pip install -r requirements.txt` installs the Suite's packages (lspr_ui, lspr_core, the apps, ...) as
editable installs: each one is a small `__editable__.<name>.pth` file in site-packages holding the
*absolute* path of its source folder on the machine that ran the build, e.g.
`D:\\a\\LSPR-Suite\\LSPR-Suite\\packages\\lspr_ui\\src` on GitHub's build runner. That folder does not
exist on a user's PC, so without a PYTHONPATH set by the launcher the package cannot be imported
(found 2026-12-15: LSPRi eva and its Start-menu shortcut failed with `No module named 'lspr_ui'`,
docs/update_audit_2026-12-15.md).

Python also accepts *relative* lines in a .pth file, taken relative to the site-packages folder that
holds it (standard library `site.addpackage`). This script rewrites every line that points into the
build checkout to the matching copy inside the bundle, written relative to site-packages, so the
links move with the folder wherever it is unzipped. Anything it cannot make portable stops the build.

Usage (build_portable.ps1 runs both, with the bundled python.exe):
    python portable_package_links.py relativize <site-packages> <build root> <bundle root>
    python -I portable_package_links.py check <bundle root> <module> [<module> ...]

Standard library only: it runs in the freshly copied bundled Python.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def _is_within(path: Path, folder: Path) -> bool:
    """Case-insensitive on Windows, like the file system."""
    path_text = os.path.normcase(os.path.abspath(path))
    folder_text = os.path.normcase(os.path.abspath(folder))
    return path_text == folder_text or path_text.startswith(folder_text.rstrip("\\/") + os.sep)


def _is_path_line(line: str) -> bool:
    """A .pth line that names a folder (not blank, not a comment, not an `import ...` statement)."""
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("#") and not stripped.startswith(("import ", "import\t"))


def relativize_pth_files(site_packages: Path, build_root: Path, bundle_root: Path) -> list[tuple[Path, str, str]]:
    """Rewrite absolute .pth lines that point into *build_root* to paths relative to *site_packages*.

    Returns (pth file, old line, new line) for every line changed. Raises RuntimeError, and changes
    nothing, if any absolute line cannot be made portable: one that points outside both the build
    root and the bundle, or whose copy inside the bundle does not exist.
    """
    changes: list[tuple[Path, str, str]] = []
    new_texts: dict[Path, str] = {}
    problems: list[str] = []
    for pth_file in sorted(site_packages.glob("*.pth")):
        lines = pth_file.read_text(encoding="utf-8").splitlines()
        new_lines: list[str] = []
        for line in lines:
            stripped = line.strip()
            if not _is_path_line(line) or not os.path.isabs(stripped):
                new_lines.append(line)
                continue
            path = Path(stripped)
            if _is_within(path, bundle_root):
                target = path
            elif _is_within(path, build_root):
                target = bundle_root / Path(os.path.abspath(path)).relative_to(os.path.abspath(build_root))
            else:
                problems.append(f"{pth_file.name}: {stripped} is outside the build checkout and the bundle")
                continue
            if not target.is_dir():
                problems.append(f"{pth_file.name}: {stripped} has no copy in the bundle (expected {target})")
                continue
            relative = os.path.relpath(target, site_packages)
            new_lines.append(relative)
            changes.append((pth_file, stripped, relative))
        new_texts[pth_file] = "\n".join(new_lines) + "\n"
    if problems:
        raise RuntimeError("Cannot make these package links portable:\n" + "\n".join(problems))
    for pth_file, _old, _new in changes:
        pth_file.write_text(new_texts[pth_file], encoding="utf-8")
    return changes


def modules_outside_bundle(bundle_root: Path, modules: list[str]) -> list[str]:
    """Names of *modules* that cannot be found, or are found outside *bundle_root*, as text lines."""
    problems: list[str] = []
    for name in modules:
        spec = importlib.util.find_spec(name)
        origin = None if spec is None else (spec.origin or next(iter(spec.submodule_search_locations or []), None))
        if origin is None:
            problems.append(f"{name}: not found")
        elif not _is_within(Path(origin), bundle_root):
            problems.append(f"{name}: found outside the bundle at {origin}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) == 4 and argv[0] == "relativize":
        site_packages, build_root, bundle_root = (Path(arg) for arg in argv[1:])
        for pth_file, old, new in relativize_pth_files(site_packages, build_root, bundle_root):
            print(f"{pth_file.name}: {old} -> {new}")
        return 0
    if len(argv) >= 3 and argv[0] == "check":
        problems = modules_outside_bundle(Path(argv[1]), argv[2:])
        if problems:
            print("Packages the bundled Python cannot import from the bundle:\n" + "\n".join(problems), file=sys.stderr)
            return 1
        print(f"All {len(argv) - 2} packages resolve inside the bundle.")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

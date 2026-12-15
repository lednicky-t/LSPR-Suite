"""`apps/suite_launcher/portable_package_links.py`: the portable bundle's links to the Suite's own packages.

Found 2026-12-15 (apps/suite_launcher/docs/update_audit_2026-12-15.md): the released bundle's editable-install
.pth files held the build runner's absolute paths (D:\\a\\LSPR-Suite\\...), so LSPRi eva could not import lspr_ui
on any other PC. Pure file work, standard library only, no Qt."""

from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._paths import REPO_ROOT

SCRIPT = REPO_ROOT / "apps" / "suite_launcher" / "portable_package_links.py"


def _load():
    spec = importlib.util.spec_from_file_location("portable_package_links", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _layout(tmp: Path) -> tuple[Path, Path, Path]:
    """A build checkout with a bundle inside it, as build_portable.ps1 makes (dist/... under the suite root)."""
    build_root = tmp / "build checkout"
    bundle_root = build_root / "dist" / "LSPR-Suite-Portable" / "LSPR Suite Launcher"
    site_packages = bundle_root / ".venv" / "Lib" / "site-packages"
    site_packages.mkdir(parents=True)
    for relative in ("packages/lspr_ui/src/lspr_ui", "apps/LSPRi/eva/src/lspr_imaging_app"):
        (build_root / relative).mkdir(parents=True)
        copy = bundle_root / relative
        copy.mkdir(parents=True)
        (copy / "__init__.py").write_text("", encoding="utf-8")
    return build_root, bundle_root, site_packages


@unittest.skipUnless(SCRIPT.is_file(), "the Suite Launcher is not in this checkout")
class RelativizeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = _load()

    def test_build_paths_become_relative_links_that_python_resolves_to_the_bundle_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_root, bundle_root, site_packages = _layout(Path(tmp))
            (site_packages / "__editable__.lspr_ui-0.1.1.pth").write_text(
                str(build_root / "packages" / "lspr_ui" / "src") + "\n", encoding="utf-8"
            )
            (site_packages / "__editable__.lspr_imaging_evaluation-0.5.0.pth").write_text(
                str(build_root / "apps" / "LSPRi" / "eva" / "src") + "\n", encoding="utf-8"
            )

            changes = self.module.relativize_pth_files(site_packages, build_root, bundle_root)

            self.assertEqual(len(changes), 2)
            for pth_file in site_packages.glob("*.pth"):
                line = pth_file.read_text(encoding="utf-8").strip()
                self.assertFalse(os.path.isabs(line), line)
                self.assertNotIn("build checkout", line.replace("..", ""))
            # Python's own .pth handling (site.addsitedir), in a separate interpreter with PYTHONPATH ignored (-I):
            # the relative lines must land on the copies inside the bundle.
            result = subprocess.run(
                [sys.executable, "-I", "-c",
                 "import site, sys; site.addsitedir(sys.argv[1]); print('\\n'.join(sys.path))", str(site_packages)],
                capture_output=True, text=True, check=True,
            )
            entries = {os.path.normcase(os.path.normpath(entry)) for entry in result.stdout.splitlines()}
            for relative in ("packages/lspr_ui/src", "apps/LSPRi/eva/src"):
                self.assertIn(os.path.normcase(os.path.normpath(bundle_root / relative)), entries)

    def test_import_lines_comments_and_relative_lines_are_left_alone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_root, bundle_root, site_packages = _layout(Path(tmp))
            text = "# .pth file for the PyWin32 extensions\nwin32\nwin32\\lib\nimport pywin32_bootstrap\n"
            pth_file = site_packages / "pywin32.pth"
            pth_file.write_text(text, encoding="utf-8")

            self.assertEqual(self.module.relativize_pth_files(site_packages, build_root, bundle_root), [])
            self.assertEqual(pth_file.read_text(encoding="utf-8"), text)

    def test_a_link_outside_the_checkout_stops_the_build_and_changes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_root, bundle_root, site_packages = _layout(Path(tmp))
            good = site_packages / "__editable__.lspr_ui-0.1.1.pth"
            good_text = str(build_root / "packages" / "lspr_ui" / "src") + "\n"
            good.write_text(good_text, encoding="utf-8")
            (site_packages / "elsewhere.pth").write_text(str(Path(tmp) / "somewhere else") + "\n", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "outside the build checkout"):
                self.module.relativize_pth_files(site_packages, build_root, bundle_root)
            self.assertEqual(good.read_text(encoding="utf-8"), good_text)

    def test_a_package_missing_from_the_bundle_stops_the_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_root, bundle_root, site_packages = _layout(Path(tmp))
            (site_packages / "__editable__.lspr_core-0.1.0.pth").write_text(
                str(build_root / "packages" / "lspr_core" / "src") + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "no copy in the bundle"):
                self.module.relativize_pth_files(site_packages, build_root, bundle_root)


@unittest.skipUnless(SCRIPT.is_file(), "the Suite Launcher is not in this checkout")
class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = _load()

    def test_modules_are_reported_when_missing_or_outside_the_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle_root = Path(tmp) / "bundle"
            inside = bundle_root / "src" / "ppl_test_inside_pkg"
            outside = Path(tmp) / "elsewhere" / "ppl_test_outside_pkg"
            for package in (inside, outside):
                package.mkdir(parents=True)
                (package / "__init__.py").write_text("", encoding="utf-8")
            sys.path[:0] = [str(inside.parent), str(outside.parent)]
            importlib.invalidate_caches()
            try:
                problems = self.module.modules_outside_bundle(
                    bundle_root, ["ppl_test_inside_pkg", "ppl_test_outside_pkg", "ppl_test_missing_pkg"]
                )
            finally:
                sys.path.remove(str(inside.parent))
                sys.path.remove(str(outside.parent))
            self.assertEqual(len(problems), 2, problems)
            self.assertTrue(problems[0].startswith("ppl_test_outside_pkg: found outside the bundle"))
            self.assertEqual(problems[1], "ppl_test_missing_pkg: not found")


if __name__ == "__main__":
    unittest.main()

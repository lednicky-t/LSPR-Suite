"""Every LSPRi Evaluation doc says what it is, and the docs index lists it (maintainability audit 2026-12-22, F6).

A status line under the title tells a reader (human or AI) whether a doc describes the app now (`reference`), holds work not done
(`open`) or is a dated record (`history`); `docs/README.md` explains the three. Without this check a new doc is easily left out of the
index, as two were before the check existed.

A `unittest.TestCase`, like every test here: `tools/run_tests_per_file.py` collects tests the unittest way and finds no bare functions.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "apps" / "LSPRi" / "eva" / "docs"
STATUS = re.compile(r"^> \*\*Status: (reference|open|history)\.\*\*", re.MULTILINE)


def _docs() -> list[Path]:
    return sorted(p for p in DOCS.glob("*.md") if p.name != "README.md")


@unittest.skipUnless(DOCS.is_dir(), "LSPRi Evaluation is not in this checkout")
class DocsStatusLinesTest(unittest.TestCase):
    def test_the_docs_folder_is_there(self) -> None:
        self.assertGreater(len(_docs()), 100, DOCS)

    def test_every_doc_has_one_status_line_near_its_title(self) -> None:
        wrong = []
        for path in _docs():
            text = path.read_text(encoding="utf-8")
            found = STATUS.findall(text)
            head = "\n".join(text.split("\n")[:6])
            if len(found) != 1 or not STATUS.search(head):
                wrong.append(f"{path.name}: {len(found)} status lines")
        self.assertFalse(wrong, "add one '> **Status: reference|open|history.** ...' line under the title:\n" + "\n".join(wrong))

    def test_every_doc_is_in_the_index(self) -> None:
        index = (DOCS / "README.md").read_text(encoding="utf-8")
        missing = [p.name for p in _docs() if f"({p.name})" not in index]
        self.assertFalse(missing, "list these in docs/README.md:\n" + "\n".join(missing))

    def test_reference_and_open_docs_are_listed_at_the_top_of_the_index(self) -> None:
        index = (DOCS / "README.md").read_text(encoding="utf-8")
        top = index.split("Everything below is **history**")[0]
        wrong = []
        for path in _docs():
            kind = STATUS.search(path.read_text(encoding="utf-8"))
            if kind and kind.group(1) in ("reference", "open") and f"({path.name})" not in top:
                wrong.append(f"{path.name} ({kind.group(1)})")
        self.assertFalse(wrong, "list these under 'Current reference' / 'Open' in docs/README.md:\n" + "\n".join(wrong))


if __name__ == "__main__":
    unittest.main()

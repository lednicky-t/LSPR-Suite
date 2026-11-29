"""Test monitor: a window that shows how far a test run is, how long it has taken and when it will finish, with Start / Pause / Stop.

Screen purpose: see a test run (started here, from a terminal, or by Claude with `run_tests_per_file.py --gui`) without reading console output.
Main user actions: Start a run (pattern, files at a time), Pause / Resume (no new file starts; running ones finish), Stop (ends the running files, keeps the
results so far), click a file to read what failed.

    +------------------------------------------------------------------------------------+
    | Running                                                                            |
    | [#########################----------------------]  212 / 456 files                  |
    | 4,031 tests | 0 not passing | elapsed 12:41 | ETA 21:10 (about 22:48) | 7 at a time   |
    | ETA from past timings; this run is x1.3 slower than the last one                    |
    | Pattern [test_*.py   ] Files at a time [7]   [Start] [Pause] [Stop]                |
    +---------------------+--------------------------------------------------------------+
    | Running now         | Status | Seconds | Tests | File       (click a title to sort)   |
    |  file ...   0:41    |  ...                                                         |
    |  file ...   0:12    +--------------------------------------------------------------+
    |                     | Output of the selected file that did not pass                |
    +---------------------+--------------------------------------------------------------+

The window only reads `progress.json` and writes one word into `control.txt` (see `run_progress.py`), so closing it never stops a run and it can watch a run it
did not start. The arithmetic (ETA, counts, state text) lives in `run_progress.py` and is tested there; this file only draws it.

    python tools/test_monitor.py                  # watch (and start) runs
"""

from __future__ import annotations

import argparse
import atexit
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_progress  # noqa: E402

from PyQt6.QtCore import QTimer, Qt  # noqa: E402
from PyQt6.QtGui import QBrush, QColor, QFont  # noqa: E402
from PyQt6.QtWidgets import (  # noqa: E402
    QApplication, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMainWindow, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "tools" / "run_tests_per_file.py"
REFRESH_MS = 500
STARTING_GRACE_S = 15.0  # after Start, how long the old run's picture stays replaced by "Starting..." while the runner boots

STATUS_COLORS = {"FAIL": "#c62828", "TIMEOUT": "#c62828", "NO TESTS": "#c62828", "Passed alone": "#b26a00", "STOPPED": "#6b6b6b"}


class MonitorWindow(QMainWindow):
    def __init__(self, progress_file: Path) -> None:
        super().__init__()
        self._progress_file = progress_file
        self._control_file = progress_file.with_name(run_progress.CONTROL_FILE.name)
        self._progress: dict | None = None
        self._progress_stamp: tuple | None = None
        self._table_key: object = None
        self._runner: subprocess.Popen | None = None
        self._starting_since: float | None = None
        self._run_id_before_start: str | None = None
        self.setWindowTitle("Test monitor")
        self.resize(1100, 720)
        self._build()
        self._timer = QTimer(self)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._tick()

    # ------------------------------------------------------------ layout

    def _build(self) -> None:
        root = QWidget(self)
        layout = QVBoxLayout(root)
        self.state_label = QLabel("No run yet", root)
        state_font = QFont(self.state_label.font())
        state_font.setBold(True)
        state_font.setPointSize(state_font.pointSize() + 3)
        self.state_label.setFont(state_font)
        self.bar = QProgressBar(root)
        self.bar.setTextVisible(True)
        self.stats_label = QLabel("", root)
        self.basis_label = QLabel("", root)
        self.basis_label.setEnabled(False)  # greyed: a note, not a number
        layout.addWidget(self.state_label)
        layout.addWidget(self.bar)
        layout.addWidget(self.stats_label)
        layout.addWidget(self.basis_label)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Pattern", root))
        self.pattern = QLineEdit("test_*.py", root)
        self.pattern.setToolTip("File name pattern under tests/, e.g. test_*lspri*.py")
        self.pattern.setMinimumWidth(220)
        controls.addWidget(self.pattern)
        controls.addWidget(QLabel("Files at a time", root))
        self.jobs = QSpinBox(root)
        self.jobs.setRange(1, max(1, (os.cpu_count() or 2) * 2))
        self.jobs.setValue(max(1, (os.cpu_count() or 2) - 1))
        controls.addWidget(self.jobs)
        controls.addStretch(1)
        self.start_button = QPushButton("Start", root)
        self.pause_button = QPushButton("Pause", root)
        self.stop_button = QPushButton("Stop", root)
        self.pause_button.setToolTip("No new file starts; the files already running finish.")
        self.stop_button.setToolTip("Ends the running files at once and keeps the results so far.")
        for button in (self.start_button, self.pause_button, self.stop_button):
            controls.addWidget(button)
        self.start_button.clicked.connect(self._start)
        self.pause_button.clicked.connect(self._pause_or_resume)
        self.stop_button.clicked.connect(self._stop)
        layout.addLayout(controls)

        split = QSplitter(Qt.Orientation.Horizontal, root)
        self.running_list = QListWidget(split)
        self.running_list.setMinimumWidth(260)
        right = QSplitter(Qt.Orientation.Vertical, split)
        self.table = QTableWidget(0, 4, right)
        self.table.setHorizontalHeaderLabels(["Status", "Seconds", "Tests", "File"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSortingEnabled(True)
        self.table.itemSelectionChanged.connect(self._show_output)
        self.output = QPlainTextEdit(right)
        self.output.setReadOnly(True)
        self.output.setFont(QFont("Consolas", 9))
        self.output.setPlaceholderText("Click a file to read what went wrong (only files that did not pass keep their output).")
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 2)
        split.setStretchFactor(1, 1)
        layout.addWidget(split, 1)
        self.setCentralWidget(root)
        self.statusBar().showMessage(f"Watching {self._progress_file}")

    # ------------------------------------------------------------ buttons

    def _start(self) -> None:
        pattern = self.pattern.text().strip() or "test_*.py"
        if not any(path.is_file() for path in (REPO_ROOT / "tests").rglob(pattern)):
            self.statusBar().showMessage(f"No test file matches {pattern!r} under tests/.", 8000)
            return
        run_progress.RUN_DIR.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(RUNNER), "--progress-file", str(self._progress_file), "--pattern", pattern, "--jobs", str(self.jobs.value()), "--quiet"]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        console = open(run_progress.RUN_DIR / "last_run_console.txt", "w", encoding="utf-8")  # the runner's own summary stays readable here
        try:
            self._runner = subprocess.Popen(command, cwd=REPO_ROOT, stdin=subprocess.DEVNULL, stdout=console, stderr=subprocess.STDOUT, creationflags=flags)
        except OSError as exc:
            self.statusBar().showMessage(f"Could not start the test run: {exc}", 8000)
            return
        finally:
            console.close()
        self._run_id_before_start = (self._progress or {}).get("run_id")
        self._starting_since = time.time()
        self.statusBar().showMessage(f"Started: {pattern} ({self.jobs.value()} at a time). Console output: {run_progress.RUN_DIR / 'last_run_console.txt'}", 8000)

    def _pause_or_resume(self) -> None:
        paused = (self._summary.state in ("paused", "pausing")) if hasattr(self, "_summary") else False
        run_progress.send_command("run" if paused else "pause", self._control_file)

    def _stop(self) -> None:
        run_progress.send_command("stop", self._control_file)

    # ------------------------------------------------------------ refresh

    def _read_progress(self) -> dict | None:
        """Read the progress file only when it changed (it is small; this is a stat call most ticks)."""
        try:
            stat = self._progress_file.stat()
        except OSError:
            return self._progress
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp != self._progress_stamp:
            data = run_progress.read_json(self._progress_file)
            if data is not None:  # None = being replaced at this moment: keep the old picture, the next tick reads it
                self._progress, self._progress_stamp = data, stamp
        return self._progress

    def _tick(self) -> None:
        progress = self._read_progress()
        now = time.time()
        if self._starting_since is not None:
            new_run = progress is not None and progress.get("run_id") != self._run_id_before_start
            runner_dead = self._runner is not None and self._runner.poll() is not None
            if new_run or runner_dead or now - self._starting_since > STARTING_GRACE_S:
                if runner_dead and not new_run:
                    self.statusBar().showMessage(f"The test run did not start (exit code {self._runner.returncode}). See {run_progress.RUN_DIR / 'last_run_console.txt'}", 15000)
                self._starting_since = None
        alive = None
        if progress and progress.get("state") not in run_progress.TERMINAL_STATES:
            alive = run_progress.process_is_alive(progress.get("pid"))
        self._summary = run_progress.summarize(progress, now, alive)
        self._render(self._summary, progress)

    def _render(self, summary: run_progress.Summary, progress: dict | None) -> None:
        starting = self._starting_since is not None
        self.state_label.setText("Starting..." if starting else summary.state_text)
        self.bar.setMaximum(max(summary.total, 1))
        self.bar.setValue(summary.done if summary.total else 0)
        self.bar.setFormat(f"%v / {summary.total} files  (%p %)" if summary.total else "")
        parts = [f"{summary.tests:,} tests", f"{summary.failed} not passing"]
        if summary.passed_alone:
            parts.append(f"{summary.passed_alone} passed only when run alone")
        if summary.skipped:
            parts.append(f"{summary.skipped} skipped")
        parts.append(f"elapsed {run_progress.format_duration(summary.elapsed_s)}")
        if summary.eta is not None:
            finish = datetime.fromtimestamp(summary.finish_at).strftime("%H:%M")
            parts.append(f"ETA {run_progress.format_duration(summary.eta.eta_s)} (about {finish})")
        if summary.jobs:
            parts.append(f"{summary.jobs} at a time")
        self.stats_label.setText("   |   ".join(parts))
        self.basis_label.setText(self._basis_text(summary))
        self.running_list.clear()
        for name, seconds in summary.running:
            self.running_list.addItem(f"{run_progress.format_duration(seconds):>6}   {name.removeprefix('tests/')}")
        active = summary.state in ("running", "pausing", "paused", "stopping")
        self.start_button.setEnabled(not active and not starting)
        self.pause_button.setEnabled(summary.state in ("running", "pausing", "paused"))
        self.pause_button.setText("Resume" if summary.state in ("paused", "pausing") else "Pause")
        self.stop_button.setEnabled(active)
        self.pattern.setEnabled(not active)
        self.jobs.setEnabled(not active)
        self._fill_table((progress or {}).get("finished", {}), (progress or {}).get("run_id"))

    @staticmethod
    def _basis_text(summary: run_progress.Summary) -> str:
        if summary.eta is None:
            return ""
        eta = summary.eta
        if eta.basis == "past timings":
            note = "ETA from past timings"
            if abs(eta.factor - 1.0) >= 0.1:
                note += f"; this run is x{eta.factor:.1f} {'slower' if eta.factor > 1 else 'faster'} than the last one so far"
        elif eta.basis == "average so far":
            note = "No past timings yet: ETA from the average file so far (rough, big files come first)"
        else:
            note = "No data yet for an ETA"
        return note + ". The retry of failed files at the end is not included."

    def _fill_table(self, finished: dict, run_id: object) -> None:
        key = (run_id, finished)  # dict equality: cheap for a few hundred files, and a retry changes an entry without changing the count
        if key == self._table_key:
            return
        self._table_key = (run_id, dict(finished))
        selected = self._selected_name()
        header = self.table.horizontalHeader()
        sort_column, sort_order = header.sortIndicatorSection(), header.sortIndicatorOrder()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(finished))
        for row, (name, entry) in enumerate(finished.items()):
            status = "Passed alone" if entry["status"] == "ok" and entry.get("first_status") else entry["status"]
            seconds = QTableWidgetItem()
            seconds.setData(Qt.ItemDataRole.DisplayRole, float(entry["seconds"]))  # a number, so the column sorts as numbers
            tests = QTableWidgetItem()
            tests.setData(Qt.ItemDataRole.DisplayRole, int(entry.get("tests", 0)))
            items = [QTableWidgetItem(status), seconds, tests, QTableWidgetItem(name.removeprefix("tests/"))]
            items[3].setData(Qt.ItemDataRole.UserRole, name)
            color = STATUS_COLORS.get(status)
            for column, item in enumerate(items):
                if color:
                    item.setForeground(QBrush(QColor(color)))
                if column in (1, 2):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column, item)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(sort_column if sort_column >= 0 else 0, sort_order)
        if selected:
            for row in range(self.table.rowCount()):
                if self.table.item(row, 3).data(Qt.ItemDataRole.UserRole) == selected:
                    self.table.selectRow(row)
                    break

    def _selected_name(self) -> str | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        return self.table.item(rows[0].row(), 3).data(Qt.ItemDataRole.UserRole) if rows else None

    def _show_output(self) -> None:
        name = self._selected_name()
        entry = ((self._progress or {}).get("finished") or {}).get(name) if name else None
        if not entry:
            self.output.clear()
            return
        if entry.get("first_status"):
            head = f"Passed when run alone, but the first run (with other files running) ended {entry['first_status']}. What it printed:\n\n"
        elif entry["status"] == "ok":
            head = "This file passed.\n"
        else:
            head = ""
        self.output.setPlainText(head + entry.get("output", ""))

    # ------------------------------------------------------------ closing

    def closeEvent(self, event) -> None:  # type: ignore[override]
        remove_pid_file()
        super().closeEvent(event)


def remove_pid_file() -> None:
    try:
        if run_progress.MONITOR_PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
            run_progress.MONITOR_PID_FILE.unlink()
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--progress-file", type=Path, default=run_progress.PROGRESS_FILE, help="the run's progress file (default: %(default)s)")
    args = parser.parse_args(argv)
    app = QApplication(sys.argv[:1])
    run_progress.write_text_file(run_progress.MONITOR_PID_FILE, str(os.getpid()))
    atexit.register(remove_pid_file)
    window = MonitorWindow(args.progress_file)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

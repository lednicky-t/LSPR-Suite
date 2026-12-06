"""Stopping an app the launcher started: ask it to close, and force it only when the user says so.

An app that closes when asked runs its own shutdown (the session is saved, a running recording is asked about, helper processes end). A forced stop
skips all of that, so it never happens by itself here.

**The process the launcher started is not the one with the windows.** In a source checkout `.venv/Scripts/python.exe` is a small stub that runs the
real interpreter as a child, so the close request goes to the main windows of the whole process tree.

`AppStop` is the state of one stop; it has no widgets. The launcher window polls `state()` and asks the user when it says `OVERDUE`.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from collections.abc import Callable, Sequence
from time import monotonic

CLOSE_GRACE_S = 15.0  # an app saving a large session needs a few seconds; one asking the user a question needs the user
FORCE_WAIT_S = 5.0  # a forced stop that has not ended the process by now has failed

CLOSING, OVERDUE, FORCING, DONE, FAILED = "closing", "overdue", "forcing", "done", "failed"

_WM_CLOSE = 0x0010
_GW_OWNER = 4
_TH32CS_SNAPPROCESS = 0x00000002


def process_tree(root_pid: int) -> list[int]:
    """``root_pid`` and every process below it (Windows; elsewhere the root alone)."""
    if os.name != "nt":
        return [int(root_pid)]
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if snapshot in (None, wintypes.HANDLE(-1).value):
        return [int(root_pid)]
    children: dict[int, list[int]] = {}
    try:
        entry = Entry()
        entry.dwSize = ctypes.sizeof(Entry)
        found = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while found:
            children.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
            found = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    tree = [int(root_pid)]
    for pid in tree:  # grows while it is walked
        tree.extend(child for child in children.get(pid, ()) if child not in tree)
    return tree


def main_windows(pids: Sequence[int]) -> list[int]:
    """The visible top-level windows without an owner of these processes: closing one is what its title bar's X does. Tool windows and dialogs
    have an owner and are left to the app."""
    if os.name != "nt":
        return []
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetWindow.restype = wintypes.HWND
    wanted = {int(pid) for pid in pids}
    windows: list[int] = []

    def each(hwnd, _param) -> bool:
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value in wanted and user32.IsWindowVisible(hwnd) and not user32.GetWindow(hwnd, _GW_OWNER):
            windows.append(int(hwnd))
        return True

    user32.EnumWindows(callback_type(each), 0)
    return windows


def request_close(process: subprocess.Popen, asked: set[int]) -> None:
    """Ask the app to close, each of its main windows once (``asked`` remembers them: a window that appears later is asked then)."""
    if os.name != "nt":
        if -process.pid not in asked:
            asked.add(-process.pid)
            process.terminate()
        return
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    for hwnd in main_windows(process_tree(process.pid)):
        if hwnd not in asked and user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0):
            asked.add(hwnd)


def force_stop(process: subprocess.Popen) -> None:
    """End the process and everything it started, now. Nothing in it gets to save."""
    if os.name != "nt":
        process.kill()
        return
    subprocess.run(
        ["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False, creationflags=subprocess.CREATE_NO_WINDOW,
    )


class AppStop:
    """One request to stop the running instance(s) of an app. Making it asks them to close."""

    def __init__(
        self, processes: Sequence[subprocess.Popen], *, clock: Callable[[], float] = monotonic,
        ask: Callable[[subprocess.Popen, set[int]], None] = request_close, force: Callable[[subprocess.Popen], None] = force_stop,
    ) -> None:
        self.processes = tuple(processes)
        self.forced: list[int] = []  # the processes that had to be forced
        self._clock, self._ask, self._force = clock, ask, force
        self._asked: set[int] = set()
        self._deadline = clock() + CLOSE_GRACE_S
        self._forced_at: float | None = None
        self._request()

    def alive(self) -> list[subprocess.Popen]:
        return [process for process in self.processes if process.poll() is None]

    def state(self) -> str:
        """`DONE`: all ended. `CLOSING`: waiting for them. `OVERDUE`: they did not close in time, the user decides. `FORCING` / `FAILED`: after
        `force`."""
        if not self.alive():
            return DONE
        if self._forced_at is not None:
            return FORCING if self._clock() < self._forced_at + FORCE_WAIT_S else FAILED
        if self._clock() >= self._deadline:
            return OVERDUE
        self._request()  # an app still starting shows its main window late
        return CLOSING

    def force(self) -> None:
        self._forced_at = self._clock()
        for process in self.alive():
            self.forced.append(process.pid)
            try:
                self._force(process)
            except OSError:
                pass  # `state` reports it as FAILED when the process stays

    def exit_codes_after_closing(self) -> list[int]:
        """Non-zero exit codes of processes that ended without being forced: they closed when asked, but not cleanly."""
        return [p.returncode for p in self.processes if p.pid not in self.forced and p.returncode not in (0, None)]

    def _request(self) -> None:
        for process in self.alive():
            try:
                self._ask(process, self._asked)
            except OSError:
                pass  # no way to ask: the grace time runs out and the user decides

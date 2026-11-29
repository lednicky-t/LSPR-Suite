@echo off
rem Opens the test monitor window (tools\test_monitor.py). Double-click it; no console window stays open.
rem Uses the suite's .venv if there is one, otherwise the Python on PATH.
set "ROOT=%~dp0.."
if exist "%ROOT%\.venv\Scripts\pythonw.exe" (
    start "" "%ROOT%\.venv\Scripts\pythonw.exe" "%ROOT%\tools\test_monitor.py"
) else (
    start "" pythonw "%ROOT%\tools\test_monitor.py"
)

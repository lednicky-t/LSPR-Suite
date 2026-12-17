"""Helpers for tests that compare session files.

Since session format 1.23 (2026-12-17) every save stamps ``saved_at_utc``, so two saves of the same state differ in that one value; a test
that means "nothing else changed" compares with `without_save_time`."""

from __future__ import annotations

import json


def without_save_time(data: bytes) -> dict:
    """The session file's content as a dict, without the ``saved_at_utc`` of the save that wrote it."""
    payload = json.loads(data)
    payload.pop("saved_at_utc", None)
    return payload

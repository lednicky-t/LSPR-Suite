"""`app_wiring/owned_connections.connect_while_alive`: a plain function that uses a widget runs only while the widget exists.

Qt cuts a connection by itself only for a Qt object's own method; the wiring's closures stay connected otherwise, and a late signal then
calls into a deleted widget.
"""

from __future__ import annotations

import sys
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from PyQt6 import sip
    from PyQt6.QtCore import QObject, pyqtSignal

    from lspr_imaging_app.app_wiring.owned_connections import connect_while_alive
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class _Sender(QObject):
    fired = pyqtSignal(int)


class ConnectWhileAliveTest(unittest.TestCase):
    def test_the_slot_runs_while_the_owner_lives_and_never_after(self) -> None:
        sender, owner, seen = _Sender(), QObject(), []
        connect_while_alive(owner, sender.fired, lambda value: seen.append(value))
        sender.fired.emit(1)
        sip.delete(owner)
        sender.fired.emit(2)
        self.assertEqual(seen, [1])

    def test_a_plain_connect_would_have_kept_calling(self) -> None:  # why the helper exists
        sender, owner, seen = _Sender(), QObject(), []
        sender.fired.connect(lambda value: seen.append(value))
        sip.delete(owner)
        sender.fired.emit(3)
        self.assertEqual(seen, [3])

    def test_a_sender_gone_first_is_no_error_when_the_owner_goes(self) -> None:
        sender, owner, seen = _Sender(), QObject(), []
        connect_while_alive(owner, sender.fired, lambda value: seen.append(value))
        sip.delete(sender)
        sip.delete(owner)  # at quit the modules can go first: nothing to do then, and no crash
        self.assertEqual(seen, [])

    def test_a_slot_gets_only_the_arguments_it_takes(self) -> None:  # as PyQt does for a plain function
        sender, owner, seen = _Sender(), QObject(), []
        connect_while_alive(owner, sender.fired, lambda: seen.append("none"))
        connect_while_alive(owner, sender.fired, lambda value: seen.append(value))
        connect_while_alive(owner, sender.fired, lambda *args: seen.append(args))
        sender.fired.emit(5)
        self.assertEqual(sorted(map(str, seen)), sorted(["none", "5", "(5,)"]))

    def test_other_connections_of_the_signal_stay(self) -> None:
        sender, owner, kept = _Sender(), QObject(), []
        sender.fired.connect(lambda value: kept.append(value))
        connect_while_alive(owner, sender.fired, lambda value: None)
        sip.delete(owner)
        sender.fired.emit(4)
        self.assertEqual(kept, [4])


if __name__ == "__main__":
    unittest.main()

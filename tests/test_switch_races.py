"""Races between a switch / slot mutation and the rest of cswap.

Each test here reproduces one interleaving that used to lose a refresh token
or a roster change:

- a switch landing while the consume gate refreshes the target's backup in
  the background (the switch activated the spent login);
- switching away from an account whose live login is older than its backup
  (the stale live login overwrote the good backup);
- ``swap`` / ``move`` landing while the gate refreshes one of the slots (the
  successor was keyed to the old slot number and never adopted);
- ``expected_from``: a switch decided for one active account must not run
  once another account has become active;
- ``remove`` and the ``sequence.json`` setters writing a stale roster back.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from claude_swap import oauth
from claude_swap.exceptions import ConfigError, SwitchError
from claude_swap.locking import FileLock
from claude_swap.models import Platform
from claude_swap.switcher import ClaudeAccountSwitcher

A = "a@example.com"
B = "b@example.com"


def _ms(offset_s: float) -> int:
    return int((time.time() + offset_s) * 1000)


def _creds(rt: str, expires_in_s: float = 3600) -> str:
    return json.dumps({
        "claudeAiOauth": {
            "accessToken": f"sk-{rt}",
            "refreshToken": rt,
            "expiresAt": _ms(expires_in_s),
            "scopes": ["user:inference", "user:profile"],
        },
    })


def _fp(creds: str) -> str | None:
    return oauth.credential_fingerprint(creds)


def _switcher() -> ClaudeAccountSwitcher:
    s = ClaudeAccountSwitcher()
    s.platform = Platform.LINUX
    s._setup_directories()
    s._init_sequence_file()
    return s


def _seed(s: ClaudeAccountSwitcher, num: int, email: str, creds: str) -> None:
    s._write_account_credentials(str(num), email, creds)
    s._write_account_config(
        str(num),
        email,
        json.dumps({
            "oauthAccount": {
                "emailAddress": email,
                "accountUuid": f"uuid-{num}",
                "organizationUuid": "",
            },
        }),
    )
    data = s._get_sequence_data()
    data["accounts"][str(num)] = {
        "email": email,
        "uuid": f"uuid-{num}",
        "organizationUuid": "",
        "organizationName": "",
        "added": "2024-01-01T00:00:00Z",
    }
    if num not in data["sequence"]:
        data["sequence"].append(num)
        data["sequence"].sort()
    s._write_json(s.sequence_file, data)


def _make_live(home: Path, s: ClaudeAccountSwitcher, num: int, email: str,
               creds: str) -> None:
    (home / ".claude" / ".credentials.json").write_text(creds)
    (home / ".claude.json").write_text(json.dumps({
        "oauthAccount": {
            "emailAddress": email,
            "accountUuid": f"uuid-{num}",
            "organizationUuid": "",
        },
    }))
    data = s._get_sequence_data()
    data["activeAccountNumber"] = num
    s._write_json(s.sequence_file, data)


def _live(home: Path) -> str:
    return (home / ".claude" / ".credentials.json").read_text()


def _post_running(action, box: dict, successor: str):
    """A refresh POST that, while it is on the wire, starts ``action`` in
    another thread (another cswap process) and gives it a second to land."""

    def post(refresh_input, timeout_s=None):
        def run():
            try:
                box["result"] = action()
            except Exception as e:  # surfaced by the test's assertions
                box["error"] = e

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(1.0)
        box["thread"] = t
        box["landed_during_post"] = not t.is_alive()
        return oauth.RefreshOutcome(successor, None)

    return post


class TestSwitchDuringIdleRefresh:
    """S1: a switch must not activate a login the gate is spending."""

    def test_switch_waits_for_the_targets_refresh_and_activates_the_successor(
        self, temp_home: Path
    ):
        s = _switcher()
        live_a = _creds("rt-a")
        b_old = _creds("rt-b1")
        b_new = _creds("rt-b2", expires_in_s=7200)
        _seed(s, 1, A, live_a)
        _seed(s, 2, B, b_old)
        _make_live(temp_home, s, 1, A, live_a)

        other = ClaudeAccountSwitcher()  # another cswap process
        box: dict = {}
        with patch(
            "claude_swap.oauth.try_refresh_oauth_credentials",
            side_effect=_post_running(
                lambda: other.switch_to("2", json_output=True), box, b_new
            ),
        ):
            out = s.consume_backup_grant("2", B, b_old)
        box["thread"].join(20)

        assert out.error is None
        assert "error" not in box, box.get("error")
        assert box["result"]["switched"] is True
        # The live login is the successor, not the spent generation.
        assert _fp(_live(temp_home)) == _fp(b_new)
        assert _fp(s._read_account_credentials("2", B)) == _fp(b_new)
        assert not box["landed_during_post"], (
            "the switch ran while the target's refresh token was on the wire"
        )

    def test_switch_refuses_when_the_refresh_holds_the_slot_too_long(
        self, temp_home: Path
    ):
        s = _switcher()
        live_a = _creds("rt-a")
        b_old = _creds("rt-b1")
        _seed(s, 1, A, live_a)
        _seed(s, 2, B, b_old)
        _make_live(temp_home, s, 1, A, live_a)

        holder = FileLock(s.credentials_dir / ".consume-2.lock")
        assert holder.acquire()
        try:
            with patch("claude_swap.switcher.CONSUME_WAIT_S", 0.3):
                with pytest.raises(SwitchError, match="being refreshed"):
                    s.switch_to("2", json_output=True)
        finally:
            holder.release()
        assert _fp(_live(temp_home)) == _fp(live_a)
        assert s._get_sequence_data()["activeAccountNumber"] == 1


class TestSwitchAwayKeepsTheNewerBackup:
    """S1, second half: a stale live login never overwrites a newer backup."""

    def _setup(self, home: Path):
        s = _switcher()
        a = _creds("rt-a")
        b_spent = _creds("rt-b1", expires_in_s=1800)
        b_backup = _creds("rt-b2", expires_in_s=7200)
        _seed(s, 1, A, a)
        _seed(s, 2, B, b_backup)
        _make_live(home, s, 2, B, b_spent)
        return s, b_spent, b_backup

    def test_unresolved_outgoing_login_older_than_backup(self, temp_home: Path):
        s, _spent, b_backup = self._setup(temp_home)

        out = s.switch_to("1", json_output=True)

        assert out["switched"] is True
        assert _fp(s._read_account_credentials("2", B)) == _fp(b_backup)

    def test_own_rotated_outgoing_login_older_than_backup(self, temp_home: Path):
        s, _spent, b_backup = self._setup(temp_home)

        with patch.object(
            s, "_classify_outgoing_credential",
            return_value=("own-rotated", None),
        ):
            out = s.switch_to("1", json_output=True)

        assert out["switched"] is True
        assert _fp(s._read_account_credentials("2", B)) == _fp(b_backup)

    def test_newer_outgoing_login_still_backs_up(self, temp_home: Path):
        """Control: the ordinary rotation resync is untouched."""
        s = _switcher()
        a = _creds("rt-a")
        b_backup = _creds("rt-b1", expires_in_s=1800)
        b_live = _creds("rt-b2", expires_in_s=7200)
        _seed(s, 1, A, a)
        _seed(s, 2, B, b_backup)
        _make_live(temp_home, s, 2, B, b_live)

        s.switch_to("1", json_output=True)

        assert _fp(s._read_account_credentials("2", B)) == _fp(b_live)

    def test_resync_refuses_an_older_live_login(self, temp_home: Path):
        s, b_spent, b_backup = self._setup(temp_home)
        s._probe_verdicts[s._lineage_key("2", B, _fp(b_spent))] = True

        s._resync_rotated_backup("2", B, "", b_spent)

        assert _fp(s._read_account_credentials("2", B)) == _fp(b_backup)


class TestSlotMutationDuringIdleRefresh:
    """S2: swap / move must not strand the successor of a refresh in flight."""

    def _setup(self, home: Path):
        s = _switcher()
        a = _creds("rt-a")
        b_old = _creds("rt-b1")
        b_new = _creds("rt-b2", expires_in_s=7200)
        _seed(s, 1, A, a)
        _seed(s, 2, B, b_old)
        _make_live(home, s, 1, A, a)
        return s, b_old, b_new

    def test_swap_waits_for_the_refresh(self, temp_home: Path):
        s, b_old, b_new = self._setup(temp_home)
        other = ClaudeAccountSwitcher()
        box: dict = {}
        with patch(
            "claude_swap.oauth.try_refresh_oauth_credentials",
            side_effect=_post_running(
                lambda: other.swap_accounts("1", "2"), box, b_new
            ),
        ):
            s.consume_backup_grant("2", B, b_old)
        box["thread"].join(20)

        assert "error" not in box, box.get("error")
        data = s._get_sequence_data()
        assert data["accounts"]["1"]["email"] == B
        # B now lives in slot 1 and holds the successor.
        assert _fp(s._read_account_credentials("1", B)) == _fp(b_new)
        assert not box["landed_during_post"]

    def test_move_waits_for_the_refresh(self, temp_home: Path):
        s, b_old, b_new = self._setup(temp_home)
        other = ClaudeAccountSwitcher()
        box: dict = {}
        with patch(
            "claude_swap.oauth.try_refresh_oauth_credentials",
            side_effect=_post_running(
                lambda: other.move_account("2", "5"), box, b_new
            ),
        ):
            s.consume_backup_grant("2", B, b_old)
        box["thread"].join(20)

        assert "error" not in box, box.get("error")
        assert s._get_sequence_data()["accounts"]["5"]["email"] == B
        assert _fp(s._read_account_credentials("5", B)) == _fp(b_new)
        assert not box["landed_during_post"]

    def test_swap_refuses_when_the_refresh_holds_a_slot_too_long(
        self, temp_home: Path
    ):
        s, _b_old, _b_new = self._setup(temp_home)
        holder = FileLock(s.credentials_dir / ".consume-2.lock")
        assert holder.acquire()
        try:
            with patch("claude_swap.switcher.CONSUME_WAIT_S", 0.3):
                with pytest.raises(ConfigError, match="being refreshed"):
                    s.swap_accounts("1", "2")
        finally:
            holder.release()
        assert s._get_sequence_data()["accounts"]["2"]["email"] == B


class TestExpectedFrom:
    """S3: a switch decided for one active account skips once it changed."""

    def _setup(self, home: Path):
        s = _switcher()
        a = _creds("rt-a")
        _seed(s, 1, A, a)
        _seed(s, 2, B, _creds("rt-b"))
        _seed(s, 3, "c@example.com", _creds("rt-c"))
        _make_live(home, s, 1, A, a)
        return s, a

    def test_skips_when_the_active_account_is_not_the_expected_one(
        self, temp_home: Path
    ):
        s, a = self._setup(temp_home)

        with patch("claude_swap.switcher.append_history") as history:
            out = s.switch_to("2", json_output=True, expected_from="3")

        assert out["switched"] is False
        assert out["reason"] == "active-changed"
        assert out["to"] == {"number": 1, "email": A}
        history.assert_not_called()
        assert _fp(_live(temp_home)) == _fp(a)
        assert s._get_sequence_data()["activeAccountNumber"] == 1

    def test_the_check_runs_under_the_lock(self, temp_home: Path):
        """The active account changes after switch_to's own reads but before
        the switch takes its lock: the switch still skips."""
        s, a = self._setup(temp_home)
        real_prefetch = s._prefetch_live_identity

        def manual_switch_lands():
            _make_live(temp_home, s, 3, "c@example.com", _creds("rt-c"))
            return real_prefetch()

        with patch.object(
            s, "_prefetch_live_identity", side_effect=manual_switch_lands
        ):
            out = s.switch_to("2", json_output=True, expected_from="1")

        assert out["switched"] is False
        assert out["reason"] == "active-changed"
        assert out["to"]["number"] == 3
        assert s._get_sequence_data()["activeAccountNumber"] == 3

    def test_switches_when_the_active_account_is_the_expected_one(
        self, temp_home: Path
    ):
        s, _a = self._setup(temp_home)

        out = s.switch_to("2", json_output=True, expected_from="1")

        assert out["switched"] is True
        assert out["from"]["number"] == 1

    def test_default_is_unchanged(self, temp_home: Path):
        s, _a = self._setup(temp_home)

        out = s.switch_to("2", json_output=True)

        assert out["switched"] is True


class TestRosterWritesTakeTheLock:
    """S4: no stale read-modify-write of sequence.json."""

    def _setup(self, home: Path):
        s = _switcher()
        a = _creds("rt-a")
        _seed(s, 1, A, a)
        _seed(s, 2, B, _creds("rt-b"))
        _make_live(home, s, 1, A, a)
        return s

    def test_remove_keeps_a_change_made_while_confirming(self, temp_home: Path):
        s = self._setup(temp_home)
        other = ClaudeAccountSwitcher()

        def confirm(_prompt):
            other.set_alias("1", "work")
            return "y"

        with patch("builtins.input", side_effect=confirm):
            s.remove_account("2")

        data = s._get_sequence_data()
        assert "2" not in data["accounts"]
        assert data["accounts"]["1"].get("alias") == "work"

    def test_remove_refuses_when_the_slot_changed_while_confirming(
        self, temp_home: Path
    ):
        s = self._setup(temp_home)
        other = ClaudeAccountSwitcher()

        def confirm(_prompt):
            other.swap_accounts("1", "2")
            return "y"

        with patch("builtins.input", side_effect=confirm):
            with pytest.raises(ConfigError, match="changed"):
                s.remove_account("2")

        data = s._get_sequence_data()
        assert {acc["email"] for acc in data["accounts"].values()} == {A, B}

    @pytest.mark.parametrize(
        "setter",
        [
            lambda s: s.set_account_disabled("2", True),
            lambda s: s.set_account_threshold("2", 80),
            lambda s: s.set_alias("2", "spare"),
            lambda s: s.unset_alias("2"),
        ],
        ids=["disable", "threshold", "alias", "unalias"],
    )
    def test_setter_waits_for_the_lock_and_keeps_the_other_write(
        self, temp_home: Path, setter
    ):
        s = self._setup(temp_home)
        data = s._get_sequence_data()
        data["accounts"]["2"]["alias"] = "old"
        s._write_json(s.sequence_file, data)

        holder = FileLock(s.lock_file)
        assert holder.acquire()
        done = threading.Event()
        errors: list[BaseException] = []

        def run():
            try:
                setter(ClaudeAccountSwitcher())
            except BaseException as e:
                errors.append(e)
            finally:
                done.set()

        t = threading.Thread(target=run, daemon=True)
        try:
            t.start()
            waited = not done.wait(0.5)
            # Another locked writer changes the roster meanwhile.
            data = s._get_sequence_data()
            data["accounts"]["1"]["disabled"] = True
            s._write_json(s.sequence_file, data)
        finally:
            holder.release()
        t.join(20)

        assert not errors, errors
        assert waited, "the setter wrote sequence.json without the account lock"
        assert s._get_sequence_data()["accounts"]["1"].get("disabled") is True

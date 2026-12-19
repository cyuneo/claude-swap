"""Account records that disagree over one shared credential file.

Claude Code keeps the credential in ``<config home>/.credentials.json`` but
the account record in ``(CLAUDE_CONFIG_DIR or $HOME)/.claude.json``. With
``~/.claude`` a symlink to a directory another process names in
``CLAUDE_CONFIG_DIR``, the two processes read one credential and two records.
These tests cover the read-only detection (``_config_split``), where it is
surfaced (status, list, the service's status file) and the cross-process
comparison in ``cswap policy list --json`` (``serviceViewMismatch``).

Synthetic fixtures only (tmp home, fake example.com identities).
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from claude_swap import cli
from claude_swap.autoswitch_files import append_history, read_status, write_status
from claude_swap.models import Platform
from claude_swap.switcher import ClaudeAccountSwitcher
from claude_swap.usage_store import UsageEntry
from tests.test_account_policy import _u
from tests.test_autoswitch import EngineHarness


def _identity(email: str, uuid: str, org: str = "") -> dict:
    return {"oauthAccount": {
        "emailAddress": email, "accountUuid": uuid, "organizationUuid": org,
    }}


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def _switcher(home: Path) -> ClaudeAccountSwitcher:
    with patch.dict(os.environ, {"XDG_DATA_HOME": str(home / ".local" / "share")}):
        s = ClaudeAccountSwitcher()
    s.platform = Platform.LINUX
    s._setup_directories()
    s._init_sequence_file()
    data = s._get_sequence_data()
    for num in (5, 7):
        data["accounts"][str(num)] = {
            "email": f"user{num}@example.com",
            "uuid": f"uuid-{num}",
            "organizationUuid": "",
            "organizationName": "",
            "added": "2024-01-01T00:00:00Z",
        }
        data["sequence"].append(num)
    s._write_json(s.sequence_file, data)
    return s


def _no_usage(s: ClaudeAccountSwitcher) -> ClaudeAccountSwitcher:
    """No usage reads or fetches: not what these tests are about."""
    s._active_account_usage = lambda *a: UsageEntry()
    s._collect_usage_entries = lambda info, **kw: {
        str(row[0]): UsageEntry() for row in info
    }
    return s


@pytest.fixture
def split_home(temp_home: Path, tmp_path: Path):
    """~/.claude -> D; one credential; ~/.claude.json says #5, D/.claude.json #7."""
    data_dir = tmp_path / "data" / ".claude-home"
    data_dir.mkdir(parents=True)
    (temp_home / ".claude").rmdir()
    (temp_home / ".claude").symlink_to(data_dir)
    (data_dir / ".credentials.json").write_text(json.dumps(
        {"claudeAiOauth": {"accessToken": "sk-fake", "refreshToken": "rt-fake"}}
    ))
    _write(temp_home / ".claude.json", _identity("user5@example.com", "uuid-5"))
    _write(data_dir / ".claude.json", _identity("user7@example.com", "uuid-7"))
    return temp_home, data_dir


def _numbers(split: dict) -> dict:
    return {r["number"]: r["self"] for r in split["records"]}


class TestDetection:
    def test_split_seen_from_both_sides(self, split_home, monkeypatch):
        home, data_dir = split_home
        s = _switcher(home)
        before = {p: p.stat().st_mtime_ns
                  for p in (home / ".claude.json", data_dir / ".claude.json")}

        # The service: CLAUDE_CONFIG_DIR unset, reads ~/.claude.json.
        split = s._config_split()
        assert _numbers(split) == {5: True, 7: False}
        assert split["credentials"] == os.path.realpath(
            data_dir / ".credentials.json"
        )
        by_num = {r["number"]: r for r in split["records"]}
        assert by_num[5]["configDir"] is None
        assert by_num[7]["config"] == os.path.realpath(data_dir / ".claude.json")
        assert "@" not in json.dumps(split)

        # VS Code: CLAUDE_CONFIG_DIR=D, reads D/.claude.json.
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(data_dir))
        split = s._config_split()
        assert _numbers(split) == {7: True, 5: False}
        assert {r["number"]: r["configDir"] for r in split["records"]}[7] == str(
            data_dir
        )

        after = {p: p.stat().st_mtime_ns for p in before}
        assert after == before

    def test_same_account_in_both_records_is_clean(self, split_home):
        home, data_dir = split_home
        _write(data_dir / ".claude.json", _identity("user5@example.com", "uuid-5"))
        assert _switcher(home)._config_split() is None

    def test_record_without_uuid_is_not_another_account(self, split_home):
        home, data_dir = split_home
        _write(data_dir / ".claude.json", _identity("user5@example.com", ""))
        assert _switcher(home)._config_split() is None

    def test_other_credential_file_is_not_shared(self, split_home, tmp_path, monkeypatch):
        home, _ = split_home
        other = tmp_path / "other-profile"
        _write(other / ".claude.json", _identity("user7@example.com", "uuid-7"))
        (other / ".credentials.json").write_text("{}")
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(other))
        assert _switcher(home)._config_split() is None

    def test_cswap_run_session_dir_is_not_shared(self, split_home, monkeypatch):
        home, _ = split_home
        s = _switcher(home)
        session = s.backup_dir / "sessions" / "5"
        _write(session / ".claude.json", _identity("user7@example.com", "uuid-7"))
        (session / ".credentials.json").write_text("{}")
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(session))
        assert s._config_split() is None

    def test_keychain_store_is_never_compared(self, split_home, monkeypatch):
        home, _ = split_home
        s = _switcher(home)
        monkeypatch.setattr(s, "_uses_file_backup_backend", lambda: False)
        assert s._config_split() is None

    def test_legacy_config_json_read_by_both_views_is_clean(self, split_home):
        """A non-empty ~/.claude/.config.json is the record of both views
        (paths._pick_global_config), so the two .claude.json files that
        disagree are read by nobody."""
        home, data_dir = split_home
        _write(data_dir / ".config.json", _identity("user5@example.com", "uuid-5"))
        assert _switcher(home)._config_split() is None

    def test_legacy_config_json_is_the_record_claude_reads(
        self, split_home, tmp_path, monkeypatch
    ):
        """CLAUDE_CONFIG_DIR=D2 whose credential links to the shared one: its
        record is the legacy D2/.config.json, not D2/.claude.json."""
        home, data_dir = split_home
        other = tmp_path / "linked-profile"
        other.mkdir()
        (other / ".credentials.json").symlink_to(data_dir / ".credentials.json")
        _write(other / ".claude.json", _identity("user5@example.com", "uuid-5"))
        _write(other / ".config.json", _identity("user7@example.com", "uuid-7"))
        _write(data_dir / ".claude.json", _identity("user5@example.com", "uuid-5"))
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(other))
        split = _switcher(home)._config_split()
        assert _numbers(split) == {7: True, 5: False}
        by_num = {r["number"]: r for r in split["records"]}
        assert by_num[7]["config"] == os.path.realpath(other / ".config.json")

    def test_leftover_record_without_account_is_clean(self, temp_home):
        (temp_home / ".claude" / ".credentials.json").write_text("{}")
        _write(temp_home / ".claude.json", _identity("user5@example.com", "uuid-5"))
        _write(temp_home / ".claude" / ".claude.json", {"numStartups": 3})
        assert _switcher(temp_home)._config_split() is None

    def test_leftover_record_naming_another_account_is_reported(self, temp_home):
        """No symlink: a stray ~/.claude/.claude.json is what a process with
        CLAUDE_CONFIG_DIR=~/.claude would read."""
        (temp_home / ".claude" / ".credentials.json").write_text("{}")
        _write(temp_home / ".claude.json", _identity("user5@example.com", "uuid-5"))
        _write(temp_home / ".claude" / ".claude.json",
               _identity("user7@example.com", "uuid-7"))
        s = _switcher(temp_home)
        split = s._config_split()
        assert _numbers(split) == {5: True, 7: False}
        msg = s._config_split_message(split)
        assert "~/.claude/.claude.json (CLAUDE_CONFIG_DIR=~/.claude) says Account-7" in msg
        assert "~/.claude.json (CLAUDE_CONFIG_DIR unset, this process) says Account-5" in msg
        assert "delete or rename" in msg

    def test_slot_is_matched_by_uuid_first(self, split_home):
        """A setup-token slot and a login slot can share (email, org)."""
        home, data_dir = split_home
        s = _switcher(home)
        data = s._get_sequence_data()
        data["accounts"]["7"]["email"] = "user5@example.com"  # #5's email
        s._write_json(s.sequence_file, data)
        _write(data_dir / ".claude.json", _identity("user5@example.com", "uuid-7"))
        assert _numbers(s._config_split()) == {5: True, 7: False}

    def test_unmanaged_account_has_no_number(self, split_home):
        home, data_dir = split_home
        _write(data_dir / ".claude.json", _identity("stranger@example.com", "uuid-x"))
        s = _switcher(home)
        split = s._config_split()
        assert _numbers(split) == {5: True, None: False}
        assert "says an unmanaged account" in s._config_split_message(split)


class TestSurfaced:
    def test_status_json_and_human(self, split_home, capsys):
        home, _ = split_home
        s = _no_usage(_switcher(home))
        payload = s._build_status_payload()
        assert _numbers(payload["configSplit"]) == {5: True, 7: False}
        assert payload["active"]["number"] == 5
        s.status()
        out = capsys.readouterr().out
        assert "Account records disagree over one credential file" in out

    def test_status_json_absent_when_clean(self, split_home):
        home, data_dir = split_home
        _write(data_dir / ".claude.json", _identity("user5@example.com", "uuid-5"))
        assert "configSplit" not in _no_usage(_switcher(home))._build_status_payload()

    def test_list_json(self, split_home):
        home, data_dir = split_home
        s = _no_usage(_switcher(home))
        payload = s.list_accounts(json_output=True)
        assert _numbers(payload["configSplit"]) == {5: True, 7: False}
        _write(data_dir / ".claude.json", _identity("user5@example.com", "uuid-5"))
        assert "configSplit" not in s.list_accounts(json_output=True)


def _creds(refresh: str) -> str:
    return json.dumps(
        {"claudeAiOauth": {"accessToken": "sk-fake", "refreshToken": refresh}}
    )


class TestDuplicatesUnderSplit:
    """The live credential (rt-fake) is #7's while the record says #5."""

    def test_correct_backups_report_no_duplicate(self, split_home):
        home, _ = split_home
        s = _no_usage(_switcher(home))
        s._write_account_credentials("5", "user5@example.com", _creds("rt-five"))
        s._write_account_credentials("7", "user7@example.com", _creds("rt-fake"))
        payload = s.list_accounts(json_output=True)
        assert "configSplit" in payload
        assert "duplicateAccountWarnings" not in payload

    def test_duplicate_backups_still_reported_with_the_split_named(
        self, split_home, capsys,
    ):
        home, _ = split_home
        s = _no_usage(_switcher(home))
        s._write_account_credentials("5", "user5@example.com", _creds("rt-fake"))
        s._write_account_credentials("7", "user7@example.com", _creds("rt-fake"))
        payload = s.list_accounts(json_output=True)
        (msg,) = payload["duplicateAccountWarnings"]
        assert "Account-5 and Account-7 hold the same credential" in msg
        assert msg.endswith(
            "(may be caused by the account-record split above)"
        )
        s.list_accounts()
        out = capsys.readouterr().out
        assert out.index("Account records disagree") < out.index(
            "may be caused by the account-record split above"
        )

    def test_without_split_live_credential_is_compared(self, split_home):
        home, data_dir = split_home
        _write(data_dir / ".claude.json", _identity("user5@example.com", "uuid-5"))
        s = _no_usage(_switcher(home))
        s._write_account_credentials("5", "user5@example.com", _creds("rt-five"))
        s._write_account_credentials("7", "user7@example.com", _creds("rt-fake"))
        (msg,) = s.list_accounts(json_output=True)["duplicateAccountWarnings"]
        assert "Account-5 and Account-7 hold the same credential" in msg
        assert "split" not in msg


class TestServiceRecordsItsView:
    @pytest.fixture
    def h(self, split_home):
        home, data_dir = split_home
        harness = EngineHarness(home)
        for num, email in ((5, "user5@example.com"), (7, "user7@example.com")):
            harness.seed(num, email)
        return harness, home, data_dir

    def test_status_file_has_live_store_and_split(self, h):
        harness, home, data_dir = h
        harness.tick_with_usage({"5": _u(10), "7": _u(10)})
        status = read_status(harness.switcher.backup_dir)
        assert status["liveStore"] == {
            "config": os.path.realpath(home / ".claude.json"),
            "credentials": os.path.realpath(data_dir / ".credentials.json"),
        }
        assert _numbers(status["configSplit"]) == {5: True, 7: False}

    def test_split_logged_when_it_appears_and_when_it_clears(self, h, caplog):
        harness, _home, data_dir = h
        with caplog.at_level(logging.WARNING, logger="claude-swap"):
            harness.tick_with_usage({"5": _u(10), "7": _u(10)})
            harness.tick_with_usage({"5": _u(10), "7": _u(10)})
            _write(data_dir / ".claude.json", _identity("user5@example.com", "uuid-5"))
            harness.tick_with_usage({"5": _u(10), "7": _u(10)})
            harness.tick_with_usage({"5": _u(10), "7": _u(10)})
        lines = [r.getMessage() for r in caplog.records
                 if "Account records disagree" in r.getMessage()
                 or "agree again" in r.getMessage()]
        assert len(lines) == 2
        assert "Account records disagree" in lines[0]
        assert "agree again" in lines[1]
        assert "configSplit" not in read_status(harness.switcher.backup_dir)


class TestServiceViewMismatch:
    @pytest.fixture
    def s(self, split_home):
        home, _ = split_home
        with patch("os.geteuid", return_value=1000, create=True):
            yield _switcher(home)

    def _status(self, s, **over) -> dict:
        home = Path.home()
        doc = {
            "schemaVersion": 1,
            "lastTickAt": time.time(),
            "active": "5",
            "settings": {"intervalSeconds": 60},
            "liveStore": {
                "config": os.path.realpath(home / ".claude.json"),
                "credentials": os.path.realpath(home / ".claude" / ".credentials.json"),
            },
        }
        doc.update(over)
        write_status(s.backup_dir, doc)
        return doc

    def test_other_record_same_credential(self, s, split_home, monkeypatch):
        _home, data_dir = split_home
        self._status(s)
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(data_dir))
        block = cli._policy_view(s)[1]
        assert block["serviceViewMismatch"] == {
            "serviceConfig": os.path.realpath(Path.home() / ".claude.json"),
            "serviceActive": "5",
            "ownConfig": os.path.realpath(data_dir / ".claude.json"),
            "ownActive": "7",
        }
        assert _numbers(block["configSplit"]) == {7: True, 5: False}

    def test_reported_while_both_sides_name_one_account(self, s, split_home, monkeypatch):
        _home, data_dir = split_home
        _write(data_dir / ".claude.json", _identity("user5@example.com", "uuid-5"))
        self._status(s, active=5)
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(data_dir))
        block = cli._policy_view(s)[1]
        mismatch = block["serviceViewMismatch"]
        assert mismatch["serviceActive"] == "5" and mismatch["ownActive"] == "5"
        assert "configSplit" not in block

    def test_same_record_is_not_a_mismatch(self, s):
        self._status(s, active=5)  # int, as an older writer might
        block = cli._policy_view(s)[1]
        assert "serviceViewMismatch" not in block

    def test_other_credential_file_is_not_a_mismatch(self, s, tmp_path, monkeypatch):
        doc = self._status(s)
        doc["liveStore"]["credentials"] = str(tmp_path / "elsewhere.json")
        write_status(s.backup_dir, doc)
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(Path.home() / ".claude"))
        assert "serviceViewMismatch" not in cli._policy_view(s)[1]

    def test_stale_service_is_not_a_mismatch(self, s, split_home, monkeypatch):
        _home, data_dir = split_home
        self._status(s, lastTickAt=time.time() - 3600)
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(data_dir))
        assert "serviceViewMismatch" not in cli._policy_view(s)[1]

    def test_older_service_without_live_store(self, s, split_home, monkeypatch):
        _home, data_dir = split_home
        doc = self._status(s)
        del doc["liveStore"]
        write_status(s.backup_dir, doc)
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(data_dir))
        assert "serviceViewMismatch" not in cli._policy_view(s)[1]


def _age(path: Path, seconds: float) -> None:
    """Back-date a record: last written ``seconds`` ago."""
    t = time.time() - seconds
    os.utime(path, (t, t))


class TestUnusedRecord:
    """The other record (D/.claude.json, #7) was last written a day ago and
    an account was switched an hour ago: no process uses it."""

    @pytest.fixture
    def stale_home(self, split_home):
        home, data_dir = split_home
        s = _no_usage(_switcher(home))
        _age(data_dir / ".claude.json", 86400)
        append_history(s.backup_dir, from_number=7, to_number=5,
                       trigger="manual", at=time.time() - 3600)
        return s, home, data_dir

    def test_split_without_history_is_in_use(self, split_home):
        home, data_dir = split_home
        _age(data_dir / ".claude.json", 86400)
        split = _switcher(home)._config_split()
        assert split["stale"] is False
        assert all(r["inUse"] for r in split["records"])

    def test_record_not_written_since_the_last_switch_is_stale(self, stale_home):
        s, _home, _data_dir = stale_home
        split = s._config_split()
        assert split["stale"] is True
        assert {r["number"]: r["inUse"] for r in split["records"]} == {
            5: True, 7: False,
        }

    def test_last_switch_from_the_engine_state(self, split_home):
        home, data_dir = split_home
        s = _switcher(home)
        _age(data_dir / ".claude.json", 86400)
        (s.backup_dir / "autoswitch_state.json").write_text(
            json.dumps({"lastSwitchAt": time.time() - 3600})
        )
        assert s._config_split()["stale"] is True

    def test_record_written_since_the_last_switch_is_in_use(self, stale_home):
        s, _home, data_dir = stale_home
        _age(data_dir / ".claude.json", 600)
        split = s._config_split()
        assert split["stale"] is False
        assert all(r["inUse"] for r in split["records"])

    def test_record_a_running_service_reads_is_in_use(self, stale_home):
        s, _home, data_dir = stale_home
        doc = {
            "lastTickAt": time.time(),
            "settings": {"intervalSeconds": 60},
            "liveStore": {"config": os.path.realpath(data_dir / ".claude.json")},
        }
        write_status(s.backup_dir, doc)
        assert s._config_split()["stale"] is False
        doc["lastTickAt"] = time.time() - 3600  # no service runs any more
        write_status(s.backup_dir, doc)
        assert s._config_split()["stale"] is True

    def _session(self, data_dir: Path, monkeypatch, env):
        """A live, idle Claude session (this test's pid) with
        ``CLAUDE_CONFIG_DIR=env``; ``env`` False: its environment unreadable."""
        sessions = data_dir / "sessions"
        sessions.mkdir(exist_ok=True)
        (sessions / f"{os.getpid()}.json").write_text(json.dumps(
            {"pid": os.getpid(), "sessionId": "s", "procStart": "x"}
        ))
        monkeypatch.setattr(
            "claude_swap.process_detection.pid_matches_record", lambda *a: True
        )
        monkeypatch.setattr(
            "claude_swap.process_detection.process_config_dir",
            lambda pid: (env is not False, env or None),
        )

    def test_record_a_live_session_reads_is_in_use(
        self, stale_home, monkeypatch,
    ):
        s, home, data_dir = stale_home
        self._session(data_dir, monkeypatch, str(home / ".claude"))
        split = s._config_split()
        assert split["stale"] is False
        assert all(r["inUse"] for r in split["records"])

    def test_a_session_on_this_view_leaves_it_stale(self, stale_home, monkeypatch):
        s, _home, data_dir = stale_home
        self._session(data_dir, monkeypatch, None)
        assert s._config_split()["stale"] is True

    def test_a_session_whose_view_cannot_be_told_counts(
        self, stale_home, monkeypatch,
    ):
        s, _home, data_dir = stale_home
        self._session(data_dir, monkeypatch, False)
        assert s._config_split()["stale"] is False

    def test_a_process_environment_names_only_its_config_dir(self):
        from claude_swap.process_detection import process_config_dir

        import subprocess
        import sys

        if not Path(f"/proc/{os.getpid()}/environ").exists():
            pytest.skip("no /proc on this host")
        wait = [sys.executable, "-c",
                "import sys; print(flush=True); sys.stdin.read()"]
        for env, want in (({"CLAUDE_CONFIG_DIR": "/example/d"}, "/example/d"),
                          ({"OTHER": "x"}, None)):
            proc = subprocess.Popen(
                wait, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            )
            try:
                # Right after the start the environment still reads empty.
                proc.stdout.readline()
                assert process_config_dir(proc.pid) == (True, want)
            finally:
                proc.communicate(b"")
        assert process_config_dir(2**31 - 1) == (False, None)

    def test_an_empty_process_environment_is_not_known(self, monkeypatch):
        from claude_swap.process_detection import process_config_dir

        monkeypatch.setattr(Path, "read_bytes", lambda self: b"")
        assert process_config_dir(os.getpid()) == (False, None)

    def test_status_names_it_once_without_the_warning(self, stale_home, capsys):
        s, _home, _data_dir = stale_home
        assert s._build_status_payload()["configSplit"]["stale"] is True
        s.status()
        out = capsys.readouterr().out
        assert "Account records disagree" not in out
        assert out.count("stale unused record") == 1
        assert ".claude-home/.claude.json (CLAUDE_CONFIG_DIR=" in out
        assert "says Account-7" in out
        assert "rename it to silence this" in out

    def test_list_names_it_and_compares_the_live_credential(
        self, stale_home, capsys,
    ):
        s, _home, _data_dir = stale_home
        s._write_account_credentials("5", "user5@example.com", _creds("rt-five"))
        s._write_account_credentials("7", "user7@example.com", _creds("rt-fake"))
        payload = s.list_accounts(json_output=True)
        assert payload["configSplit"]["stale"] is True
        # This process's record is the only one in use, so the live
        # credential is #5's as far as anything here can tell.
        (msg,) = payload["duplicateAccountWarnings"]
        assert "split" not in msg
        s.list_accounts()
        out = capsys.readouterr().out
        assert "Account records disagree" not in out
        assert "stale unused record" in out

    def test_service_logs_it_once_and_never_flaps(self, stale_home, caplog):
        s, home, _data_dir = stale_home
        harness = EngineHarness(home)
        for num, email in ((5, "user5@example.com"), (7, "user7@example.com")):
            harness.seed(num, email)
        with caplog.at_level(logging.INFO, logger="claude-swap"):
            harness.tick_with_usage({"5": _u(10), "7": _u(10)})
            # Onto #7 (both records agree), then off it again.
            _write(home / ".claude.json", _identity("user7@example.com", "uuid-7"))
            harness.tick_with_usage({"5": _u(10), "7": _u(10)})
            _write(home / ".claude.json", _identity("user5@example.com", "uuid-5"))
            append_history(harness.switcher.backup_dir, from_number=7,
                           to_number=5, trigger="manual")
            harness.tick_with_usage({"5": _u(10), "7": _u(10)})
        messages = [r.getMessage() for r in caplog.records]
        assert not [m for m in messages if "Account records disagree" in m
                    or "agree again" in m or "no longer in use" in m]
        (line,) = [m for m in messages if "stale unused record" in m]
        assert "says Account-7" in line
        assert read_status(harness.switcher.backup_dir)["configSplit"][
            "stale"] is True

    def test_service_warns_when_the_record_is_written_again(
        self, stale_home, caplog,
    ):
        s, home, data_dir = stale_home
        harness = EngineHarness(home)
        for num, email in ((5, "user5@example.com"), (7, "user7@example.com")):
            harness.seed(num, email)
        with caplog.at_level(logging.INFO, logger="claude-swap"):
            harness.tick_with_usage({"5": _u(10), "7": _u(10)})
            _age(data_dir / ".claude.json", 0)  # a Claude process on D again
            harness.tick_with_usage({"5": _u(10), "7": _u(10)})
        messages = [r.getMessage() for r in caplog.records]
        assert [m for m in messages if "stale unused record" in m]
        assert [m for m in messages if "Account records disagree" in m]

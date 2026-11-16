"""Setup-token slots are never polled for usage, and are labelled.

A setup-token (``cswap add-token``) is inference-only: the usage endpoint
answers 403 every time. Detection is by the stored credential's shape, not
by the slot's email, because a login overwritten with a setup-token keeps
its real email; that case is also flagged so the user can re-add the login.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from claude_swap.json_output import account_row
from claude_swap.models import Platform
from claude_swap.switcher import (
    SETUP_TOKEN_SCOPES,
    ClaudeAccountSwitcher,
    is_setup_token_credential,
)
from claude_swap.usage_store import FetchRecord, UsageEntry, due_candidate

FAKE_SETUP = "sk-ant-oat01-FAKE-setup"
LEGACY_SCOPES = ["user:profile", "user:inference", "user:sessions:claude_code"]
USAGE = {"five_hour": {"utilization": 12.0}, "seven_day": {"utilization": 30.0}}


def _setup_token(token: str = FAKE_SETUP, scopes=None) -> str:
    return json.dumps({
        "claudeAiOauth": {
            "accessToken": token,
            "scopes": list(SETUP_TOKEN_SCOPES) if scopes is None else scopes,
        }
    })


def _login(token: str = "sk-ant-oat01-FAKE-login") -> str:
    return json.dumps({
        "claudeAiOauth": {
            "accessToken": token,
            "refreshToken": "sk-ant-ort01-FAKE",
            "expiresAt": 4102444800000,
            "scopes": LEGACY_SCOPES,
        }
    })


def _switcher() -> ClaudeAccountSwitcher:
    s = ClaudeAccountSwitcher()
    s.platform = Platform.LINUX
    s._setup_directories()
    s._init_sequence_file()
    return s


def _seed(
    s: ClaudeAccountSwitcher, num: int, email: str, creds: str, org_uuid: str = ""
) -> None:
    s._write_account_credentials(str(num), email, creds)
    s._write_account_config(str(num), email, json.dumps({
        "oauthAccount": {"emailAddress": email, "accountUuid": f"uuid-{num}"},
    }))
    data = s._get_sequence_data()
    data["accounts"][str(num)] = {
        "email": email,
        "uuid": f"uuid-{num}",
        "organizationUuid": org_uuid,
        "organizationName": "Example Org" if org_uuid else "",
        "added": "2024-01-01T00:00:00Z",
    }
    if num not in data["sequence"]:
        data["sequence"].append(num)
        data["sequence"].sort()
    s._write_json(s.sequence_file, data)


def _make_live(home: Path, email: str, creds: str, org_uuid: str = "") -> None:
    (home / ".claude" / ".credentials.json").write_text(creds)
    (home / ".claude.json").write_text(json.dumps({
        "oauthAccount": {
            "emailAddress": email,
            "accountUuid": "uuid-live",
            "organizationUuid": org_uuid,
        },
    }))


def _info(num: int, email: str, creds: str, active: bool = False, org: str = ""):
    return (num, email, "", org, active, creds, "")


class _Calls:
    def __init__(self):
        self.n = 0

    def __call__(self, _token):
        self.n += 1
        return USAGE


class TestShape:
    @pytest.mark.parametrize("creds", [
        _setup_token(),
        _setup_token(scopes=LEGACY_SCOPES),
    ])
    def test_add_token_payloads_match(self, creds):
        assert is_setup_token_credential(creds)

    @pytest.mark.parametrize("creds", [
        "",
        None,
        "sk-ant-api03-" + "k" * 40,
        _login(),
        # A refresh token or an expiry alone means a login.
        json.dumps({"claudeAiOauth": {
            "accessToken": "a", "refreshToken": "r", "scopes": ["user:inference"],
        }}),
        json.dumps({"claudeAiOauth": {
            "accessToken": "a", "expiresAt": 1, "scopes": ["user:inference"],
        }}),
        # Bare and unknown-scope blobs say nothing about what they are.
        json.dumps({"claudeAiOauth": {"accessToken": "a"}}),
        _setup_token(scopes=["user:profile", "user:inference"]),
        _setup_token(scopes=[]),
        "not json",
    ])
    def test_everything_else_does_not(self, creds):
        assert not is_setup_token_credential(creds)


class TestCollector:
    def _collect(self, s, infos, calls):
        with patch.object(s, "_live_session_pids", return_value=[]), \
             patch("claude_swap.oauth.request_usage_data", calls):
            return s._collect_usage_entries(infos)

    def test_idle_real_email_setup_token_is_not_polled(self, temp_home, caplog):
        s = _switcher()
        _seed(s, 1, "real@example.com", _setup_token())
        calls = _Calls()
        entries = self._collect(
            s, [_info(1, "real@example.com", _setup_token())], calls
        )
        assert calls.n == 0
        assert entries["1"].setup_token is True
        assert entries["1"].sentinel is None
        assert entries["1"].last_error is None
        assert FAKE_SETUP not in caplog.text

    def test_legacy_scope_setup_token_is_not_polled(self, temp_home):
        s = _switcher()
        creds = _setup_token(scopes=LEGACY_SCOPES)
        _seed(s, 1, "setup-token-1@token.local", creds)
        calls = _Calls()
        entries = self._collect(
            s, [_info(1, "setup-token-1@token.local", creds)], calls
        )
        assert calls.n == 0
        assert entries["1"].setup_token is True

    def test_active_setup_token_is_not_polled(self, temp_home):
        s = _switcher()
        _seed(s, 1, "real@example.com", _login())
        _make_live(temp_home, "real@example.com", _setup_token())
        calls = _Calls()
        entries = self._collect(
            s, [_info(1, "real@example.com", _setup_token(), active=True)], calls
        )
        assert calls.n == 0
        assert entries["1"].setup_token is True

    def test_login_is_still_polled_once(self, temp_home):
        s = _switcher()
        _seed(s, 1, "a@example.com", _login())
        calls = _Calls()
        entries = self._collect(s, [_info(1, "a@example.com", _login())], calls)
        assert calls.n == 1
        assert entries["1"].setup_token is False
        assert entries["1"].last_good is not None

    def test_old_403_state_is_not_shown(self, temp_home):
        """Rows that 403'd before this change keep lastError/backoff in the
        store forever (no fetch clears them); the read model drops them."""
        s = _switcher()
        email = "real@example.com"
        _seed(s, 1, email, _setup_token())
        s._usage_store.record(
            {"1": FetchRecord(error="http-403")}, {"1": (email, "")}
        )
        entries = self._collect(s, [_info(1, email, _setup_token())], _Calls())
        assert entries["1"].last_error is None
        assert entries["1"].backoff_until is None

    def test_observed_reading_stays_decision_trusted(self, temp_home):
        """An observe-usage reading 20 minutes old stays trusted, as it did
        while the 403 loop kept the row in failure state."""
        s = _switcher()
        email = "real@example.com"
        _seed(s, 1, email, _setup_token())
        s._usage_store.adopt({"1": (USAGE, 1200.0)}, {"1": (email, "")})
        entries = self._collect(s, [_info(1, email, _setup_token())], _Calls())
        assert entries["1"].decision_value() == USAGE


class TestDueCandidate:
    def test_setup_token_slot_is_never_the_alternate(self):
        now = 10_000.0
        entries = {
            "4": UsageEntry(setup_token=True),
            "5": UsageEntry(fetched_at=now - 9999, next_poll_at=now - 1),
        }
        assert due_candidate(["4", "5"], entries, now) == "5"
        assert due_candidate(["4"], entries, now) is None


class TestLabels:
    def test_account_row_flags_absent_by_default(self):
        row = account_row(1, "a@example.com", "", "", False, None)
        assert "setupToken" not in row
        assert "setupTokenMismatch" not in row
        row = account_row(
            1, "a@example.com", "", "", False, None,
            setup_token=True, setup_token_mismatch=True,
        )
        assert row["setupToken"] is True
        assert row["setupTokenMismatch"] is True

    def _list_json(self, s):
        with patch.object(s, "_live_session_pids", return_value=[]), \
             patch("claude_swap.oauth.request_usage_data", _Calls()):
            payload = s.list_accounts(json_output=True)
        return {row["number"]: row for row in payload["accounts"]}

    def test_overwritten_login_is_flagged(self, temp_home):
        s = _switcher()
        _seed(s, 1, "a@example.com", _login())
        _seed(s, 2, "real@example.com", _setup_token(), org_uuid="org-2")
        _seed(s, 3, "setup-token-3@token.local", _setup_token())
        _make_live(temp_home, "a@example.com", _login())
        rows = self._list_json(s)
        assert "setupToken" not in rows[1]
        assert rows[2]["setupToken"] is True
        assert rows[2]["setupTokenMismatch"] is True
        # add-token records no org: a deliberate setup-token, no mismatch.
        assert rows[3]["setupToken"] is True
        assert "setupTokenMismatch" not in rows[3]

    def test_active_slot_mismatch_follows_its_backup(self, temp_home):
        """The live setup-token says nothing about the active slot: only a
        setup-token in its own backup means its login was overwritten."""
        s = _switcher()
        _seed(s, 1, "real@example.com", _login(), org_uuid="org-1")
        _make_live(temp_home, "real@example.com", _setup_token(), "org-1")
        rows = self._list_json(s)
        assert rows[1]["active"] is True
        assert rows[1]["setupToken"] is True
        assert "setupTokenMismatch" not in rows[1]

        s._write_account_credentials("1", "real@example.com", _setup_token())
        rows = self._list_json(s)
        assert rows[1]["setupTokenMismatch"] is True

    def test_human_list_labels_and_warns(self, temp_home, capsys):
        s = _switcher()
        _seed(s, 1, "a@example.com", _login())
        _seed(s, 2, "real@example.com", _setup_token(), org_uuid="org-2")
        _make_live(temp_home, "a@example.com", _login())
        s._usage_store.record(
            {"2": FetchRecord(error="http-403")}, {"2": ("real@example.com", "org-2")}
        )
        with patch.object(s, "_live_session_pids", return_value=[]), \
             patch("claude_swap.oauth.request_usage_data", _Calls()), \
             patch("claude_swap.switcher.get_running_instances",
                   return_value=([], [])):
            s.list_accounts()
        out = capsys.readouterr()
        text = out.out + out.err
        assert "setup-token — usage not polled" in text
        assert "403" not in text
        assert "Account-2 (real@example.com) holds a setup-token" in text
        assert "cswap add --slot 2" in text
        assert FAKE_SETUP not in text

    def test_policy_rows_carry_the_flags(self, temp_home):
        from claude_swap.cli import _policy_rows

        s = _switcher()
        _seed(s, 1, "a@example.com", _login())
        _seed(s, 2, "real@example.com", _setup_token(), org_uuid="org-2")
        _make_live(temp_home, "a@example.com", _login())
        with patch.object(s, "_live_session_pids", return_value=[]):
            rows = {row["number"]: row for row in _policy_rows(s)}
        assert "setupToken" not in rows["1"]
        assert rows["2"]["setupToken"] is True
        assert rows["2"]["setupTokenMismatch"] is True

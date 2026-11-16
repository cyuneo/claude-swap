"""``liveIdentity``: whose login the live credential actually is.

The record-active slot can disagree with the credential requests go out
with (a config split, a session that cached its name). ``status --json`` and
``policy list --json`` carry the profile endpoint's answer, cached by the live
credential's fingerprint so an invocation makes at most one lookup.

Synthetic fixtures only (tmp home, fake example.com identities, fake tokens).
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from claude_swap import cli, live_identity as li
from tests.test_config_split import _no_usage, _switcher, split_home  # noqa: F401

NOW = 1_800_000_000.0


@pytest.fixture
def profile(monkeypatch):
    """Fake profile endpoint: the live token belongs to account #7."""
    calls: list[str] = []
    answer = {"value": {"uuid": "uuid-7", "email": "user7@example.com",
                        "organizationUuid": None}}

    def fake(token):
        calls.append(token)
        return answer["value"]

    monkeypatch.setattr("claude_swap.oauth.fetch_oauth_profile", fake)
    return calls, answer


def _creds(s, **oauth) -> None:
    from claude_swap.paths import get_credentials_path

    get_credentials_path().write_text(json.dumps({"claudeAiOauth": oauth}))


def _cache(s):
    return s.backup_dir / "cache" / li.CACHE_FILENAME


class TestLiveIdentity:
    def test_resolves_the_slot_the_login_belongs_to(self, split_home, profile):
        s = _switcher(split_home[0])
        live = li.live_identity(s, now=NOW)
        assert live == {"email": "user7@example.com", "slot": 7,
                        "verifiedAt": NOW, "method": "profile"}
        assert profile[0] == ["sk-fake"]

    def test_cached_until_max_age(self, split_home, profile):
        s = _switcher(split_home[0])
        li.live_identity(s, now=NOW)
        li.live_identity(s, now=NOW + li.MAX_AGE_S - 1)
        assert len(profile[0]) == 1
        live = li.live_identity(s, now=NOW + li.MAX_AGE_S + 1)
        assert len(profile[0]) == 2
        assert live["verifiedAt"] == NOW + li.MAX_AGE_S + 1

    def test_new_credential_is_looked_up_again(self, split_home, profile):
        s = _switcher(split_home[0])
        li.live_identity(s, now=NOW)
        _creds(s, accessToken="sk-fake-2", refreshToken="rt-fake-2")
        profile[1]["value"] = {"uuid": "uuid-5", "email": "user5@example.com",
                               "organizationUuid": ""}
        live = li.live_identity(s, now=NOW + 1)
        assert profile[0] == ["sk-fake", "sk-fake-2"]
        assert live["slot"] == 5

    def test_cache_holds_no_token(self, split_home, profile):
        s = _switcher(split_home[0])
        li.live_identity(s, now=NOW)
        text = _cache(s).read_text()
        assert "sk-fake" not in text and "rt-fake" not in text
        assert json.loads(text)["fingerprint"].startswith("sha256:")

    def test_setup_token_is_never_looked_up(self, split_home, profile):
        s = _switcher(split_home[0])
        _creds(s, accessToken="sk-ant-oat01-fake", scopes=["user:inference"])
        live = li.live_identity(s, now=NOW)
        assert live == {"email": None, "slot": None, "verifiedAt": None,
                        "method": "unverifiable"}
        assert profile[0] == []

    def test_failed_lookup_is_error_and_retried_later(self, split_home, profile):
        s = _switcher(split_home[0])
        profile[1]["value"] = None
        assert li.live_identity(s, now=NOW)["method"] == "error"
        li.live_identity(s, now=NOW + li.ERROR_RETRY_S - 1)
        assert len(profile[0]) == 1
        profile[1]["value"] = {"uuid": "uuid-7", "email": "user7@example.com",
                               "organizationUuid": None}
        assert li.live_identity(s, now=NOW + li.ERROR_RETRY_S + 1)["slot"] == 7

    def test_failed_recheck_keeps_the_earlier_answer(self, split_home, profile):
        s = _switcher(split_home[0])
        li.live_identity(s, now=NOW)
        profile[1]["value"] = None
        live = li.live_identity(s, now=NOW + li.MAX_AGE_S + 1)
        assert live == {"email": "user7@example.com", "slot": 7,
                        "verifiedAt": NOW, "method": "profile"}
        li.live_identity(s, now=NOW + li.MAX_AGE_S + 2)
        assert len(profile[0]) == 2

    def test_expired_access_token_is_not_sent(self, split_home, profile):
        s = _switcher(split_home[0])
        _creds(s, accessToken="sk-fake", refreshToken="rt-fake", expiresAt=1000)
        assert li.live_identity(s, now=NOW)["method"] == "error"
        assert profile[0] == []

    def test_unmanaged_account_has_no_slot(self, split_home, profile):
        s = _switcher(split_home[0])
        profile[1]["value"] = {"uuid": "uuid-x", "email": "other@example.com",
                               "organizationUuid": ""}
        assert li.live_identity(s, now=NOW)["slot"] is None

    def test_no_login_is_absent(self, split_home, profile):
        s = _switcher(split_home[0])
        from claude_swap.paths import get_credentials_path

        get_credentials_path().unlink()
        assert li.live_identity(s, now=NOW) is None
        assert profile[0] == []


class TestSlotForProfile:
    """The slot a resolved identity belongs to, by the switch-time rules."""

    DATA = {"accounts": {
        "4": {"email": "u@example.com", "uuid": "uuid-u", "organizationUuid": "org-personal"},
        "7": {"email": "u@example.com", "uuid": "uuid-u", "organizationUuid": "org-team"},
    }}

    def test_shared_uuid_across_orgs_is_picked_by_org(self):
        team = {"uuid": "uuid-u", "email": "u@example.com", "organizationUuid": "org-team"}
        assert li._slot_for_profile(self.DATA, team) == 7
        personal = dict(team, organizationUuid="org-personal")
        assert li._slot_for_profile(self.DATA, personal) == 4

    def test_uuid_with_another_org_is_not_that_slot(self):
        data = {"accounts": {"4": self.DATA["accounts"]["4"]}}
        team = {"uuid": "uuid-u", "email": "u@example.com", "organizationUuid": "org-team"}
        assert li._slot_for_profile(data, team) is None

    def test_uuid_without_org_on_either_side_still_matches(self):
        assert li._slot_for_profile(self.DATA, {"uuid": "uuid-u", "email": "u@example.com",
                                                "organizationUuid": None}) == 4

    def test_email_fallback_skips_a_slot_of_another_uuid(self):
        # a recycled email: the slot's stored uuid is another account's
        data = {"accounts": {"3": {"email": "r@example.com", "uuid": "uuid-old",
                                   "organizationUuid": ""}}}
        entry = {"uuid": "uuid-new", "email": "r@example.com", "organizationUuid": ""}
        assert li._slot_for_profile(data, entry) is None
        data["accounts"]["3"]["uuid"] = ""
        assert li._slot_for_profile(data, entry) == 3


class TestSurfaced:
    def test_status_json(self, split_home, profile):
        s = _no_usage(_switcher(split_home[0]))
        payload = s._build_status_payload()
        assert payload["active"]["number"] == 5
        assert payload["liveIdentity"]["slot"] == 7
        assert payload["liveIdentity"]["method"] == "profile"

    def test_policy_list_json(self, split_home, profile, monkeypatch, capsys):
        s = _no_usage(_switcher(split_home[0]))
        monkeypatch.setattr(cli, "ClaudeAccountSwitcher", lambda **kw: s)
        with patch("os.geteuid", return_value=1000, create=True):
            cli._policy_command(["list", "--json"])
        doc = json.loads(capsys.readouterr().out)
        assert doc["liveIdentity"]["slot"] == 7
        assert len(profile[0]) == 1

    def test_policy_list_human_makes_no_lookup(self, split_home, profile, monkeypatch, capsys):
        s = _no_usage(_switcher(split_home[0]))
        monkeypatch.setattr(cli, "ClaudeAccountSwitcher", lambda **kw: s)
        with patch("os.geteuid", return_value=1000, create=True):
            cli._policy_command(["list"])
        assert profile[0] == []

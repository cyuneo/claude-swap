"""Tests for ``cswap observe-usage``: a setup-token's usage from the status line."""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from claude_swap import cli
from claude_swap.autoswitch_files import append_history
from claude_swap.exceptions import TransferError
from claude_swap.paths import get_credentials_path
from claude_swap.json_output import usage_from_json
from claude_swap.transfer import (
    OBSERVE_HOLD_S,
    OBSERVE_MAX_AGE_S,
    OBSERVE_SWITCH_MARGIN_S,
    observe_usage,
)
from tests.test_transfer import _linux_switcher, _seed_account

TOKEN_EMAIL = "setup-token-2@token.local"
OAUTH_EMAIL = "alice@example.com"


def _login(home: Path, email: str) -> None:
    """Make ``email`` the live login in ``~/.claude.json``."""
    (home / ".claude.json").write_text(json.dumps(
        {"oauthAccount": {"emailAddress": email, "accountUuid": ""}}
    ))


def _backdate(path: Path, at: float) -> None:
    os.utime(path, (at, at))


def _switcher(home: Path, live: str = TOKEN_EMAIL):
    s = _linux_switcher(home)
    _seed_account(s, 1, OAUTH_EMAIL)
    _seed_account(s, 2, TOKEN_EMAIL)
    _login(home, live)
    # Seeding wrote sequence.json just now; a switch time it would imply
    # would refuse every reading below, so date it an hour back.
    _backdate(s.sequence_file, time.time() - 3600)
    return s


def _observation(
    age_s: float | None = 30.0,
    five_hour: dict | None = None,
    seven_day: dict | None = None,
    stream_s: float = 10.0,
    **extra,
) -> dict:
    now = time.time()
    doc: dict = {
        "schemaVersion": 1,
        "observedAt": now,
        "requestedAt": None if age_s is None else now - age_s,
        "respondedAt": None if age_s is None else now - age_s + stream_s,
    }
    if five_hour is not None:
        doc["fiveHour"] = five_hour
    if seven_day is not None:
        doc["sevenDay"] = seven_day
    if five_hour is None and seven_day is None:
        doc["fiveHour"] = {"pct": 42.0, "resetsAt": now + 3600}
        doc["sevenDay"] = {"pct": 17.0, "resetsAt": now + 3 * 86400}
    doc.update(extra)
    return doc


def _observe(s, home: Path, document) -> None:
    path = home / "observation.json"
    text = document if isinstance(document, str) else json.dumps(document)
    path.write_text(text, encoding="utf-8")
    observe_usage(s, str(path))


def _entry(s, num: str = "2"):
    email = TOKEN_EMAIL if num == "2" else OAUTH_EMAIL
    return s._usage_store.entries({num: (email, "")})[num]


class TestObserveUsage:
    def test_adopted_into_the_active_setup_token_slot(self, temp_home: Path, capsys):
        s = _switcher(temp_home)
        _observe(s, temp_home, _observation(age_s=30.0))

        entry = _entry(s)
        assert entry.last_good["five_hour"]["pct"] == 42.0
        assert entry.last_good["seven_day"]["pct"] == 17.0
        assert entry.last_good["five_hour"]["resets_at"].endswith("+00:00")
        assert entry.last_good["five_hour"]["countdown"]
        assert entry.age_s == pytest.approx(30.0, abs=5)
        assert entry.held_until == pytest.approx(time.time() + OBSERVE_HOLD_S, abs=5)
        assert _entry(s, "1").last_good is None
        err = capsys.readouterr().err
        assert "Adopted usage for slot 2" in err
        assert "@" not in err

    def test_reads_stdin(self, temp_home: Path, monkeypatch):
        s = _switcher(temp_home)
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_observation())))
        observe_usage(s, "-")
        assert _entry(s).last_good is not None

    def test_adopted_into_an_active_oauth_slot_without_a_hold(
        self, temp_home: Path, capsys
    ):
        """OAuth slots take live readings too; their own polling stays on."""
        s = _switcher(temp_home, live=OAUTH_EMAIL)
        _observe(s, temp_home, _observation())

        entry = _entry(s, "1")
        assert entry.last_good["five_hour"]["pct"] == 42.0
        assert entry.held_until is None
        err = capsys.readouterr().err
        assert "Adopted usage for slot 1" in err
        assert "@" not in err

    def test_oauth_slot_refused_too_close_to_the_switch(self, temp_home: Path, capsys):
        s = _switcher(temp_home, live=OAUTH_EMAIL)
        switched_at = time.time() - 300.0
        append_history(
            s.backup_dir, from_number=2, to_number=1, trigger="manual", at=switched_at
        )
        doc = _observation()
        doc["requestedAt"] = switched_at + OBSERVE_SWITCH_MARGIN_S - 5
        _observe(s, temp_home, doc)

        assert _entry(s, "1").last_good is None
        assert "after the last switch" in capsys.readouterr().err

    def test_oauth_slot_refused_without_a_request_time_or_when_stale(
        self, temp_home: Path, capsys
    ):
        s = _switcher(temp_home, live=OAUTH_EMAIL)
        _observe(s, temp_home, _observation(age_s=None))
        _observe(s, temp_home, _observation(age_s=OBSERVE_MAX_AGE_S + 60))
        assert _entry(s, "1").last_good is None
        err = capsys.readouterr().err
        assert "no request time" in err and "old (limit" in err

    def test_oauth_slot_refused_on_another_slots_window(self, temp_home: Path, capsys):
        s = _switcher(temp_home, live=OAUTH_EMAIL)
        now = time.time()
        _store_reading(s, "2", TOKEN_EMAIL, now + 3600, now + 3 * 86400 + 0.6)
        _observe(s, temp_home, _observation(
            seven_day={"pct": 80.0, "resetsAt": now + 3 * 86400}
        ))
        assert _entry(s, "1").last_good is None
        assert "shows slot 2's usage window" in capsys.readouterr().err

    def test_newest_wins_between_observed_and_polled(self, temp_home: Path):
        """By measurement time: an older observation never replaces a poll,
        a newer one does, and a later poll replaces it again."""
        from claude_swap.usage_store import FetchRecord

        s = _switcher(temp_home, live=OAUTH_EMAIL)
        store = s._usage_store
        ident = {"1": (OAUTH_EMAIL, "")}
        reset = _iso(time.time() + 3600)
        polled = usage_from_json({"fiveHour": {"pct": 60.0, "resetsAt": reset}})
        observed = usage_from_json({"fiveHour": {"pct": 75.0, "resetsAt": reset}})
        t0 = time.time()
        store.clock = lambda: t0
        store.record({"1": FetchRecord(usage=polled)}, ident)
        assert store.adopt({"1": (observed, 30.0)}, ident) == set()
        assert _entry(s, "1").last_good["five_hour"]["pct"] == 60.0

        store.clock = lambda: t0 + 100
        assert store.adopt({"1": (observed, 10.0)}, ident) == {"1"}
        assert _entry(s, "1").last_good["five_hour"]["pct"] == 75.0

        store.clock = lambda: t0 + 200
        store.record({"1": FetchRecord(usage=polled)}, ident)
        assert _entry(s, "1").last_good["five_hour"]["pct"] == 60.0

    def test_refused_for_an_api_key_slot(self, temp_home: Path, capsys):
        s = _switcher(temp_home)
        data = s._get_sequence_data()
        data["accounts"]["2"]["kind"] = "api_key"
        s._write_json(s.sequence_file, data)
        _observe(s, temp_home, _observation())

        assert _entry(s).last_good is None
        assert "is not an OAuth or setup-token account" in capsys.readouterr().err

    def test_refused_without_an_active_slot(self, temp_home: Path, capsys):
        s = _switcher(temp_home, live="stranger@example.com")
        _observe(s, temp_home, _observation())

        assert _entry(s).last_good is None
        err = capsys.readouterr().err
        assert "Refused: no active cswap account" in err
        assert "@" not in err

    @pytest.mark.parametrize("after_switch_s", [
        -60.0, 0.0, 119.0, OBSERVE_SWITCH_MARGIN_S,
    ])
    def test_refused_when_the_request_is_too_close_to_the_switch(
        self, temp_home: Path, capsys, after_switch_s
    ):
        s = _switcher(temp_home)
        switched_at = time.time() - 300.0
        append_history(
            s.backup_dir, from_number=1, to_number=2, trigger="manual", at=switched_at
        )
        doc = _observation()
        doc["requestedAt"] = switched_at + after_switch_s
        _observe(s, temp_home, doc)

        assert _entry(s).last_good is None
        assert "after the last switch" in capsys.readouterr().err

    def test_a_request_sent_before_the_switch_is_refused_however_late_it_lands(
        self, temp_home: Path, capsys
    ):
        """Headers arrive when streaming starts: the old account's numbers."""
        s = _switcher(temp_home)
        now = time.time()
        switched_at = now - 400.0
        append_history(
            s.backup_dir, from_number=1, to_number=2, trigger="manual", at=switched_at
        )
        doc = _observation()
        doc["requestedAt"] = switched_at - 1.0
        doc["respondedAt"] = now - 5.0
        _observe(s, temp_home, doc)

        assert _entry(s).last_good is None
        assert "after the last switch" in capsys.readouterr().err

    def test_adopted_when_the_request_was_sent_after_the_switch(self, temp_home: Path):
        s = _switcher(temp_home)
        switched_at = time.time() - 300.0
        append_history(
            s.backup_dir, from_number=1, to_number=2, trigger="manual", at=switched_at
        )
        doc = _observation()
        doc["requestedAt"] = switched_at + 121.0
        doc["respondedAt"] = switched_at + 122.0
        _observe(s, temp_home, doc)

        assert _entry(s).last_good is not None

    def test_refused_when_the_token_comes_from_the_environment(
        self, temp_home: Path, capsys
    ):
        s = _switcher(temp_home)
        _observe(s, temp_home, _observation(tokenFromEnv=True))

        assert _entry(s).last_good is None
        assert "environment variable" in capsys.readouterr().err

    def test_adopted_when_the_token_is_not_from_the_environment(
        self, temp_home: Path
    ):
        s = _switcher(temp_home)
        _observe(s, temp_home, _observation(tokenFromEnv=False))

        assert _entry(s).last_good is not None

    def test_refused_without_a_request_time(self, temp_home: Path, capsys):
        s = _switcher(temp_home)
        doc = _observation()
        doc["requestedAt"] = None
        _observe(s, temp_home, doc)

        assert _entry(s).last_good is None
        assert "no request time" in capsys.readouterr().err

    def test_engine_state_switch_time_counts(self, temp_home: Path, capsys):
        """Engines older than the switch history recorded only lastSwitchAt."""
        s = _switcher(temp_home)
        (s.backup_dir / "autoswitch_state.json").write_text(
            json.dumps({"lastSwitchAt": time.time() - 30.0})
        )
        _observe(s, temp_home, _observation(age_s=30.0))

        assert _entry(s).last_good is None
        assert "after the last switch" in capsys.readouterr().err

    def test_live_credentials_file_mtime_counts_as_the_switch(
        self, temp_home: Path, capsys
    ):
        """The switch rewrites the live login before it records the history."""
        s = _switcher(temp_home)
        now = time.time()
        append_history(
            s.backup_dir, from_number=1, to_number=2, trigger="manual", at=now - 600.0
        )
        cred_file = get_credentials_path()
        assert temp_home in cred_file.parents
        cred_file.write_text("{}")
        _backdate(cred_file, now - 300.0)
        doc = _observation()
        doc["requestedAt"] = now - 200.0
        doc["respondedAt"] = now - 10.0
        _observe(s, temp_home, doc)

        assert _entry(s).last_good is None
        assert "after the last switch" in capsys.readouterr().err

        doc["requestedAt"] = now - 170.0
        _observe(s, temp_home, doc)
        assert _entry(s).last_good is not None

    def test_sequence_file_mtime_counts_as_the_switch(self, temp_home: Path, capsys):
        """Keychain storage leaves no credentials file: sequence.json dates it."""
        s = _switcher(temp_home)
        _backdate(s.sequence_file, time.time() - 30.0)
        _observe(s, temp_home, _observation(age_s=40.0, stream_s=30.0))

        assert _entry(s).last_good is None
        assert "after the last switch" in capsys.readouterr().err

    def test_pct_over_100_is_clamped(self, temp_home: Path):
        s = _switcher(temp_home)
        now = time.time()
        _observe(s, temp_home, _observation(
            five_hour={"pct": 100.4, "resetsAt": now + 3600},
        ))

        assert _entry(s).last_good["five_hour"]["pct"] == 100

    @pytest.mark.parametrize("age_s", [None, OBSERVE_MAX_AGE_S + 30])
    def test_refused_when_stale_or_undated(self, temp_home: Path, capsys, age_s):
        s = _switcher(temp_home)
        _observe(s, temp_home, _observation(age_s=age_s))

        assert _entry(s).last_good is None
        assert "Refused:" in capsys.readouterr().err

    def test_dated_by_the_request_not_the_response(self, temp_home: Path, capsys):
        """The numbers are as of the request's start, however late it ends."""
        s = _switcher(temp_home)
        now = time.time()
        doc = _observation()
        doc["requestedAt"] = now - OBSERVE_MAX_AGE_S - 30
        doc["respondedAt"] = now - 5.0
        _observe(s, temp_home, doc)

        assert _entry(s).last_good is None
        assert "old (limit" in capsys.readouterr().err

    def test_adopted_without_a_response_time(self, temp_home: Path):
        s = _switcher(temp_home)
        doc = _observation()
        doc["respondedAt"] = None
        _observe(s, temp_home, doc)

        assert _entry(s).last_good is not None

    def test_a_window_past_its_reset_is_dropped(self, temp_home: Path):
        s = _switcher(temp_home)
        now = time.time()
        _observe(s, temp_home, _observation(
            five_hour={"pct": 99.0, "resetsAt": now - 10},
            seven_day={"pct": 17.0, "resetsAt": now + 86400},
        ))

        last_good = _entry(s).last_good
        assert "five_hour" not in last_good
        assert last_good["seven_day"]["pct"] == 17.0

    def test_refused_when_every_window_has_reset(self, temp_home: Path, capsys):
        s = _switcher(temp_home)
        now = time.time()
        _observe(s, temp_home, _observation(
            five_hour={"pct": 99.0, "resetsAt": now - 10},
            seven_day={"pct": 17.0, "resetsAt": now - 5},
        ))

        assert _entry(s).last_good is None
        assert "every window" in capsys.readouterr().err

    def test_an_older_reading_does_not_replace_a_newer_one(
        self, temp_home: Path, capsys
    ):
        s = _switcher(temp_home)
        now = time.time()
        _observe(s, temp_home, _observation(
            age_s=10.0, five_hour={"pct": 50.0, "resetsAt": now + 3600},
        ))
        _observe(s, temp_home, _observation(
            age_s=200.0, five_hour={"pct": 20.0, "resetsAt": now + 3600},
        ))

        assert _entry(s).last_good["five_hour"]["pct"] == 50.0
        assert "Kept slot 2's own reading" in capsys.readouterr().err

    @pytest.mark.parametrize("document,message", [
        ("not json", "not valid JSON"),
        ("[]", "must be a JSON object"),
        ({"schemaVersion": 2}, "schemaVersion"),
        ({"schemaVersion": 1, "observedAt": "now", "respondedAt": None,
          "fiveHour": {"pct": 1, "resetsAt": 4e9}}, "observedAt"),
        ({"schemaVersion": 1, "observedAt": 1.0, "respondedAt": True,
          "fiveHour": {"pct": 1, "resetsAt": 4e9}}, "respondedAt"),
        ({"schemaVersion": 1, "observedAt": 1.0, "respondedAt": None},
         "neither fiveHour nor sevenDay"),
        ("pct", "pct must be a number from 0 to 100"),
        ("ms_observed", "observedAt is in the future"),
        ("ms_responded", "respondedAt is in the future"),
        ("ms_requested", "requestedAt is in the future"),
        ("requested_late", "requestedAt is after respondedAt"),
        ("requested_type", "requestedAt must be epoch seconds"),
        ("env_type", "tokenFromEnv must be true or false"),
        ("nan", "pct must be a number from 0 to 100"),
        ("resets", "resetsAt must be epoch seconds"),
        ("far", "too far in the future"),
    ])
    def test_malformed_input_writes_nothing(self, temp_home: Path, document, message):
        s = _switcher(temp_home)
        now = time.time()
        if document == "pct":
            document = _observation(five_hour={"pct": -1, "resetsAt": now + 60})
        elif document == "ms_observed":
            document = _observation(observedAt=now * 1000)
        elif document == "ms_responded":
            document = _observation(respondedAt=now * 1000)
        elif document == "ms_requested":
            document = _observation(requestedAt=now * 1000)
        elif document == "requested_late":
            document = _observation(requestedAt=now - 10, respondedAt=now - 20)
        elif document == "requested_type":
            document = _observation(requestedAt="now")
        elif document == "env_type":
            document = _observation(tokenFromEnv="yes")
        elif document == "nan":
            # json.dumps writes NaN, which json.loads reads back.
            document = _observation(five_hour={"pct": float("nan"), "resetsAt": now + 60})
        elif document == "resets":
            document = _observation(
                five_hour={"pct": 1, "resetsAt": "2099-01-01T00:00:00Z"}
            )
        elif document == "far":
            document = _observation(five_hour={"pct": 1, "resetsAt": now + 30 * 86400})
        with pytest.raises(TransferError, match=message):
            _observe(s, temp_home, document)
        assert _entry(s).last_good is None
        assert not (s.backup_dir / "cache" / "usage.json").exists()


class TestObserveUsageCli:
    def test_subcommand_dispatches(self):
        with patch("claude_swap.cli.ClaudeAccountSwitcher") as switcher_cls, \
             patch("claude_swap.transfer.observe_usage") as observe_fn, \
             patch.object(sys, "argv", ["cswap", "observe-usage", "-"]), \
             patch("os.geteuid", return_value=1000, create=True), \
             patch("claude_swap.update_check.check_for_update") as update_check:
            cli.main()
        observe_fn.assert_called_once_with(switcher_cls.return_value, "-")
        # A status-line hook reads one line of stderr: no update notice.
        update_check.assert_not_called()

    def test_malformed_input_exits_non_zero(self, temp_home: Path, monkeypatch, capsys):
        s = _switcher(temp_home)
        monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
        with patch("claude_swap.cli.ClaudeAccountSwitcher", return_value=s), \
             patch.object(sys, "argv", ["cswap", "observe-usage", "-"]), \
             patch("os.geteuid", return_value=1000, create=True):
            with pytest.raises(SystemExit) as exc:
                cli.main()
        assert exc.value.code != 0
        assert "schemaVersion" in capsys.readouterr().err
        assert _entry(s).last_good is None


def _store_reading(s, num: str, email: str, five_at: float | None, seven_at: float) -> None:
    """A reading the endpoint gave for another slot: its windows' reset times."""
    windows = {"sevenDay": {"pct": 80.0, "resetsAt": _iso(seven_at)}}
    if five_at is not None:
        windows["fiveHour"] = {"pct": 90.0, "resetsAt": _iso(five_at)}
    s._usage_store.adopt({num: (usage_from_json(windows), 0.0)}, {num: (email, "")})


def _iso(at: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(at, timezone.utc).isoformat()


class TestAnotherSlotsWindow:
    """Timing cannot see every request (an interrupted reply, a background
    agent retrying on the old token): a window reset that is another slot's
    marks the numbers as that slot's."""

    def test_refused_when_the_7d_reset_is_another_slots(self, temp_home: Path, capsys):
        s = _switcher(temp_home)
        now = time.time()
        _store_reading(s, "1", OAUTH_EMAIL, now + 3600, now + 3 * 86400 + 0.6)
        _observe(s, temp_home, _observation(seven_day={"pct": 80.0, "resetsAt": now + 3 * 86400}))

        assert _entry(s).last_good is None
        err = capsys.readouterr().err
        assert "Refused: the reading for slot 2 shows slot 1's usage window" in err
        assert "@" not in err

    def test_a_shared_5h_reset_alone_does_not_refuse(self, temp_home: Path):
        # 5h resets are coarse and agree across accounts; the 7d one decides
        s = _switcher(temp_home)
        now = time.time()
        _store_reading(s, "1", OAUTH_EMAIL, now + 3600, now + 5 * 86400)
        _observe(s, temp_home, _observation(
            five_hour={"pct": 42.0, "resetsAt": now + 3600},
            seven_day={"pct": 17.0, "resetsAt": now + 3 * 86400},
        ))
        assert _entry(s).last_good is not None

    def test_with_only_a_5h_window_the_5h_reset_decides(self, temp_home: Path):
        s = _switcher(temp_home)
        now = time.time()
        _store_reading(s, "1", OAUTH_EMAIL, now + 3600, now + 5 * 86400)
        _observe(s, temp_home, _observation(five_hour={"pct": 42.0, "resetsAt": now + 3700}))
        assert _entry(s).last_good is None

    def test_a_past_or_distant_reset_of_another_slot_does_not_refuse(self, temp_home: Path):
        s = _switcher(temp_home)
        now = time.time()
        _store_reading(s, "1", OAUTH_EMAIL, None, now + 3 * 86400 + 3600)  # an hour apart
        _observe(s, temp_home, _observation(seven_day={"pct": 17.0, "resetsAt": now + 3 * 86400}))
        assert _entry(s).last_good is not None


class TestOAuthSlotReading:
    """A status-line reading on a polled (OAuth) slot."""

    def test_polled_scoped_windows_and_spend_survive(self, temp_home: Path):
        s = _switcher(temp_home, live=OAUTH_EMAIL)
        now = time.time()
        stored = {
            "five_hour": {"pct": 10.0, "resets_at": _iso(now + 3600)},
            "seven_day": {"pct": 30.0, "resets_at": _iso(now + 3 * 86400)},
            "scoped": {"seven_day_fable": {"pct": 97.0, "resets_at": _iso(now + 86400)}},
            "spend": {"used": 1.0},
        }
        s._usage_store.adopt({"1": (stored, 600.0)}, {"1": (OAUTH_EMAIL, "")})
        _observe(s, temp_home, _observation(
            five_hour={"pct": 42.0, "resetsAt": now + 3600}
        ))
        good = _entry(s, "1").last_good
        assert good["five_hour"]["pct"] == 42.0
        assert good["seven_day"]["pct"] == 30.0  # absent from the reading
        assert good["scoped"] == stored["scoped"]
        assert good["spend"] == stored["spend"]

    def test_refused_when_the_weekly_reset_is_not_the_slots_own(
        self, temp_home: Path, capsys
    ):
        s = _switcher(temp_home, live=OAUTH_EMAIL)
        now = time.time()
        s._usage_store.clock = lambda: now - 600  # the stored poll is older
        _store_reading(s, "1", OAUTH_EMAIL, now + 3600, now + 3 * 86400)
        _observe(s, temp_home, _observation(
            seven_day={"pct": 95.0, "resetsAt": now + 5 * 86400}
        ))
        assert _entry(s, "1").last_good["seven_day"]["pct"] == 80.0
        err = capsys.readouterr().err
        assert "not this slot's" in err and "@" not in err

    def test_a_rolled_over_stored_week_does_not_refuse(self, temp_home: Path):
        s = _switcher(temp_home, live=OAUTH_EMAIL)
        now = time.time()
        s._usage_store.clock = lambda: now - 600  # the stored poll is older
        _store_reading(s, "1", OAUTH_EMAIL, None, now - 60)
        s._usage_store.clock = time.time
        _observe(s, temp_home, _observation(
            seven_day={"pct": 3.0, "resetsAt": now + 7 * 86400}
        ))
        assert _entry(s, "1").last_good["seven_day"]["pct"] == 3.0

"""The engine's own races and ranking gaps (autoswitch.py).

E1: an identity-conflict quarantine outlives an ordinary refresh.
E2: unreadable usage under a pause, after failovers that found no target.
E3: an escape lands where there is room to work.
E4: a pause set while the tick decides still stops the switch.
E5: a manual switch landing during the switch is not undone.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from claude_swap import oauth
from claude_swap.account_policy import evaluate_account_policy
from claude_swap.autoswitch import (
    NoSwitchEvent,
    SwitchEvent,
    TickOutcome,
    UnquarantineEvent,
    escape_candidate,
)
from claude_swap.settings import set_setting
from tests.test_autoswitch import (
    EngineHarness,
    _R_LATER,
    _R_SOON,
    _usage,
    _usage7,
)


def _of(h: EngineHarness, cls):
    return [e for e in h.events if isinstance(e, cls)]


@pytest.fixture
def h(temp_home) -> EngineHarness:
    harness = EngineHarness(temp_home)
    harness.seed(1, "a@example.com")
    harness.seed(2, "b@example.com")
    harness.seed(3, "c@example.com")
    harness.make_live("a@example.com", 1)
    return harness


# ---------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------

_FAR = 99_999_999_999_000


def _creds(rt: str) -> str:
    return json.dumps({"claudeAiOauth": {
        "accessToken": f"sk-{rt}", "refreshToken": rt, "expiresAt": _FAR,
    }})


def _identity(uuid: str) -> dict:
    return {"uuid": uuid, "email": "x@example.com", "organizationUuid": ""}


class TestIdentityConflictQuarantine:
    def _quarantine_and_refresh(self, h: EngineHarness) -> None:
        h.engine._quarantine("2", "b@example.com", "identity-conflict")
        # An ordinary background refresh of the idle slot: the login rotates
        # and still belongs to the other account.
        h.switcher._write_account_credentials("2", "b@example.com", _creds("rt-2b"))
        h.events.clear()

    def _tick(self, h: EngineHarness, outcome: oauth.RefreshOutcome):
        with patch(
            "claude_swap.autoswitch.oauth.try_refresh_oauth_credentials",
            return_value=outcome,
        ) as refresh:
            result = h.tick_with_usage({
                "1": _usage(95), "2": _usage(0), "3": _usage(50),
            })
        return result, refresh

    def test_a_background_refresh_does_not_release_it(self, h):
        self._quarantine_and_refresh(h)
        outcome, _ = self._tick(h, oauth.RefreshOutcome(
            _creds("rt-2c"), None, _identity("uuid-somebody-else"),
        ))
        assert not _of(h, UnquarantineEvent)
        assert h.state()["quarantine"]["2"]["reason"] == "identity-conflict"
        assert outcome is TickOutcome.SWITCHED
        assert h.active_number() == 3

    def test_an_entry_from_an_older_engine_is_not_released_either(self, h):
        self._quarantine_and_refresh(h)
        h.engine._mutate_state(
            lambda s: s["quarantine"]["2"].pop("slotRecord", None)
        )
        outcome, _ = self._tick(h, oauth.RefreshOutcome(
            _creds("rt-2c"), None, _identity("uuid-somebody-else"),
        ))
        assert not _of(h, UnquarantineEvent)
        assert "2" in h.state()["quarantine"]
        assert h.active_number() == 3

    def test_a_check_that_cannot_run_keeps_it(self, h):
        self._quarantine_and_refresh(h)
        outcome, _ = self._tick(h, oauth.RefreshOutcome(None, "transient"))
        assert not _of(h, UnquarantineEvent)
        assert "2" in h.state()["quarantine"]
        assert h.active_number() == 3

    def test_no_identity_in_the_answer_keeps_it(self, h):
        self._quarantine_and_refresh(h)
        self._tick(h, oauth.RefreshOutcome(_creds("rt-2c"), None, None))
        assert not _of(h, UnquarantineEvent)
        assert "2" in h.state()["quarantine"]

    def test_one_check_per_new_login(self, h):
        self._quarantine_and_refresh(h)
        self._tick(h, oauth.RefreshOutcome(
            _creds("rt-2c"), None, _identity("uuid-somebody-else"),
        ))
        h.clock.advance(3600)
        _, refresh = self._tick(h, oauth.RefreshOutcome(
            _creds("rt-2d"), None, _identity("uuid-somebody-else"),
        ))
        refresh.assert_not_called()
        assert "2" in h.state()["quarantine"]

    def test_the_slots_own_identity_releases_it(self, h):
        self._quarantine_and_refresh(h)
        outcome, _ = self._tick(h, oauth.RefreshOutcome(
            _creds("rt-2c"), None, _identity("uuid-2"),
        ))
        [released] = _of(h, UnquarantineEvent)
        assert released.number == "2"
        assert "2" not in (h.state().get("quarantine") or {})
        assert outcome is TickOutcome.SWITCHED
        assert h.active_number() == 2

    def test_a_re_add_releases_it_without_a_refresh(self, h):
        h.engine._quarantine("2", "b@example.com", "identity-conflict")
        h.switcher._write_account_credentials("2", "b@example.com", _creds("rt-2n"))
        data = h.switcher._get_sequence_data()
        data["accounts"]["2"]["added"] = "2026-12-23T00:00:00Z"
        h.switcher._write_json(h.switcher.sequence_file, data)
        h.events.clear()
        outcome, refresh = self._tick(h, oauth.RefreshOutcome(None, "transient"))
        refresh.assert_not_called()
        assert [e.number for e in _of(h, UnquarantineEvent)] == ["2"]
        assert h.active_number() == 2

    def test_other_reasons_keep_the_fingerprint_rule(self, h):
        h.engine._quarantine("2", "b@example.com", "invalid_grant")
        h.switcher._write_account_credentials("2", "b@example.com", _creds("rt-2b"))
        h.events.clear()
        outcome, refresh = self._tick(h, oauth.RefreshOutcome(None, "transient"))
        refresh.assert_not_called()
        assert [e.number for e in _of(h, UnquarantineEvent)] == ["2"]
        assert h.active_number() == 2


# ---------------------------------------------------------------------------
# E2
# ---------------------------------------------------------------------------


class TestUnreadUnderAPause:
    def test_a_count_left_by_blocked_failovers_does_not_move_under_a_pause(self, h):
        """Failover found nowhere to go, so the count stayed at its end;
        then `pause --at-limit`. Unreadable usage is still no limit."""
        nowhere = {"1": None, "2": _usage(100), "3": _usage(100)}
        for _ in range(4):
            h.tick_with_usage(nowhere)
            h.clock.advance(60)
        assert not _of(h, SwitchEvent)
        assert h.state()["unhealthyTicks"] >= h.settings.unhealthy_ticks
        root = h.switcher.backup_dir
        set_setting(root, "autoswitch.pauseAtLimit", "true")
        set_setting(root, "autoswitch.pausedUntil", "forever")
        h.events.clear()
        for _ in range(3):
            assert h.tick_with_usage(
                {"1": None, "2": _usage(10), "3": _usage(10)}
            ) is TickOutcome.NO_ACTION
            h.clock.advance(60)
        assert not _of(h, SwitchEvent)
        assert {e.reason for e in _of(h, NoSwitchEvent)} == {"paused"}
        assert h.active_number() == 1

    def test_same_count_with_a_fresh_engine_per_tick(self, h):
        nowhere = {"1": None, "2": _usage(100), "3": _usage(100)}
        for _ in range(4):
            h.engine = h._make_engine()
            h.tick_with_usage(nowhere)
            h.clock.advance(60)
        root = h.switcher.backup_dir
        set_setting(root, "autoswitch.pauseAtLimit", "true")
        set_setting(root, "autoswitch.pausedUntil", "forever")
        h.engine = h._make_engine()
        assert h.tick_with_usage(
            {"1": None, "2": _usage(10), "3": _usage(10)}
        ) is TickOutcome.NO_ACTION
        assert not _of(h, SwitchEvent)


# ---------------------------------------------------------------------------
# E3
# ---------------------------------------------------------------------------


def _cf(temp_home, **kw) -> EngineHarness:
    harness = EngineHarness(temp_home, strategy="consume-first", **kw)
    harness.seed(1, "a@example.com")
    harness.seed(2, "b@example.com")
    harness.seed(3, "c@example.com")
    harness.make_live("a@example.com", 1)
    return harness


class TestEscapeLandsWithRoom:
    # 2 resets its week first but has 1.5% left in its 5h window; 3 has room.
    nearly_out = _usage7(98.5, 10, _R_SOON)
    roomy = _usage7(20, 10, _R_LATER)

    @pytest.mark.parametrize("capacity", [True, False])
    def test_at_limit_skips_a_nearly_spent_account(self, temp_home, capacity):
        h = _cf(temp_home, window_capacity=capacity)
        outcome = h.tick_with_usage({
            "1": _usage7(100, 10, _R_LATER), "2": self.nearly_out, "3": self.roomy,
        })
        assert outcome is TickOutcome.SWITCHED
        assert [e.trigger for e in _of(h, SwitchEvent)] == ["at-limit"]
        assert h.active_number() == 3

    def test_failover_skips_a_nearly_spent_account(self, temp_home):
        h = _cf(temp_home)
        usage = {"1": None, "2": self.nearly_out, "3": self.roomy}
        outcomes = [h.tick_with_usage(usage) for _ in range(3)]
        assert outcomes[-1] is TickOutcome.SWITCHED
        assert [e.trigger for e in _of(h, SwitchEvent)] == ["failover"]
        assert h.active_number() == 3

    def test_with_room_on_both_the_soonest_reset_still_wins(self, temp_home):
        h = _cf(temp_home)
        h.tick_with_usage({
            "1": _usage7(100, 10, _R_LATER),
            "2": _usage7(50, 10, _R_SOON),
            "3": _usage7(10, 10, _R_LATER),
        })
        assert h.active_number() == 2

    def test_nearly_spent_is_still_taken_when_nothing_has_room(self, temp_home):
        h = _cf(temp_home)
        h.tick_with_usage({
            "1": _usage7(100, 10, _R_LATER),
            "2": _usage7(98.5, 10, _R_SOON),
            "3": _usage7(99, 10, _R_LATER),
        })
        assert h.active_number() == 2

    def test_escape_candidate_takes_the_room_tier_first(self):
        statuses = {
            n: evaluate_account_policy(None, _usage(10), 90) for n in ("2", "3")
        }
        soonest = {"2": (1.0,), "3": (2.0,)}
        target, _, _ = escape_candidate(
            ["2", "3"], statuses, {"2": 1.5, "3": 80.0},
            sort_key=soonest.__getitem__,
        )
        assert target == "3"
        target, _, _ = escape_candidate(
            ["2", "3"], statuses, {"2": 50.0, "3": 80.0},
            sort_key=soonest.__getitem__,
        )
        assert target == "2"


class TestPanelMatchesTheEngine:
    """`cswap policy list` names the account the engine's escape takes."""

    def test_next_candidate_under_consume_first(self, temp_home, capsys):
        import time

        from claude_swap import cli
        from claude_swap.settings import settings_path
        from claude_swap.usage_store import FetchRecord

        h = _cf(temp_home)
        root = h.switcher.backup_dir
        settings_path(root).write_text(
            json.dumps({"autoswitch": {"strategy": "consume-first"}})
        )
        h.switcher._usage_store.clock = time.time
        soon = "2030-01-05T00:00:00Z"
        later = "2030-01-08T00:00:00Z"
        rows = {
            "1": {"five_hour": {"pct": 100.0}, "seven_day": {"pct": 10.0, "resets_at": later}},
            "2": {"five_hour": {"pct": 50.0}, "seven_day": {"pct": 10.0, "resets_at": soon}},
            "3": {"five_hour": {"pct": 10.0}, "seven_day": {"pct": 10.0, "resets_at": later}},
        }
        h.switcher._usage_store.record(
            {n: FetchRecord(usage=u) for n, u in rows.items()},
            {"1": ("a@example.com", ""), "2": ("b@example.com", ""),
             "3": ("c@example.com", "")},
        )
        capsys.readouterr()
        with patch("os.geteuid", return_value=1000, create=True):
            cli._policy_command(["list", "--json"])
        doc = json.loads(capsys.readouterr().out)
        assert doc["autoswitch"]["nextCandidate"]["number"] == "2"
        # and the engine, on the same numbers
        h.tick_with_usage({
            "1": _usage7(100, 10, _R_LATER),
            "2": _usage7(50, 10, _R_SOON),
            "3": _usage7(10, 10, _R_LATER),
        })
        assert h.active_number() == 2


# ---------------------------------------------------------------------------
# E4
# ---------------------------------------------------------------------------


class TestPauseDuringTheTick:
    def _pause_while_freshening(self, h, *, at_limit: bool):
        root = h.switcher.backup_dir

        def freshen(num, email):
            if at_limit:
                set_setting(root, "autoswitch.pauseAtLimit", "true")
            set_setting(root, "autoswitch.pausedUntil", "forever")
            return "ok"

        return patch.object(h.engine, "_freshen_target", side_effect=freshen)

    def test_a_pause_stops_a_proactive_switch(self, h):
        with self._pause_while_freshening(h, at_limit=False):
            outcome = h.tick_with_usage(
                {"1": _usage(95), "2": _usage(10), "3": _usage(50)}
            )
        assert outcome is TickOutcome.NO_ACTION
        assert not _of(h, SwitchEvent)
        assert _of(h, NoSwitchEvent)[-1].reason == "paused"
        assert h.active_number() == 1

    def test_a_full_pause_stops_an_escape(self, h):
        with self._pause_while_freshening(h, at_limit=False):
            outcome = h.tick_with_usage(
                {"1": _usage(100), "2": _usage(10), "3": _usage(50)}
            )
        assert outcome is TickOutcome.NO_ACTION
        assert h.active_number() == 1

    def test_at_limit_pause_stops_a_proactive_switch(self, h):
        with self._pause_while_freshening(h, at_limit=True):
            outcome = h.tick_with_usage(
                {"1": _usage(95), "2": _usage(10), "3": _usage(50)}
            )
        assert outcome is TickOutcome.NO_ACTION
        assert h.active_number() == 1

    def test_at_limit_pause_stops_an_unread_failover(self, h):
        usage = {"1": None, "2": _usage(10), "3": _usage(50)}
        h.tick_with_usage(usage)
        h.tick_with_usage(usage)
        with self._pause_while_freshening(h, at_limit=True):
            outcome = h.tick_with_usage(usage)
        assert outcome is TickOutcome.NO_ACTION
        assert h.active_number() == 1

    def test_at_limit_pause_lets_the_limit_escape_go(self, h):
        with self._pause_while_freshening(h, at_limit=True):
            outcome = h.tick_with_usage(
                {"1": _usage(100), "2": _usage(10), "3": _usage(50)}
            )
        assert outcome is TickOutcome.SWITCHED
        assert [e.trigger for e in _of(h, SwitchEvent)] == ["at-limit"]


# ---------------------------------------------------------------------------
# E5
# ---------------------------------------------------------------------------


class TestManualSwitchDuringTheSwitch:
    def test_a_manual_switch_landing_first_is_kept(self, h):
        real = h.switcher.switch_to
        seen = {}

        def switch_to(number, *args, **kwargs):
            seen.update(kwargs)
            # The user's own switch to 3 completes while ours prefetches.
            h.make_live("c@example.com", 3)
            return real(number, *args, **kwargs)

        with patch.object(h.switcher, "switch_to", side_effect=switch_to):
            outcome = h.tick_with_usage(
                {"1": _usage(95), "2": _usage(10), "3": _usage(50)}
            )
        assert seen.get("expected_from") == "1"
        assert outcome is TickOutcome.NO_ACTION
        assert not _of(h, SwitchEvent)
        assert _of(h, NoSwitchEvent)[-1].reason == "active-changed"
        assert h.switcher.current_account_number() == "3"
        assert "lastSwitchAt" not in h.state()

"""autoswitch.waitForIdle: a switch that can wait is held back while a chat is
in the middle of a turn, and never past the account's max line."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from claude_swap import oauth
from claude_swap.account_policy import set_account_policy
from claude_swap.autoswitch import (
    SCHEDULE_WAIT_MAX_S,
    WAIT_GAP_MAX_S,
    NoSwitchEvent,
    PolicyLimitEvent,
    SettingsReloadedEvent,
    SwitchEvent,
    TickOutcome,
)
from claude_swap.autoswitch_files import append_history, read_status
from claude_swap.process_detection import busy_chats
from claude_swap.settings import SETTING_SPECS, load_settings, set_setting
from claude_swap.usage_store import UsageEntry
from tests.test_account_policy import _of, _u, _window
from tests.test_autoswitch import EngineHarness, _iso_at
from tests.test_burn_line import H, M, _run_timeline, _switches
from tests.test_burn_line import _u as _bu


def _chats(h_or_home, *statuses, **overrides) -> None:
    """The registry holds exactly these chats, all of a live process."""
    home = getattr(h_or_home, "temp_home", h_or_home)
    folder = Path(home) / ".claude" / "sessions"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        old.unlink()
    for i, status in enumerate(statuses):
        record = {
            "pid": os.getpid(), "sessionId": f"s{i}", "cwd": "/x",
            "startedAt": 1, "kind": "interactive", "entrypoint": "cli",
        }
        if status is not None:
            record["status"] = status
        record.update(overrides)
        (folder / f"{i}.json").write_text(json.dumps(record))


def _harness(temp_home: Path, n: int = 2, live: int = 1, **kw) -> EngineHarness:
    kw.setdefault("threshold", 90.0)
    h = EngineHarness(temp_home, **kw)
    for num in range(1, n + 1):
        h.seed(num, f"u{num}@example.com")
    h.make_live(f"u{live}@example.com", live)
    return h


def _spread(temp_home: Path, **kw) -> EngineHarness:
    """A lowered line without any burn rate: the spread step 50 under a max
    line of 90."""
    kw.setdefault("spread_steps", "50,70,80")
    return _harness(temp_home, burn_rate_line=False, **kw)


def _waits(h) -> list[NoSwitchEvent]:
    return [e for e in _of(h, NoSwitchEvent) if e.reason == "waiting-idle"]


def _burning(h, pct: float, rate: float, *, minutes=(0, 3, 6), **tick):
    """Account 1 burning at ``rate`` points a minute, read every 3 minutes,
    ``pct`` on the last one."""
    t0 = h.clock.now
    out = None
    for minute in minutes:
        h.clock.now = t0 + minute * M
        out = h.tick_with_entries({
            "1": UsageEntry(
                last_good=_bu(pct - rate * (minutes[-1] - minute), t0 + 2 * H),
                fetched_at=h.clock.now, age_s=0,
            ),
            "2": UsageEntry(last_good=_bu(0, t0 + 4 * H), fetched_at=h.clock.now, age_s=0),
        })
    return out


CF = {  # consume-first: #2's week resets sooner
    "1": {"five_hour": {"pct": 50}, "seven_day": {"pct": 10, "resets_at": "2099-01-09T00:00:00+00:00"}},
    "2": {"five_hour": {"pct": 5}, "seven_day": {"pct": 10, "resets_at": "2099-01-02T00:00:00+00:00"}},
}


class TestBusyChats:
    def test_which_statuses_are_busy(self, temp_home):
        _chats(temp_home, "busy", "idle", "waiting", None, "running", "surprise", 7)
        assert busy_chats() == 2

    def test_one_chat_in_two_records_counts_once(self, temp_home):
        _chats(temp_home, "busy", "busy", sessionId="same")
        assert busy_chats() == 1

    def test_a_dead_process_is_not_busy(self, temp_home):
        _chats(temp_home, "busy")
        with patch("claude_swap.process_detection.is_pid_alive", return_value=False):
            assert busy_chats() == 0

    def test_a_recycled_pid_is_not_busy(self, temp_home):
        _chats(temp_home, "busy", procStart="12345")
        ticks = "claude_swap.process_detection.process_start_ticks"
        with patch(ticks, return_value="99999"):
            assert busy_chats() == 0
        with patch(ticks, return_value="12345"):
            assert busy_chats() == 1

    def test_no_registry_and_an_unreadable_one(self, temp_home):
        assert busy_chats() == 0
        _chats(temp_home, "busy")
        (temp_home / ".claude" / "sessions" / "0.json").write_text("{nope")
        assert busy_chats() == 0
        with patch("claude_swap.process_detection.list_sessions",
                   side_effect=PermissionError("no")):
            assert busy_chats() == 0

    def test_a_session_profile_is_not_this_login(self, temp_home):
        other = temp_home / "profile"
        _chats(other, "busy")
        assert busy_chats() == 0
        assert busy_chats(other / ".claude") == 1


    def test_chats_started_since_the_check_is_off(self, temp_home):
        _chats(temp_home, "busy", startedAt=1_000_000)
        assert busy_chats(check_off_since=None) == 1
        assert busy_chats(check_off_since=1000.0) == 0
        assert busy_chats(check_off_since=1000.001) == 1
        for odd in (None, "1000000", True, []):
            _chats(temp_home, "busy", startedAt=odd)
            assert busy_chats(check_off_since=0.5) == 1


VAR = "CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG"


def _check(h, value) -> None:
    """Claude Code's settings file with the variable at ``value`` (None: the
    check is on); a string in braces is written as it is."""
    path = h.temp_home / ".claude" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str) and value.startswith("{"):
        path.write_text(value)
        return
    env = {} if value is None else {VAR: value}
    path.write_text(json.dumps({"model": "opus", "env": {"OTHER": "x", **env}}))


def _restart(h) -> None:
    """Another process on the same files: nothing remembered."""
    h.engine._check_off_since = None
    h.engine._check_looked = False
    h.engine._idle_waits = {}


class TestAccountCheckOff:
    """Claude Code's account check turned off: a switch does not cut the chats
    started since, so only the older ones are waited for."""

    BELOW = {"1": _u(20), "2": _u(5)}
    OVER = {"1": _u(60), "2": _u(5)}

    def _seen_off(self, temp_home, **kw):
        h = _spread(temp_home, **kw)
        _check(h, "1")
        h.tick_with_usage(self.BELOW)
        h.clock.advance(60)
        return h

    def test_a_chat_started_since_is_not_waited_for(self, temp_home):
        h = self._seen_off(temp_home)
        assert h.state()["accountCheckOffSince"] == h.clock.now - 60
        _chats(h, "busy", startedAt=int((h.clock.now - 30) * 1000))
        assert h.tick_with_usage(self.OVER) is TickOutcome.SWITCHED
        assert not _waits(h)
        assert h.state()["accountCheckOffSince"] == h.clock.now - 60

    def test_a_chat_started_before_is(self, temp_home):
        h = self._seen_off(temp_home)
        _chats(h, "busy", "busy", startedAt=int((h.clock.now - 90) * 1000))
        folder = h.temp_home / ".claude" / "sessions"
        new = json.loads((folder / "1.json").read_text())
        new["startedAt"] = int((h.clock.now - 10) * 1000)
        (folder / "1.json").write_text(json.dumps(new))
        assert h.tick_with_usage(self.OVER) is TickOutcome.NO_ACTION
        assert _waits(h)[0].waiting_idle["busy"] == 1

    def test_turned_on_again_everything_is_waited_for(self, temp_home):
        h = self._seen_off(temp_home)
        _chats(h, "busy", startedAt=int(h.clock.now * 1000))
        _check(h, None)
        assert h.tick_with_usage(self.OVER) is TickOutcome.NO_ACTION
        assert "accountCheckOffSince" not in h.state()
        assert "accountCheckFile" not in h.state()
        # off once more: the time starts over, the chat is older than that
        h.clock.advance(60)
        _check(h, "1")
        assert h.tick_with_usage(self.OVER) is TickOutcome.NO_ACTION
        assert h.state()["accountCheckOffSince"] == h.clock.now

    @pytest.mark.parametrize("text", ["{nope", '{"env": "x"}', None])
    def test_an_unreadable_file_counts_as_on(self, temp_home, text):
        h = self._seen_off(temp_home)
        _chats(h, "busy", startedAt=int(h.clock.now * 1000))
        if text is None:
            (h.temp_home / ".claude" / "settings.json").unlink()
        else:
            _check(h, text)
        assert h.tick_with_usage(self.OVER) is TickOutcome.NO_ACTION
        assert len(_waits(h)) == 1

    def test_the_engines_own_environment_does_not_count(self, temp_home, monkeypatch):
        monkeypatch.setenv(VAR, "1")
        h = _spread(temp_home)
        _check(h, None)
        _chats(h, "busy", startedAt=int((h.clock.now + 5) * 1000))
        assert h.tick_with_usage(self.OVER) is TickOutcome.NO_ACTION
        assert "accountCheckOffSince" not in h.state()

    def test_kept_over_a_restart_while_the_file_is_the_same(self, temp_home):
        h = self._seen_off(temp_home)
        since = h.state()["accountCheckOffSince"]
        _restart(h)
        h.clock.advance(7200)
        h.tick_with_usage(self.BELOW)
        assert h.state()["accountCheckOffSince"] == since

    def test_starts_over_when_the_file_changed_while_no_engine_ran(self, temp_home):
        h = self._seen_off(temp_home)
        _restart(h)
        _check(h, None)
        _check(h, "yes")
        h.clock.advance(7200)
        h.tick_with_usage(self.BELOW)
        assert h.state()["accountCheckOffSince"] == h.clock.now

    def test_another_edit_of_the_file_does_not_start_it_over(self, temp_home):
        h = self._seen_off(temp_home)
        since = h.state()["accountCheckOffSince"]
        _check(h, "yes")
        h.tick_with_usage(self.BELOW)
        assert h.state()["accountCheckOffSince"] == since
        _restart(h)  # the marker followed the edit
        h.tick_with_usage(self.BELOW)
        assert h.state()["accountCheckOffSince"] == since

    @pytest.mark.parametrize("saved", ["x", True, None, 9e12])
    def test_a_damaged_record_starts_over(self, temp_home, saved):
        h = self._seen_off(temp_home)
        _restart(h)
        h.engine._mutate_state(lambda s: s.update(accountCheckOffSince=saved))
        h.tick_with_usage(self.BELOW)
        assert h.state()["accountCheckOffSince"] == h.clock.now

    def test_turned_on_between_the_decision_and_the_switch(self, temp_home):
        h = self._seen_off(temp_home)
        _chats(h, "busy", startedAt=int(h.clock.now * 1000))
        real = h.engine._perform

        def perform(*args, **kwargs):
            _check(h, None)
            return real(*args, **kwargs)

        with patch.object(h.engine, "_perform", side_effect=perform):
            assert h.tick_with_usage(self.OVER) is TickOutcome.NO_ACTION
        assert len(_waits(h)) == 1
        assert "accountCheckOffSince" not in h.state()
        assert h.state()["waitingIdle"]["account"] == "1"

    def test_dry_run_writes_nothing(self, temp_home):
        h = _spread(temp_home)
        h.engine = h._make_engine(dry_run=True)
        _check(h, "1")
        h.tick_with_usage(self.BELOW)
        assert h.engine._check_off_since == h.clock.now
        _chats(h, "busy", startedAt=int(h.clock.now * 1000))
        h.tick_with_usage(self.OVER)
        assert _switches(h)[0].dry_run and not _waits(h)
        assert h.state() == {}

    def test_a_state_file_that_cannot_be_written(self, temp_home):
        h = _spread(temp_home)
        _check(h, "1")
        with patch.object(h.engine, "_mutate_state", side_effect=OSError("full")):
            assert h.tick_with_usage(self.BELOW) is TickOutcome.NO_ACTION
        h.clock.advance(60)
        _chats(h, "busy", startedAt=int((h.clock.now - 30) * 1000))
        assert h.tick_with_usage(self.OVER) is TickOutcome.SWITCHED

    def test_policy_list_json(self, temp_home, capsys):
        from claude_swap import cli

        h = _spread(temp_home)

        def claude():
            with patch("os.geteuid", return_value=1000, create=True):
                cli._policy_command(["list", "--json"])
            return json.loads(capsys.readouterr().out)["claude"]

        assert claude() == {
            "accountDialogDisabled": False, "disableAccountDialogStored": None,
        }
        _check(h, "1")  # by hand
        assert claude() == {
            "accountDialogDisabled": True, "disableAccountDialogStored": None,
        }
        set_setting(h.switcher.backup_dir, "claude.disableAccountDialog", "false")
        assert claude() == {
            "accountDialogDisabled": True, "disableAccountDialogStored": False,
        }
        _check(h, "{nope")
        assert claude()["accountDialogDisabled"] is False


class TestBetweenTheLines:
    def test_a_busy_chat_holds_a_spread_move_back(self, temp_home):
        h = _spread(temp_home)
        _chats(h, "busy", "busy", "idle")
        assert h.tick_with_usage({"1": _u(60), "2": _u(5)}) is TickOutcome.NO_ACTION
        [wait] = _waits(h)
        assert wait.detail == (
            "2 chats busy; switching anyway at 5h 90%, or sooner if the next "
            "reading may be past it"
        )
        info = {"busy": 2, "since": h.clock.now,
                "forceAt": {"window": "5h", "pct": 90.0}, "forceAtTime": None}
        assert wait.to_json()["waitingIdle"] == info
        status = read_status(h.switcher.backup_dir)
        assert status["reason"] == "waiting-idle" and status["waitingIdle"] == info
        assert status["settings"]["waitForIdle"] is True
        # the chats are done
        h.clock.advance(60)
        _chats(h, "idle", "waiting", None)
        assert h.tick_with_usage({"1": _u(61), "2": _u(5)}) is TickOutcome.SWITCHED
        assert read_status(h.switcher.backup_dir)["waitingIdle"] is None
        assert "waitingIdle" not in h.state()

    def test_since_is_kept_while_it_waits(self, temp_home):
        h = _spread(temp_home)
        start = h.clock.now
        for busy in (("busy",), ("busy", "busy"), ("busy",)):
            _chats(h, *busy)
            h.tick_with_usage({"1": _u(60), "2": _u(5)})
            h.clock.advance(60)
        assert [w.waiting_idle["since"] for w in _waits(h)] == [start] * 3
        assert [w.waiting_idle["busy"] for w in _waits(h)] == [1, 2, 1]
        # back under the line: the wait is over
        h.tick_with_usage({"1": _u(20), "2": _u(5)})
        assert "waitingIdle" not in h.state()

    def test_the_real_reading_at_the_max_line_forces(self, temp_home):
        h = _spread(temp_home)
        _chats(h, "busy")
        assert h.tick_with_usage({"1": _u(89.9), "2": _u(5)}) is TickOutcome.NO_ACTION
        assert h.tick_with_usage({"1": _u(90), "2": _u(5)}) is TickOutcome.SWITCHED
        assert len(_waits(h)) == 1

    def test_an_account_threshold_is_its_max_line(self, temp_home):
        h = _spread(temp_home)
        h.switcher.set_account_threshold("1", "75")
        _chats(h, "busy")
        h.tick_with_usage({"1": _u(74), "2": _u(5)})
        assert _waits(h)[0].waiting_idle["forceAt"] == {"window": "5h", "pct": 75.0}
        assert h.tick_with_usage({"1": _u(75), "2": _u(5)}) is TickOutcome.SWITCHED

    def test_the_weekly_line_forces(self, temp_home):
        h = _spread(temp_home, weekly_threshold=95.0)
        _chats(h, "busy")
        h.tick_with_usage({"1": _u(60, 94), "2": _u(5)})
        assert len(_waits(h)) == 1
        assert h.tick_with_usage({"1": _u(60, 95), "2": _u(5)}) is TickOutcome.SWITCHED

    def test_no_lowered_line_no_room_to_wait(self, temp_home):
        h = _harness(temp_home, burn_rate_line=False)
        _chats(h, "busy")
        assert h.tick_with_usage({"1": _u(90), "2": _u(5)}) is TickOutcome.SWITCHED
        assert not _waits(h)

    def test_the_burn_rate_line_waits(self, temp_home):
        h = _harness(temp_home)
        _chats(h, "busy")
        assert _burning(h, 85, 1.0) is TickOutcome.NO_ACTION
        assert h.engine._own_burn_escape is False
        assert _waits(h)[-1].waiting_idle["forceAt"] == {"window": "5h", "pct": 90.0}
        _chats(h, "idle")
        assert h.tick_with_entries({
            "1": UsageEntry(last_good=_bu(85, h.clock.now + H), fetched_at=h.clock.now, age_s=0),
            "2": UsageEntry(last_good=_bu(0, h.clock.now + H), fetched_at=h.clock.now, age_s=0),
        }) is TickOutcome.SWITCHED

    def test_a_burn_that_reaches_100_forces(self, temp_home):
        h = _harness(temp_home, threshold=98.0)
        _chats(h, "busy")
        # the same early move as with nobody busy (test_burn_line.TestTonight)
        assert _run_timeline(h, observed=False) == [(15, 70.0)]
        assert [s.trigger for s in _switches(h)] == ["proactive"]

    def test_a_rate_carried_over_does_not_force(self, temp_home):
        h = _harness(temp_home)
        _chats(h, "busy")
        h.engine._burn_loaded = True
        h.engine._burn_active = "1"
        h.engine._burn_carry = (h.clock.now, {"five_hour": 10.0})
        h.tick_with_usage({"1": _u(70), "2": _u(5)})
        assert h.engine._burn_escape and not h.engine._own_burn_escape
        assert len(_waits(h)) == 1 and not _switches(h)

    def test_waiting_reads_the_account_before_its_max_line(self, temp_home):
        h = _harness(temp_home)
        _chats(h, "busy")
        t0 = h.clock.now
        seen = []
        real = h.engine._bring_poll_forward
        with patch.object(h.engine, "_bring_poll_forward",
                          side_effect=lambda *a: seen.append(a[0]) or real(*a)):
            for minute, pct in ((0, 79), (3, 82), (6, 85)):
                h.clock.now = t0 + minute * M
                seen.clear()
                h.tick_with_entries({
                    "1": UsageEntry(last_good=_bu(pct, t0 + 2 * H), fetched_at=h.clock.now,
                                    age_s=0, next_poll_at=h.clock.now + 900,
                                    poll_interval_s=180.0),
                    "2": UsageEntry(last_good=_bu(0, t0 + 4 * H), fetched_at=h.clock.now, age_s=0),
                })
        assert _waits(h) and seen == ["1"]

    def test_no_refetch_of_every_account_while_waiting(self, temp_home):
        h = _spread(temp_home)
        _chats(h, "busy")
        asked = []
        now = h.clock.now
        entries = {
            "1": UsageEntry(last_good=_u(60), fetched_at=now, age_s=0),
            "2": UsageEntry(last_good=_u(5), fetched_at=now, age_s=0),
        }

        def collect(fetch=None, **kw):
            asked.append(set(fetch or ()))
            return entries

        with patch.object(h.switcher, "usage_entries_by_account", side_effect=collect):
            h.engine.tick()
            assert _waits(h) and {"1", "2"} not in asked
            _chats(h)
            assert h.engine.tick() is TickOutcome.SWITCHED
        assert {"1", "2"} in asked


class TestNotCarriedPastTheMaxLine:
    """The real engine, usage store and poll plans on a fake network: one chat
    always busy, account 1 burning steadily."""

    @pytest.fixture(autouse=True)
    def _network(self, monkeypatch):
        monkeypatch.setattr("claude_swap.switcher._FETCH_STAGGER_S", 0)
        monkeypatch.setattr("random.random", lambda: 1.0)  # the longest gaps
        monkeypatch.setattr("claude_swap.oauth.fetch_oauth_profile", lambda *a, **k: None)
        monkeypatch.setattr(
            "claude_swap.switcher.ClaudeAccountSwitcher._live_session_pids", lambda *a: []
        )

    def _leaves_at(self, h, rate: float, *, refused=(), hours: float = 2.0) -> float | None:
        """The real usage of account 1 when it is left. ``refused``: from when
        (minutes) the next read of account 1 gets a 429."""
        _chats(h, "busy")
        t0 = h.clock.now
        pending = list(refused)

        def pct():
            return min(100.0, 20 + rate * (h.clock.now - t0) / M)

        def fetch(num, *args, **kwargs):
            if num == "1" and pending and h.clock.now - t0 >= pending[0] * M:
                pending.pop(0)
                return oauth.UsageOutcome(None, error="http-429", retry_after_s=0)
            value = _bu(pct() if num == "1" else 0, t0 + 4 * H, 5, t0 + 160 * H)
            return oauth.UsageOutcome(value)

        with patch("claude_swap.oauth.try_fetch_usage_for_account", side_effect=fetch):
            while h.clock.now - t0 < hours * H:
                outcome = h.engine.tick()
                if outcome is TickOutcome.SWITCHED:
                    return pct()
                h.clock.advance(h.engine._next_delay(outcome))
        return None

    @pytest.mark.parametrize("refused", [(), (10,), (6, 20), (14,)])
    @pytest.mark.parametrize("rate", [1.0, 2.0, 3.0, 5.0])
    def test_a_personal_limit(self, temp_home, rate, refused):
        h = _harness(temp_home, threshold=98.0)
        set_account_policy(h.switcher.backup_dir, "u1@example.com", "", max_5h=60.0)
        left = self._leaves_at(h, rate, refused=refused)
        # blind after a 429 it can jump the whole room between two readings,
        # waiting or not: then it must have left at the first one past it
        assert left <= 60.0 or not _waits(h)

    @pytest.mark.parametrize("refused", [(), (10,), (6, 20), (1, 4)])
    @pytest.mark.parametrize("rate", [1.0, 2.0, 3.0, 4.0, 5.0])
    def test_a_spread_round_without_the_burn_rate_line(self, temp_home, rate, refused):
        h = _spread(temp_home, spread_steps="50,70")
        assert self._leaves_at(h, rate, refused=refused) <= 90.0 or not _waits(h)

    @pytest.mark.parametrize("rate, refused", [
        (3.0, ()), (3.0, (10,)),
        (10.0, (3,)),  # a 429 before it has any rate
        (1.7, (20, 31, 36)),  # readings too far apart for a new rate
    ])
    def test_an_optional_move_too(self, temp_home, rate, refused):
        h = _harness(temp_home, burn_rate_line=False)
        set_account_policy(h.switcher.backup_dir, "u1@example.com", "", reserve=True)
        assert self._leaves_at(h, rate, refused=refused) <= 90.0
        assert _waits(h)

    def test_there_is_still_room_to_wait(self, temp_home):
        h = _spread(temp_home)
        left = self._leaves_at(h, 1.0)
        assert 80.0 < left <= 90.0 and _waits(h)

    def test_the_rate_holds_while_no_reading_comes(self, temp_home):
        """Samples aging out of the rate's window are not a slower burn."""
        h = _harness(temp_home)
        t0 = h.clock.now
        assert _burning(h, 45, 2.0, minutes=(0, 12, 15)) is TickOutcome.NO_ACTION
        rate = h.engine._own_rates["five_hour"]
        for minute in range(16, 34):
            h.clock.now = t0 + minute * M
            h.tick_with_entries({
                "1": UsageEntry(last_good=_bu(45, t0 + 17 * M + 2 * H),
                                fetched_at=t0 + 15 * M, age_s=0),
                "2": UsageEntry(last_good=_bu(0, t0 + 4 * H), fetched_at=h.clock.now, age_s=0),
            })
        assert h.engine._burn_tracks[("1", "five_hour")].rate(h.clock.now) is None
        assert h.engine._own_rates["five_hour"] == rate > 1.9

    def test_the_burn_rate_line_leaves_some_too(self, temp_home):
        h = _harness(temp_home)
        self._leaves_at(h, 2.0)
        assert _waits(h)

    def _row(self, h, **over):
        now = h.clock.now
        return UsageEntry(**{
            "last_good": _bu(60, now + 2 * H), "fetched_at": now, "age_s": 0, **over,
        })

    def test_no_rate_and_a_long_gap_goes(self, temp_home):
        h = _spread(temp_home)
        _chats(h, "busy")
        other = UsageEntry(last_good=_bu(0, h.clock.now + H), fetched_at=h.clock.now, age_s=0)
        h.tick_with_entries({"1": self._row(h), "2": other})
        assert len(_waits(h)) == 1
        h.clock.advance(60)
        blocked = self._row(h, backoff_until=h.clock.now + H, last_error="http-429",
                            last_429_at=h.clock.now, consecutive_failures=1)
        assert h.tick_with_entries({"1": blocked, "2": other}) is TickOutcome.SWITCHED

    def test_readings_handed_over_set_the_gap(self, temp_home):
        """A hold (the status line, another machine): the next reading comes
        after the longest gap between the last ones, not at the hold's end."""
        h = _spread(temp_home)
        _chats(h, "busy")
        t0 = h.clock.now

        def at(minute, pct):
            h.clock.now = t0 + minute * M
            return h.tick_with_entries({
                "1": self._row(h, last_good=_bu(pct, t0 + 2 * H),
                               held_until=h.clock.now + 900),
                "2": UsageEntry(last_good=_bu(0, t0 + 4 * H), fetched_at=h.clock.now, age_s=0),
            })

        for minute in range(0, 20, 2):
            assert at(minute, 44 + 2 * minute) is TickOutcome.NO_ACTION
        assert len(_waits(h)) == 8  # from the first reading over 50
        assert at(20, 84) is TickOutcome.SWITCHED  # 2 a minute for 3.5 more

    def test_a_poll_brought_forward_counts_once(self, temp_home):
        h = _harness(temp_home, burn_rate_line=False, strategy="consume-first")
        row = self._row(h, next_poll_at=h.clock.now + 900, poll_interval_s=180.0)
        for _ in range(2):
            h.engine._bring_poll_forward("1", row, h.clock.now)
        assert len(h.engine._burn_urgent_at) == 1
        assert h.engine._urgent_poll_at("1", row, h.clock.now) == h.clock.now + 60


class TestPersonalLimit:
    def _h(self, temp_home, **kw):
        h = _spread(temp_home, spread_steps="20,70", **kw)
        for email in ("u1@example.com", "u2@example.com"):
            set_account_policy(h.switcher.backup_dir, email, "", max_5h=40.0)
        _chats(h, "busy")
        return h

    def test_waits_below_it_and_goes_at_it(self, temp_home):
        h = self._h(temp_home)
        h.tick_with_usage({"1": _u(30), "2": _u(5)})
        [wait] = _waits(h)
        assert wait.waiting_idle["forceAt"] == {"window": "5h", "pct": 40.0}
        assert h.tick_with_usage({"1": _u(40), "2": _u(5)}) is TickOutcome.SWITCHED
        assert _of(h, SwitchEvent)[0].trigger == "policy-limit"
        assert len(_waits(h)) == 1


class TestNeverWaits:
    def test_at_the_limit(self, temp_home):
        h = _harness(temp_home)
        _chats(h, "busy")
        assert h.tick_with_usage({"1": _u(100), "2": _u(5)}) is TickOutcome.SWITCHED
        assert _of(h, SwitchEvent)[0].trigger == "at-limit"

    def test_failover(self, temp_home):
        h = _harness(temp_home, unhealthy_ticks=1)
        _chats(h, "busy")
        assert h.tick_with_usage({"1": None, "2": _u(5)}) is TickOutcome.SWITCHED
        assert _of(h, SwitchEvent)[0].trigger == "failover"

    @pytest.mark.parametrize("how", ["disabled", "quarantined"])
    def test_a_disabled_or_quarantined_account(self, temp_home, how):
        h = _spread(temp_home)
        _chats(h, "busy")
        if how == "disabled":
            h.switcher.set_account_disabled("1", True)
        else:
            h.engine._quarantine("1", "u1@example.com", "invalid_grant")
        assert h.tick_with_usage({"1": _u(60), "2": _u(5)}) is TickOutcome.SWITCHED

    def test_the_setting_off(self, temp_home):
        h = _spread(temp_home, wait_for_idle=False)
        _chats(h, "busy")
        with patch("claude_swap.autoswitch.busy_chats") as asked:
            assert h.tick_with_usage({"1": _u(60), "2": _u(5)}) is TickOutcome.SWITCHED
        asked.assert_not_called()

    def test_an_unreadable_registry(self, temp_home):
        h = _spread(temp_home)
        _chats(h, "busy")
        with patch("claude_swap.process_detection.list_sessions",
                   side_effect=OSError("no")):
            assert h.tick_with_usage({"1": _u(60), "2": _u(5)}) is TickOutcome.SWITCHED

    def test_a_manual_switch(self, temp_home):
        h = _spread(temp_home)
        _chats(h, "busy")
        assert h.switcher.switch_to("2", json_output=True)["switched"]

    def test_nowhere_to_go_is_not_a_wait(self, temp_home):
        h = _spread(temp_home)
        _chats(h, "busy")
        h.tick_with_usage({"1": _u(95), "2": _u(94)})
        assert not _waits(h)
        assert _of(h, NoSwitchEvent)[-1].reason == "no-qualifying-candidate"


class TestOptionalMoves:
    def test_consume_first_waits_without_end(self, temp_home):
        h = _harness(temp_home, strategy="consume-first")
        _chats(h, "busy")
        for _ in range(50):
            assert h.tick_with_usage(CF) is TickOutcome.NO_ACTION
            h.clock.advance(300)
        waits = _waits(h)
        assert len(waits) == 50
        assert waits[-1].waiting_idle["forceAt"] is None
        assert waits[-1].waiting_idle["forceAtTime"] is None
        assert waits[-1].detail == "1 chat busy; not about a limit, so no forced switch"
        _chats(h)
        assert h.tick_with_usage(CF) is TickOutcome.SWITCHED

    def test_leaving_a_reserve_waits(self, temp_home):
        h = _harness(temp_home)
        set_account_policy(h.switcher.backup_dir, "u1@example.com", "", reserve=True)
        _chats(h, "busy")
        for _ in range(3):
            h.tick_with_usage({"1": _u(50), "2": _u(5)})
            h.clock.advance(SCHEDULE_WAIT_MAX_S)
        assert len(_waits(h)) == 3 and not _switches(h)
        _chats(h)
        h.tick_with_usage({"1": _u(50), "2": _u(5)})
        assert _of(h, SwitchEvent)[0].trigger == "reserve-return"


class TestSchedule:
    USAGE = {"1": _u(10), "2": _u(5)}

    def _opens(self, h):
        """Account 2's time window is open now."""
        set_account_policy(
            h.switcher.backup_dir, "u2@example.com", "",
            schedule=(_window(h.clock.now, -60, 300),),
        )

    def test_goes_after_30_minutes_and_survives_a_restart(self, temp_home):
        h = _harness(temp_home)
        self._opens(h)
        _chats(h, "busy")
        start = h.clock.now
        h.tick_with_usage(self.USAGE)
        [wait] = _waits(h)
        assert wait.waiting_idle["forceAt"] is None
        assert wait.waiting_idle["forceAtTime"] == start + SCHEDULE_WAIT_MAX_S
        h.engine = h._make_engine()  # restarted
        h.clock.now = start + SCHEDULE_WAIT_MAX_S - 1
        assert h.tick_with_usage(self.USAGE) is TickOutcome.NO_ACTION
        assert _waits(h)[-1].waiting_idle["since"] == start
        h.clock.now = start + SCHEDULE_WAIT_MAX_S
        assert h.tick_with_usage(self.USAGE) is TickOutcome.SWITCHED
        assert _of(h, SwitchEvent)[0].trigger == "schedule"

    def test_off_its_own_schedule_is_the_same_wait(self, temp_home):
        h = _harness(temp_home)
        set_account_policy(
            h.switcher.backup_dir, "u1@example.com", "",
            schedule=(_window(h.clock.now, 120, 180),),
        )
        _chats(h, "busy")
        for _ in range(3):
            assert h.tick_with_usage(self.USAGE) is TickOutcome.NO_ACTION
            h.clock.advance(600)
        # the loud limit line once, not every tick of the wait
        assert len(_of(h, PolicyLimitEvent)) == 1 and len(_waits(h)) == 3
        assert read_status(h.switcher.backup_dir)["trigger"] == "policy-limit"
        assert h.tick_with_usage(self.USAGE) is TickOutcome.SWITCHED

    def test_off_schedule_and_at_its_line_goes_at_once(self, temp_home):
        h = _harness(temp_home)
        set_account_policy(
            h.switcher.backup_dir, "u1@example.com", "",
            schedule=(_window(h.clock.now, 120, 180),),
        )
        _chats(h, "busy")
        assert h.tick_with_usage({"1": _u(91), "2": _u(5)}) is TickOutcome.SWITCHED

    def _three_hours(self, h, usage_at) -> float | None:
        """One tick a minute; minutes until the switch, None when none came."""
        self._opens(h)
        _chats(h, "busy")
        for minute in range(180):
            if h.tick_with_usage(usage_at(minute)) is TickOutcome.SWITCHED:
                return minute
            h.clock.advance(60)
        return None

    @pytest.mark.parametrize("strategy", ["best", "consume-first"])
    def test_one_unreadable_tick_does_not_restart_it(self, temp_home, strategy):
        h = _spread(temp_home, spread_steps="50,70", strategy=strategy)
        left = self._three_hours(h, lambda m: {
            "1": _u(40), "2": _u(5) if m % 25 != 24 else None})
        assert left == 30
        assert "waitingSchedule" not in h.state()

    def test_one_tick_over_a_lowered_line_does_not_restart_it(self, temp_home):
        h = _spread(temp_home, spread_steps="50,70")
        left = self._three_hours(h, lambda m: {
            "1": _u(52 if m % 25 == 24 else 40), "2": _u(5)})
        assert left == 30
        assert "proactive" not in {s.trigger for s in _switches(h)}

    def test_over_a_lowered_line_all_the_time(self, temp_home):
        h = _spread(temp_home, n=3, spread_steps="50,70")
        start = h.clock.now
        # (3 has more room, but 2 is the one whose window is open)
        left = self._three_hours(h, lambda m: {"1": _u(52), "2": _u(20), "3": _u(5)})
        assert left == 30 and h.active_number() == 2
        info = _waits(h)[0].waiting_idle
        assert info["forceAt"] == {"window": "5h", "pct": 90.0}
        assert info["forceAtTime"] == start + SCHEDULE_WAIT_MAX_S
        clock = time.strftime("%H:%M", time.localtime(start + SCHEDULE_WAIT_MAX_S))
        assert _waits(h)[0].detail.endswith(f"; at {clock} at the latest")

    def test_a_schedule_that_ended_starts_over(self, temp_home):
        h = _spread(temp_home, spread_steps="50,70")
        start = h.clock.now
        # 2 is really at its limit for a while: nothing asks for a move
        left = self._three_hours(h, lambda m: {
            "1": _u(40), "2": _u(95 if 20 <= m < 25 else 5)})
        assert left == 25 + 30
        assert {w.waiting_idle["since"] for w in _waits(h)} == {start, start + 25 * M}

    def test_a_pause_starts_it_over(self, temp_home):
        from claude_swap.autoswitch import TickOutcome as T

        h = _harness(temp_home)
        self._opens(h)
        _chats(h, "busy")
        h.tick_with_usage(self.USAGE)
        assert "waitingSchedule" in h.state()
        set_setting(h.switcher.backup_dir, "autoswitch.pausedUntil", "forever")
        h.clock.advance(40 * M)
        assert h.tick_with_usage(self.USAGE) is T.NO_ACTION
        assert _of(h, NoSwitchEvent)[-1].reason == "paused"
        assert "waitingSchedule" not in h.state()

    def test_an_old_wait_is_not_picked_up(self, temp_home):
        h = _harness(temp_home)
        self._opens(h)
        _chats(h, "busy")
        h.tick_with_usage(self.USAGE)
        h.engine = h._make_engine()
        h.clock.advance(WAIT_GAP_MAX_S + 1)
        assert h.tick_with_usage(self.USAGE) is TickOutcome.NO_ACTION
        assert _waits(h)[-1].waiting_idle["since"] == h.clock.now

    def test_a_tick_that_could_not_judge_keeps_the_wait(self, temp_home):
        h = _harness(temp_home)
        self._opens(h)
        _chats(h, "busy")
        start = h.clock.now
        h.tick_with_usage(self.USAGE)
        h.clock.advance(60)
        h.tick_with_usage({"1": None, "2": _u(5)})
        assert _of(h, NoSwitchEvent)[-1].reason == "active-usage-unknown"
        h.clock.advance(60)
        h.tick_with_usage(self.USAGE)
        assert _waits(h)[-1].waiting_idle["since"] == start

    def test_a_damaged_record_starts_over(self, temp_home):
        h = _harness(temp_home)
        self._opens(h)
        _chats(h, "busy")
        for junk in ([], {"account": "1"}, {"account": "1", "trigger": "schedule",
                                            "since": "x", "seen": None}):
            h.engine = h._make_engine()
            h.engine._mutate_state(
                lambda s, j=junk: s.update(waitingIdle=j, waitingSchedule=j))
            h.tick_with_usage(self.USAGE)
            assert _waits(h)[-1].waiting_idle["since"] == h.clock.now


class TestUnderTheLock:
    def test_a_turn_started_since_the_decision_waits(self, temp_home):
        h = _spread(temp_home)
        # idle at both looks before the target is freshened, busy under the lock
        with patch("claude_swap.autoswitch.busy_chats", side_effect=[0, 0, 1]):
            assert h.tick_with_usage({"1": _u(60), "2": _u(5)}) is TickOutcome.NO_ACTION
        assert h.active_number() == 1 and len(_waits(h)) == 1
        assert h.state()["waitingIdle"]["since"] == h.clock.now
        assert "lastSwitchAt" not in h.state()

    def test_a_forced_move_is_not_asked_again(self, temp_home):
        h = _spread(temp_home)
        with patch("claude_swap.autoswitch.busy_chats", return_value=3) as asked:
            assert h.tick_with_usage({"1": _u(90), "2": _u(5)}) is TickOutcome.SWITCHED
        asked.assert_not_called()

    def test_the_cooldown_and_the_hold_come_first(self, temp_home):
        h = _spread(temp_home)
        _chats(h, "busy")
        append_history(h.switcher.backup_dir, from_number=2, to_number=1,
                       trigger="manual", at=h.clock.now)
        h.tick_with_usage({"1": _u(60), "2": _u(5)})
        assert _of(h, NoSwitchEvent)[-1].reason == "manual-hold"


class TestDryRun:
    def test_reports_the_wait_and_writes_nothing(self, temp_home):
        h = _spread(temp_home)
        h.engine = h._make_engine(dry_run=True)
        _chats(h, "busy")
        start = h.clock.now
        for _ in range(2):
            assert h.tick_with_usage({"1": _u(60), "2": _u(5)}) is TickOutcome.NO_ACTION
            h.clock.advance(60)
        assert [w.waiting_idle["since"] for w in _waits(h)] == [start, start]
        assert not _switches(h) and h.state() == {}
        _chats(h)
        h.tick_with_usage({"1": _u(60), "2": _u(5)})
        assert _switches(h)[0].dry_run


class TestSettingAndLog:
    def test_the_setting(self, temp_home):
        assert SETTING_SPECS["autoswitch.waitForIdle"].default is True
        h = _harness(temp_home)
        root = h.switcher.backup_dir
        set_setting(root, "autoswitch.waitForIdle", "false")
        assert load_settings(root).wait_for_idle is False
        event = SettingsReloadedEvent(settings=load_settings(root))
        assert event.to_json()["waitForIdle"] is False

    def _auto(self, argv, events=()):
        from claude_swap import cli

        with patch("claude_swap.autoswitch.AutoSwitchEngine") as engine, \
                patch("os.geteuid", return_value=1000, create=True):
            def tick():
                for event in events:
                    engine.call_args.args[2](event)
                return TickOutcome.NO_ACTION

            engine.return_value.tick.side_effect = tick
            with pytest.raises(SystemExit):
                cli._auto_command(["--once", *argv])
        return engine.call_args.args[1]

    def test_the_flag_pair(self, temp_home):
        assert self._auto([]).wait_for_idle is True
        assert self._auto(["--no-wait-for-idle"]).wait_for_idle is False
        assert self._auto(["--wait-for-idle"]).wait_for_idle is True

    def test_another_number_of_chats_is_not_a_new_line(self, temp_home, capsys):
        def wait(text):
            return NoSwitchEvent(reason="waiting-idle", detail=text)

        self._auto([], [
            wait("2 chats busy; switching anyway at 5h 98%"),
            wait("1 chat busy; switching anyway at 5h 98%"),
            wait("3 chats busy; switching anyway at 5h 98%"),
            wait("3 chats busy; switching anyway at 7d 95%"),
        ])
        out = capsys.readouterr().out
        assert out.count("waiting-idle") == 2
        assert "2 chats busy; switching anyway at 5h 98%" in out
        assert "3 chats busy; switching anyway at 7d 95%" in out

    def test_policy_list_json(self, temp_home, capsys):
        from claude_swap import cli

        h = _spread(temp_home)
        h.clock.now = time.time()
        _chats(h, "busy")
        h.tick_with_usage({"1": _u(60), "2": _u(5)})
        with patch("os.geteuid", return_value=1000, create=True):
            cli._policy_command(["list", "--json"])
            block = json.loads(capsys.readouterr().out)["autoswitch"]
        assert block["waitForIdle"] is True and block["waitForIdleStored"] is True
        assert block["service"]["waitingIdle"]["busy"] == 1
        assert block["service"]["waitingIdle"]["forceAt"] == {"window": "5h", "pct": 90.0}

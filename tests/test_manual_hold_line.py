"""A manual hold against the switch line (autoswitch.manualHoldRespectsLine),
the hold's log line, and `cswap auto --release-hold`."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import pytest

from claude_swap.autoswitch import NoSwitchEvent, SwitchEvent, TickOutcome
from claude_swap.autoswitch_files import (
    append_history,
    manual_hold_end,
    read_status,
)
from tests.test_account_policy import _of, _u
from tests.test_autoswitch import EngineHarness


def _harness(temp_home: Path, **kw) -> EngineHarness:
    kw.setdefault("threshold", 90.0)
    h = EngineHarness(temp_home, **kw)
    for num in (1, 2):
        h.seed(num, f"u{num}@example.com")
    h.make_live("u1@example.com", 1)
    return h


def _manual(h: EngineHarness, frm, to, ago: float = 0.0) -> None:
    append_history(h.switcher.backup_dir, from_number=frm, to_number=to,
                   trigger="manual", at=h.clock.now - ago)


def _held(h):
    return [e for e in _of(h, NoSwitchEvent) if e.reason == "manual-hold"]


class TestHoldYieldsToTheLine:
    def test_over_the_max_line_leaves_within_one_tick(self, temp_home):
        h = _harness(temp_home)
        _manual(h, 2, 1, ago=60)
        assert h.tick_with_usage({"1": _u(91), "2": _u(35)}) is TickOutcome.SWITCHED
        [sw] = _of(h, SwitchEvent)
        assert sw.trigger == "proactive" and h.active_number() == 2

    def test_over_the_weekly_line_leaves_too(self, temp_home):
        h = _harness(temp_home, weekly_threshold=95.0)
        _manual(h, 2, 1, ago=60)
        assert h.tick_with_usage({"1": _u(10, 96), "2": _u(35, 20)}) \
            is TickOutcome.SWITCHED
        assert h.active_number() == 2

    def test_off_the_hold_keeps_it_and_says_why(self, temp_home):
        h = _harness(temp_home, manual_hold_respects_line=False)
        _manual(h, 2, 1, ago=60)
        assert h.tick_with_usage({"1": _u(91), "2": _u(35)}) \
            is TickOutcome.NO_ACTION
        [held] = _held(h)
        assert held.line_crossed == {"window": "5h", "pct": 91.0, "line": 90.0}
        assert held.detail.endswith("; line crossed: 5h 91% ≥ 90%")
        assert held.to_json()["lineCrossed"]["pct"] == 91.0
        status = read_status(h.switcher.backup_dir)
        assert status["reason"] == "manual-hold"
        assert status["lineCrossed"] == {"window": "5h", "pct": 91.0, "line": 90.0}

    def test_a_voluntary_hold_names_no_crossing(self, temp_home):
        h = _harness(temp_home, strategy="consume-first")
        _manual(h, 2, 1, ago=60)
        h.tick_with_usage({
            "1": {"five_hour": {"pct": 50}, "seven_day": {"pct": 10, "resets_at": "2099-01-09T00:00:00+00:00"}},
            "2": {"five_hour": {"pct": 5}, "seven_day": {"pct": 10, "resets_at": "2099-01-02T00:00:00+00:00"}},
        })
        assert not _of(h, SwitchEvent)
        [held] = _held(h)
        assert held.line_crossed is None and "line crossed" not in held.detail
        assert read_status(h.switcher.backup_dir)["lineCrossed"] is None

    def test_the_check_under_the_lock_lets_it_through_too(self, temp_home):
        h = _harness(temp_home)
        _manual(h, 2, 1, ago=60)
        h.engine._line_crossed = True
        assert h.engine._hold_blocks("proactive", h.settings) is False
        assert h.engine._hold_blocks("consume-first", h.settings) is True
        assert h.engine._hold_blocks("reserve-return", h.settings) is True
        assert h.engine._hold_blocks("schedule", h.settings) is True
        h.engine._line_crossed = False  # a spread round only
        assert h.engine._hold_blocks("proactive", h.settings) is True


class TestWhatTheHoldYieldsTo:
    """Only the picked account's own line: not a rate carried from the
    account just left, not a spread round."""

    def test_a_carried_rate_does_not_undo_the_pick(self, temp_home):
        from claude_swap.usage_store import UsageEntry
        from tests.test_burn_line import H, M, _u as _bu

        h = _harness(temp_home)
        h.seed(3, "u3@example.com")
        t0 = h.clock.now
        # #1 burns 5 points a minute, polled every 3 minutes
        for minute, pct in ((0, 20), (3, 35), (6, 50)):
            h.clock.now = t0 + minute * M
            h.tick_with_entries({
                "1": UsageEntry(last_good=_bu(pct, t0 + 2 * H), fetched_at=h.clock.now, age_s=0),
                "2": UsageEntry(last_good=_bu(10, t0 + 4 * H), fetched_at=h.clock.now, age_s=0),
                "3": UsageEntry(last_good=_bu(70, t0 + 4 * H), fetched_at=h.clock.now, age_s=0),
            })
        assert h.active_number() == 1 and not _of(h, SwitchEvent)
        # the user picks #3 at 70% by hand; a minute later it has no rate of
        # its own, only #1's carried over
        h.make_live("u3@example.com", 3)
        h.clock.now = t0 + 7 * M
        _manual(h, 1, 3, ago=60)
        h.events.clear()
        h.tick_with_entries({
            "1": UsageEntry(last_good=_bu(55, t0 + 2 * H), fetched_at=h.clock.now - M, age_s=M),
            "2": UsageEntry(last_good=_bu(10, t0 + 4 * H), fetched_at=h.clock.now, age_s=0),
            "3": UsageEntry(last_good=_bu(70, t0 + 4 * H), fetched_at=h.clock.now, age_s=0),
        })
        assert _of(h, SwitchEvent) == []
        assert h.switcher.current_account_number() == "3"
        [held] = _held(h)
        assert held.line_crossed is None

    def test_a_spread_round_is_held_and_names_no_crossing(self, temp_home):
        h = _harness(temp_home, spread_steps="50,70,80", burn_rate_line=False)
        _manual(h, 2, 1, ago=60)
        assert h.tick_with_usage({"1": _u(55), "2": _u(10)}) is TickOutcome.NO_ACTION
        [held] = _held(h)
        assert held.line_crossed is None and "line crossed" not in held.detail
        assert read_status(h.switcher.backup_dir)["lineCrossed"] is None

    def test_a_spread_round_on_a_crossed_line_names_the_own_line(self, temp_home):
        h = _harness(temp_home, spread_steps="50,70,80", burn_rate_line=False,
                     manual_hold_respects_line=False)
        _manual(h, 2, 1, ago=60)
        h.tick_with_usage({"1": _u(91), "2": _u(10)})
        [held] = _held(h)
        assert held.line_crossed == {"window": "5h", "pct": 91.0, "line": 90.0}

    def test_a_personal_limit_is_the_line_of_the_note(self, temp_home):
        from claude_swap.account_policy import set_account_policy

        h = _harness(temp_home, manual_hold_respects_line=False)
        set_account_policy(h.switcher.backup_dir, "u1@example.com", "", max_5h=60)
        e = h.engine
        policy = e._load_policy()
        thresholds = e._resolve_thresholds(h.settings)
        e._line_value, e._line_margins = _u(65), {"5h": 0.0, "7d": 0.0}
        e._note_line_crossed("1", _u(65), policy, thresholds, h.settings)
        assert e._line_crossed
        assert e._line_crossed_note == {"window": "5h", "pct": 65.0, "line": 60.0}
        e._line_value = _u(55)
        e._note_line_crossed("1", _u(55), policy, thresholds, h.settings)
        assert not e._line_crossed and e._line_crossed_note is None

class TestHoldLogLine:
    def _quiet(self):
        from claude_swap.cli import QuietRepeats

        clock = [0.0]
        return QuietRepeats(clock=lambda: clock[0]), clock

    def test_a_crossed_hold_prints_every_five_minutes(self):
        q, clock = self._quiet()
        key = {"key": "manual-hold:True", "every": 300.0}
        printed = []
        for minute in range(12):
            clock[0] = minute * 60.0
            line = f"no switch: manual-hold (…; line crossed: 5h {91 + minute}% ≥ 90%)"
            printed.append(q.should_print("no-switch", line, **key))
        assert [m for m, p in enumerate(printed) if p] == [0, 5, 10]

    def test_the_human_log_passes_the_hold_key(self, temp_home, capsys):
        from claude_swap import cli

        q, clock = self._quiet()
        seen = []

        def spy(kind, text, **kw):
            seen.append(kw)
            return True

        q.should_print = spy
        event = NoSwitchEvent(reason="manual-hold", detail="x",
                              line_crossed={"window": "5h", "pct": 91, "line": 90})
        with patch.object(cli, "QuietRepeats", return_value=q), \
                patch("claude_swap.autoswitch.AutoSwitchEngine") as engine:
            engine.return_value.tick.side_effect = (
                lambda: engine.call_args.args[2](event) or TickOutcome.NO_ACTION
            )
            with patch("os.geteuid", return_value=1000, create=True):
                try:
                    cli._auto_command(["--once"])
                except SystemExit:
                    pass
        assert {"key": "manual-hold:x:5h", "every": 300.0} in seen

    def test_a_new_hold_prints_at_once(self, temp_home, capsys):
        from claude_swap import cli

        q, clock = self._quiet()
        events = [
            NoSwitchEvent(reason="manual-hold",
                          detail="switched by hand; staying on #5 until 15:04"),
            NoSwitchEvent(reason="manual-hold",
                          detail="switched by hand; staying on #3 until 15:06"),
            NoSwitchEvent(reason="manual-hold",
                          detail="switched by hand; staying on #3 until 15:06"),
        ]
        with patch.object(cli, "QuietRepeats", return_value=q), \
                patch("claude_swap.autoswitch.AutoSwitchEngine") as engine:
            def tick():
                for event in events:
                    engine.call_args.args[2](event)
                return TickOutcome.NO_ACTION

            engine.return_value.tick.side_effect = tick
            with patch("os.geteuid", return_value=1000, create=True):
                try:
                    cli._auto_command(["--once"])
                except SystemExit:
                    pass
        out = capsys.readouterr().out
        assert "#5 until 15:04" in out
        assert out.count("#3 until 15:06") == 1


class TestReleaseHold:
    def test_released_before_the_switch_does_not_count(self):
        hist = [{"at": 100.0, "to": "1", "trigger": "manual"}]
        assert manual_hold_end(hist, "1", 7200, 200.0) == 7300.0
        assert manual_hold_end(hist, "1", 7200, 200.0, released_at=150.0) is None
        assert manual_hold_end(hist, "1", 7200, 200.0, released_at=50.0) == 7300.0
        assert manual_hold_end(hist, "1", 7200, 200.0, released_at=True) == 7300.0

    def _auto(self, argv, capsys):
        from claude_swap import cli

        with patch("os.geteuid", return_value=1000, create=True):
            cli._auto_command(argv)
        return capsys.readouterr().out

    def test_release_ends_the_hold_without_switching(self, temp_home, capsys):
        from claude_swap import cli

        h = _harness(temp_home, strategy="consume-first")
        h.clock.now = time.time()
        _manual(h, 2, 1, ago=60)
        assert cli._policy_view(h.switcher)[1]["manualHoldUntil"] is not None
        out = self._auto(["--release-hold"], capsys)
        assert out.strip() == "Manual hold released on #1"
        assert h.active_number() == 1
        assert cli._policy_view(h.switcher)[1]["manualHoldUntil"] is None
        assert h.engine._manual_hold_until("1") is None
        assert "No manual hold" in self._auto(["--release-hold"], capsys)
        # the next switch by hand starts a new hold
        h.clock.now = time.time() + 5
        _manual(h, 2, 1)
        assert h.engine._manual_hold_until("1") is not None

    def test_a_stamp_a_little_ahead_is_released_too(self, temp_home, capsys):
        h = _harness(temp_home, strategy="consume-first")
        h.clock.now = time.time()
        # written by a host whose clock runs two minutes fast
        _manual(h, 2, 1, ago=-120)
        assert h.engine._manual_hold_until("1") is not None
        assert "Manual hold released" in self._auto(["--release-hold"], capsys)
        assert h.engine._manual_hold_until("1") is None

    def test_nothing_to_release_writes_nothing(self, temp_home, capsys):
        h = _harness(temp_home)
        assert "No manual hold" in self._auto(["--release-hold"], capsys)
        assert not (h.switcher.backup_dir / "autoswitch_state.json").exists()

    def test_release_does_not_start_an_engine(self, temp_home, capsys, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("engine started")

        _harness(temp_home)
        monkeypatch.setattr("claude_swap.autoswitch.AutoSwitchEngine", boom)
        self._auto(["--release-hold"], capsys)

    @pytest.mark.parametrize("other", [["--pause"], ["--resume"]])
    def test_not_with_pause_or_resume(self, temp_home, capsys, other):
        with pytest.raises(SystemExit):
            self._auto(["--release-hold", *other], capsys)


class TestUrgentPollUnderAHold:
    @pytest.mark.parametrize("respects, brought", [(True, True), (False, False)])
    def test_the_poll_comes_forward_only_when_the_hold_yields(
        self, temp_home, respects, brought
    ):
        from claude_swap.usage_store import UsageEntry

        h = _harness(temp_home, manual_hold_respects_line=respects)
        t0 = h.clock.now
        ident = {"1": ("u1@example.com", "")}
        h.switcher._usage_store.set_poll_plan({"1": (t0 + 600, 300.0)}, ident)
        entry = UsageEntry(last_good=_u(70), fetched_at=t0, next_poll_at=t0 + 600,
                           poll_interval_s=300.0)
        with patch.object(h.engine, "_manual_hold_until", return_value=t0 + 3600):
            h.engine._maybe_poll_urgently("1", entry, 70, 80, 5.0, t0)
        next_poll = h.switcher._usage_store.entries(ident)["1"].next_poll_at
        assert (next_poll < t0 + 600) is brought


class TestSetupTokenHold:
    """A setup-token's usage cannot be polled. The user's own switch to one
    holds it; without that hold the unreadable usage still fails over."""

    def _ticks(self, h, n):
        from claude_swap.usage_store import UsageEntry
        out = []
        for _ in range(n):
            out.append(h.tick_with_entries({
                "1": UsageEntry(setup_token=True),
                "2": UsageEntry(
                    last_good=_u(10), fetched_at=h.clock.now, age_s=0.0,
                ),
            }))
            h.clock.advance(60)
        return out

    def test_switched_to_by_hand_it_stays_for_the_hold(self, temp_home):
        h = _harness(temp_home)
        _manual(h, 2, 1)
        assert self._ticks(h, 5) == [TickOutcome.NO_ACTION] * 5
        assert not _of(h, SwitchEvent)
        assert len(_held(h)) == 5

    def test_after_the_hold_it_fails_over(self, temp_home):
        h = _harness(temp_home)
        _manual(h, 2, 1, ago=3 * 3600)
        assert self._ticks(h, 3)[-1] is TickOutcome.SWITCHED
        assert [e.trigger for e in _of(h, SwitchEvent)] == ["failover"]

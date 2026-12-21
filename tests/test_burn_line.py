"""Burn-rate switch line, spread (平摊) rounds and the max line (最高额度)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from claude_swap import burn_line as bl
from claude_swap.account_policy import AccountPolicy, PolicyTable
from claude_swap.autoswitch import (
    NoSwitchEvent,
    PollEvent,
    SwitchEvent,
    ThresholdMap,
    TickOutcome,
)
from claude_swap.settings import (
    ConfigError,
    SETTING_SPECS,
    normalize_spread_steps,
    parse_setting_value,
    parse_spread_steps,
)
from claude_swap.usage_store import UsageEntry
from tests.test_autoswitch import EngineHarness, _iso_at

M = 60.0
H = 3600.0


def _u(pct5: float, reset5: float, pct7: float = 40.0, reset7: float | None = None):
    return {
        "five_hour": {"pct": pct5, "resets_at": _iso_at(reset5)},
        "seven_day": {
            "pct": pct7,
            "resets_at": _iso_at(reset7 if reset7 is not None else reset5 + 50 * H),
        },
    }


def _harness(temp_home: Path, n: int = 2, **kw) -> EngineHarness:
    kw.setdefault("threshold", 98.0)
    kw.setdefault("interval_seconds", 60.0)
    h = EngineHarness(temp_home, **kw)
    for num in range(1, n + 1):
        h.seed(num, f"u{num}@example.com")
    h.make_live("u1@example.com", 1)
    return h


def _switches(h):
    return [e for e in h.events if isinstance(e, SwitchEvent)]


def _polls(h):
    return [e for e in h.events if isinstance(e, PollEvent) and e.active]


# ---------------------------------------------------------------------------
# Pure math
# ---------------------------------------------------------------------------


class TestTrack:
    def test_rate_needs_a_span(self):
        t = bl.WindowTrack()
        t.add(0, 10, 5000)
        t.add(60, 12, 5000)
        assert t.rate(60) is None  # 60s < MIN_SPAN_S
        t.add(180, 25, 5000)
        assert t.rate(180) == pytest.approx((15 - 0.5) / 3)

    def test_out_of_order_and_duplicate_readings_are_ignored(self):
        t = bl.WindowTrack()
        assert t.add(100, 10, None)
        assert not t.add(100, 50, None)
        assert not t.add(50, 50, None)
        assert len(t.samples) == 1

    def test_window_reset_clears_history(self):
        t = bl.WindowTrack()
        t.add(0, 80, 5000)
        t.add(180, 95, 5000)
        t.margin = 20
        t.add(360, 3, 5000 + 5 * H)  # new window
        assert [s.pct for s in t.samples] == [3]
        assert t.margin == 0
        t.add(540, 0, None)  # a drop alone also counts as a reset
        assert [s.pct for s in t.samples] == [0]

    def test_integer_steps_on_slow_use_keep_the_max_line(self):
        t = bl.WindowTrack()
        for i, pct in enumerate([40, 40, 41, 41, 41, 42]):
            t.add(i * 180, pct, None)
        rate = t.rate(5 * 180)
        assert rate < bl.MIN_RATE_PER_MIN
        assert bl.raw_margin(rate, bl.lead_seconds(180, 60)) == 0

    def test_latch_grows_at_once_and_relaxes_only_clearly(self):
        t = bl.WindowTrack()
        # one tick a minute: a clearly smaller margin waits out RELEASE_S
        seq = (20, 18, 21, 19, 17, 17, 16, 17, 30, 26, 30, 26, 26, 26, 26)
        assert [bl.latch(t, m, i * M) for i, m in enumerate(seq)] == [
            20, 20, 21, 21, 21, 21, 21, 17, 30, 30, 30, 30, 30, 30, 26,
        ]

    def test_latch_release_survives_a_restart(self):
        t = bl.WindowTrack()
        t.add(0.0, 40.0, None)
        bl.latch(t, 30, 0.0)
        bl.latch(t, 20, 60.0)
        doc = bl.state_to_json(bl.BurnState({("1", "five_hour"): t}, "1", (0.0, {}), []))
        back = bl.state_from_json(json.loads(json.dumps(doc))).tracks[("1", "five_hour")]
        assert back.pending == (60.0, 20.0)
        assert bl.latch(back, 20, 60.0 + bl.RELEASE_S) == 20

    def test_line_is_capped_and_floored(self):
        assert bl.burn_line(98, 0) == 98
        assert bl.burn_line(98, -5) == 98  # never above the max line
        assert bl.burn_line(98, 80) == bl.FLOOR_PCT
        assert bl.burn_line(40, 30) == 40  # a max line under the floor stays

    def test_spread_round(self):
        steps = (50.0, 70.0, 80.0)
        assert bl.spread_round(steps, 98, [10, 45], 10) == 50
        assert bl.spread_round(steps, 98, [41, 45], 10) == 70
        assert bl.spread_round(steps, 98, [61, 72], 10) == 80
        assert bl.spread_round(steps, 98, [75, 79], 10) == 98
        assert bl.spread_round(steps, 98, [], 10) == 98
        # windows reset: the round falls back by itself
        assert bl.spread_round(steps, 98, [0, 79], 10) == 50
        # a step at or above the max line is never a round
        assert bl.spread_round((50.0, 99.0), 90, [80], 10) == 90


class TestSettings:
    def test_defaults(self):
        assert SETTING_SPECS["autoswitch.burnRateLine"].default is True
        assert SETTING_SPECS["autoswitch.spreadSteps"].default is None
        assert "最高额度" in SETTING_SPECS["autoswitch.threshold"].help

    def test_parse(self):
        spec = SETTING_SPECS["autoswitch.spreadSteps"]
        assert parse_setting_value(spec, "50, 70,80") == "50,70,80"
        assert parse_spread_steps("50 70 80%") == (50.0, 70.0, 80.0)
        for bad in ("", "70,50", "50,50", "0,50", "abc", "50,100"):
            with pytest.raises(ConfigError):
                parse_setting_value(spec, bad)

    def test_lenient_load(self):
        assert normalize_spread_steps([50, 70, 80]) == "50,70,80"
        assert normalize_spread_steps("80,70") is None
        assert normalize_spread_steps(None) is None


# ---------------------------------------------------------------------------
# Tonight's timeline: 22:51 14%, 22:57 24%, 23:00 38%, 23:03 55%, 23:06 70%,
# 100% around 23:09-23:12 (5-10 points a minute from parallel agents).
# ---------------------------------------------------------------------------

POLLS = [(0, 14), (6, 24), (9, 38), (12, 55), (15, 70), (18, 85), (21, 100)]


def _real_pct(minute: float) -> float:
    """Linear between the measured points (the account's true usage)."""
    for (m0, p0), (m1, p1) in zip(POLLS, POLLS[1:]):
        if m0 <= minute <= m1:
            return p0 + (p1 - p0) * (minute - m0) / (m1 - m0)
    return 100.0


def _run_timeline(h: EngineHarness, observed: bool) -> list[tuple[float, float]]:
    """Tick every minute; account 1 is read at the 3-minute polls only, or
    every minute when the status line hands readings over. Returns the
    (minute, true pct) of each switch."""
    t0 = h.clock.now
    reset5 = t0 + 2 * H
    last_read = None
    out = []
    for minute in range(0, 24):
        now = t0 + minute * M
        if observed or any(m == minute for m, _ in POLLS):
            pct = min(100.0, round(_real_pct(minute)))
            last_read = (now, pct)
        at, pct = last_read
        entries = {
            "1": UsageEntry(
                last_good=_u(pct, reset5, 40 + pct * 0.14), fetched_at=at, age_s=now - at
            ),
            "2": UsageEntry(last_good=_u(0, t0 + 4 * H, 20), fetched_at=now, age_s=0.0),
        }
        before = len(_switches(h))
        h.tick_with_entries(entries)
        if len(_switches(h)) > before:
            out.append((minute, _real_pct(minute)))
        if h.active_number() != 1:
            break
        h.clock.advance(M)
    return out


class TestTonight:
    def test_polled_readings_switch_before_the_limit(self, temp_home):
        h = _harness(temp_home)
        switched = _run_timeline(h, observed=False)
        assert len(switched) == 1
        assert switched == [(15, 70.0)]
        assert h.active_number() == 2
        last = _polls(h)[-1].line_info
        assert last["line"] < 98 and last["burnRate5hPerMin"] > 3
        assert last["maxLine"] == 98

    def test_the_max_line_alone_hits_the_limit(self, temp_home):
        """What happened tonight: with the burn line off the 98% line only
        fires after the account already reached 100%."""
        h = _harness(temp_home, burn_rate_line=False)
        switched = _run_timeline(h, observed=False)
        assert switched and switched[0][1] >= 98

    def test_observed_readings_switch_later_but_still_in_time(self, temp_home):
        h = _harness(temp_home)
        observed = _run_timeline(h, observed=True)
        # minute 17 at a true 80%, against minute 15 at 70% on polls alone
        assert observed == [(17, 80.0)]
        assert any(p.line_info.get("leadS", 999) < 200 for p in _polls(h))

    def test_a_cooldown_yields_only_when_100_is_in_reach(self, temp_home):
        h = _harness(temp_home, cooldown_seconds=3600.0)
        h.engine._mutate_state(lambda s: s.update(lastSwitchAt=h.clock.now))
        switched = _run_timeline(h, observed=False)
        assert switched and switched[0][1] < 100

    def test_a_line_crossed_short_of_100_waits_out_the_cooldown(self, temp_home):
        h = _harness(temp_home, cooldown_seconds=3600.0)
        h.engine._mutate_state(lambda s: s.update(lastSwitchAt=h.clock.now))
        t0 = h.clock.now
        for minute, pct in ((0, 40), (3, 42), (6, 44)):
            h.clock.now = t0 + minute * M
            # a 0.5 pt/min burn with a low own line: crossed, 100% far away
            h.tick_with_entries({
                "1": UsageEntry(last_good=_u(pct, t0 + 2 * H), fetched_at=h.clock.now, age_s=0),
                "2": UsageEntry(last_good=_u(0, t0 + 4 * H), fetched_at=h.clock.now, age_s=0),
            })
        assert not _switches(h) and h.engine._burn_escape is False

    def test_a_manual_hold_yields_to_the_burn_rate_line(self, temp_home):
        h = _harness(temp_home)
        with patch.object(h.engine, "_manual_hold_until", return_value=h.clock.now + H):
            switched = _run_timeline(h, observed=False)
        # the same early move as without a hold
        assert switched == [(15, 70.0)]
        assert [s.trigger for s in _switches(h)] == ["proactive"]

    def test_a_hold_that_ignores_the_line_stands_even_with_100_in_reach(self, temp_home):
        h = _harness(temp_home, manual_hold_respects_line=False)
        with patch.object(h.engine, "_manual_hold_until", return_value=h.clock.now + H):
            switched = _run_timeline(h, observed=False)
        # no early move; only the documented limit escape at a true 100%
        assert switched == [(21, 100.0)]
        assert [s.trigger for s in _switches(h)] == ["at-limit"]
        held = [e for e in h.events if isinstance(e, NoSwitchEvent)
                and e.reason == "manual-hold"]
        assert held and all(e.line_crossed is not None for e in held)
        assert "line crossed: 5h " in held[0].detail


class TestSlowAndJitter:
    def test_slow_use_keeps_the_max_line(self, temp_home):
        h = _harness(temp_home)
        t0 = h.clock.now
        pct = 80.0
        for i in range(40):
            now = h.clock.now
            if i % 3 == 0:
                read = (now, round(pct))
            pct += 0.3  # 0.3 points a minute
            h.tick_with_entries({
                "1": UsageEntry(last_good=_u(read[1], t0 + 3 * H), fetched_at=read[0], age_s=0),
                "2": UsageEntry(last_good=_u(0, t0 + 4 * H), fetched_at=now, age_s=0),
            })
            h.clock.advance(M)
        assert not _switches(h)
        assert {p.line_info["line"] for p in _polls(h)} == {98.0}
        assert {p.line_info["reason"] for p in _polls(h)} == {"max"}

    def test_jittery_readings_do_not_oscillate(self, temp_home):
        h = _harness(temp_home)
        t0 = h.clock.now
        seq = [60, 62, 61, 63, 62, 64, 63, 65, 63, 66, 64, 66]
        for i, pct in enumerate(seq):
            h.tick_with_entries({
                "1": UsageEntry(last_good=_u(pct, t0 + 3 * H), fetched_at=h.clock.now, age_s=0),
                "2": UsageEntry(last_good=_u(0, t0 + 4 * H), fetched_at=h.clock.now, age_s=0),
            })
            h.clock.advance(180)
        assert not _switches(h)
        lines = [p.line_info["line"] for p in _polls(h)]
        assert min(lines) >= 85
        # the latch: once lowered, the line only rises by RELAX_PCT steps
        for a, b in zip(lines, lines[1:]):
            assert b <= a or b - a >= bl.RELAX_PCT

    def test_no_return_after_a_burn_switch(self, temp_home):
        h = _harness(temp_home)
        _run_timeline(h, observed=False)
        assert h.active_number() == 2
        t0 = h.clock.now
        for i in range(15):
            h.clock.advance(M)
            h.tick_with_entries({
                "1": UsageEntry(last_good=_u(72, t0 + H), fetched_at=t0, age_s=0),
                "2": UsageEntry(
                    last_good=_u(i * 0.3, t0 + 4 * H, 20), fetched_at=h.clock.now, age_s=0
                ),
            })
        assert len(_switches(h)) == 1
        assert h.active_number() == 2
        # the workload's rate carried over to the new account
        assert _polls(h)[-1].line_info["burnRate5hPerMin"] is not None


class TestUrgentPoll:
    def test_next_poll_comes_forward_within_limits(self, temp_home):
        h = _harness(temp_home)
        e = h.engine
        t0 = h.clock.now
        ident = {"1": ("u1@example.com", "")}
        store = h.switcher._usage_store
        store.set_poll_plan({"1": (t0 + 10 * M, 300.0)}, ident)
        track = e._burn_tracks.setdefault(("1", "five_hour"), bl.WindowTrack())
        track.add(t0 - 6 * M, 40, None)
        track.add(t0 - 3 * M, 55, None)
        entry = UsageEntry(
            last_good=_u(70, t0 + H), fetched_at=t0, next_poll_at=t0 + 10 * M,
            poll_interval_s=300.0,
        )
        e._maybe_poll_urgently("1", entry, 70, 80, 5.0, t0)
        row = store.entries({"1": ident["1"]})["1"]
        assert row.next_poll_at == t0 + 60.0
        assert row.poll_interval_s == 60.0

    def test_no_urgent_poll_after_a_429_or_in_dry_run(self, temp_home):
        h = _harness(temp_home)
        t0 = h.clock.now
        store = h.switcher._usage_store
        ident = {"1": ("u1@example.com", "")}
        store.set_poll_plan({"1": (t0 + 10 * M, 300.0)}, ident)
        entry = UsageEntry(
            last_good=_u(70, t0 + H), fetched_at=t0, next_poll_at=t0 + 10 * M,
            last_429_at=t0 - 60,
        )
        h.engine._maybe_poll_urgently("1", entry, 70, 80, 5.0, t0)
        assert store.entries({"1": ident["1"]})["1"].next_poll_at == t0 + 10 * M
        h.engine.dry_run = True
        entry = UsageEntry(last_good=_u(70, t0 + H), fetched_at=t0, next_poll_at=t0 + 10 * M)
        h.engine._maybe_poll_urgently("1", entry, 70, 80, 5.0, t0)
        assert store.entries({"1": ident["1"]})["1"].next_poll_at == t0 + 10 * M


# ---------------------------------------------------------------------------
# Max line cap and spread
# ---------------------------------------------------------------------------


def _apply(h, usage, *, current="1", policy=None, thresholds=None, risk=None, now=None):
    now = h.clock.now if now is None else now
    entries = {
        n: UsageEntry(last_good=v, fetched_at=now, age_s=0) for n, v in usage.items()
    }
    return h.engine._apply_dynamic_lines(
        current, entries, usage, policy or PolicyTable(),
        thresholds or ThresholdMap({}, h.settings.threshold), h.settings,
        risk or {}, set(), now=now,
    )


def _burn(h, rate_per_3min: float, start: float = 30.0, current: str = "1", **kw):
    """Feed three readings 3 minutes apart at the given rise."""
    t0 = h.clock.now
    out = None
    for i in range(3):
        usage = {current: _u(start + i * rate_per_3min, t0 + 4 * H)}
        out = _apply(h, usage, current=current, now=t0 + i * 180, **kw)
    return out


class TestMaxLineCap:
    def test_own_max5h_caps_the_burn_line(self, temp_home):
        h = _harness(temp_home)
        policy = PolicyTable({("u1@example.com", ""): AccountPolicy("u1@example.com", max_5h=60)})
        _burn(h, 15, start=10, policy=policy)
        info = h.engine._line_info
        assert info["maxLine"] == 60
        assert bl.FLOOR_PCT <= info["line"] < 60

    def test_per_account_threshold_caps_the_line(self, temp_home):
        h = _harness(temp_home)
        _burn(h, 1, thresholds=ThresholdMap({"1": 70.0}, 98.0))
        assert h.engine._line_info["line"] == 70.0
        assert h.engine._line_info["reason"] == "max"

    def test_spread_step_never_above_own_max(self, temp_home):
        h = _harness(temp_home, spread_steps="50,70,80")
        policy = PolicyTable({("u1@example.com", ""): AccountPolicy("u1@example.com", max_5h=45)})
        _apply(h, {"1": _u(20, h.clock.now + H), "2": _u(10, h.clock.now + H)}, policy=policy)
        assert h.engine._line_info["line"] == 45

    def test_projection_never_reads_as_at_limit(self, temp_home):
        h = _harness(temp_home)
        out = _burn(h, 30, start=30)
        assert out["1"]["five_hour"]["pct"] < 100
        assert h.engine._burn_escape is True


class TestSpread:
    def test_rounds_and_at_risk_exemption(self, temp_home):
        h = _harness(temp_home, n=3, spread_steps="50,70,80", burn_rate_line=False)
        r = h.clock.now + 3 * H
        usage = {"1": _u(45, r), "2": _u(10, r), "3": _u(30, r)}
        out = _apply(h, usage)
        assert h.engine._line_info["spreadStep"] == 50
        assert h.engine._line_info["spreadSteps"] == [50, 70, 80]
        assert out["1"]["five_hour"]["pct"] == 45 + 48
        # an account whose weekly quota is at risk keeps the max line
        out = _apply(h, usage, risk={"1": True})
        assert out["1"]["five_hour"]["pct"] == 45
        assert h.engine._line_info["reason"] == "max"
        # every eligible account past 50 - hysteresis: round 70, then 80, max
        _apply(h, {"1": _u(50, r), "2": _u(45, r), "3": _u(41, r)})
        assert h.engine._line_info["spreadStep"] == 70
        _apply(h, {"1": _u(70, r), "2": _u(65, r), "3": _u(61, r)})
        assert h.engine._line_info["spreadStep"] == 80
        _apply(h, {"1": _u(80, r), "2": _u(75, r), "3": _u(79, r)})
        assert h.engine._line_info["spreadStep"] == 98
        assert h.engine._line_info["reason"] == "max"
        # a window reset brings the first round back
        _apply(h, {"1": _u(80, r), "2": _u(0, r + 5 * H), "3": _u(79, r)})
        assert h.engine._line_info["spreadStep"] == 50

    def test_engine_fills_round_by_round(self, temp_home):
        h = _harness(
            temp_home, n=3, spread_steps="50,70,80", burn_rate_line=False,
            cooldown_seconds=0.0,
        )
        r = h.clock.now + 4 * H
        pcts = {"1": 45.0, "2": 10.0, "3": 30.0}

        def tick():
            h.clock.advance(M)
            h.tick_with_usage({n: _u(p, r) for n, p in pcts.items()})
            return str(h.active_number())

        assert tick() == "1"
        pcts["1"] = 50
        assert tick() == "2"  # left at step 50
        pcts["2"] = 50
        assert tick() == "3"  # #3 still below 40
        pcts["3"] = 50
        assert tick() == "3"  # round 70 now: #3 carries on
        assert h.engine._line_info["spreadStep"] == 70
        pcts["3"] = 70
        assert tick() in ("1", "2")
        assert all(s.trigger == "proactive" for s in _switches(h))

    def test_spread_off_by_default(self, temp_home):
        h = _harness(temp_home, n=2)
        _apply(h, {"1": _u(60, h.clock.now + H), "2": _u(0, h.clock.now + H)})
        assert h.engine._line_info["spreadStep"] is None
        assert h.engine._line_info["spreadSteps"] == []


class TestPayloads:
    def test_status_and_poll_event_carry_numbers_only(self, temp_home):
        h = _harness(temp_home)
        _run_timeline(h, observed=False)
        from claude_swap.autoswitch_files import read_status

        status = read_status(h.switcher.backup_dir)
        assert set(status["effectiveLine"]) >= {
            "line", "reason", "burnRate5hPerMin", "spreadStep", "spreadSteps",
        }
        assert status["settings"]["burnRateLine"] is True
        assert status["settings"]["spreadSteps"] is None
        for p in _polls(h):
            assert "@" not in repr(p.to_json().get("effectiveLine"))
            assert "@" not in p.human()
        assert any("burn" in p.human() for p in _polls(h))


class TestConsumeFirstDoesNotFlap:
    def test_left_account_is_not_pulled_back_while_the_burn_lasts(self, temp_home):
        """#1's week resets sooner, so consume-first prefers it; once the burn
        line moved the workload away it must not bounce straight back."""
        h = _harness(
            temp_home, strategy="consume-first", cooldown_seconds=300.0,
            window_capacity=False,
        )
        t0 = h.clock.now
        r5 = t0 + 2 * H
        a7, b7 = t0 + 20 * H, t0 + 100 * H
        pct = {"1": 40.0, "2": 0.0}
        for minute in range(0, 27):  # 135 points of work, 160 available
            now = h.clock.now
            active = str(h.active_number())
            if minute % 3 == 0:
                pct[active] = min(100.0, pct[active] + 15.0)  # 5 points a minute
            h.tick_with_entries({
                "1": UsageEntry(last_good=_u(pct["1"], r5, 30, a7), fetched_at=now, age_s=0),
                "2": UsageEntry(last_good=_u(pct["2"], r5, 30, b7), fetched_at=now, age_s=0),
            })
            h.clock.advance(M)
        moves = [s.trigger for s in _switches(h)]
        assert "at-limit" not in moves, moves
        assert len(moves) <= 2, moves

    def test_a_candidate_with_clearly_more_room_beats_the_wall(self, temp_home):
        """Candidates carry the burn margin, but not past the point where the
        active account would hit 100% with real room left elsewhere."""
        h = _harness(temp_home)
        r = h.clock.now + 4 * H
        out = _burn(h, 15, start=55)  # 85% at 5 pts/min: 100% is in reach
        assert h.engine._burn_escape is True
        t = h.clock.now + 360
        out = _apply(h, {"1": _u(85, r), "2": _u(70, r)}, now=t)
        assert out["2"]["five_hour"]["pct"] == 70  # 30 real vs 15: a target
        out = _apply(h, {"1": _u(85, r), "2": _u(80, r)}, now=t)
        assert out["2"]["five_hour"]["pct"] > 80  # 20 vs 15: below the gain

    def test_stored_departure_snapshot_holds_real_numbers(self, temp_home):
        h = _harness(temp_home)
        _run_timeline(h, observed=False)
        # left at a reading of 70: 30 points of real headroom, not the projection
        assert h.state()["leftHeadroom"] == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# Review fixes: real numbers for escapes and limits, poll pacing, persistence
# ---------------------------------------------------------------------------


def _entries(now: float, pcts: dict[str, float], r5: float) -> dict[str, UsageEntry]:
    return {
        n: UsageEntry(last_good=_u(p, r5), fetched_at=now, age_s=0.0)
        for n, p in pcts.items()
    }


class TestEscapeOnRealNumbers:
    def _wall(self, h, peers: dict[str, float]):
        """#1 burns 8 points a minute and is read at 100%."""
        t0 = h.clock.now
        r5 = t0 + 4 * H
        _burn(h, 24, start=30)  # 30, 54, 78: 8 points a minute
        h.clock.now = t0 + 9 * M
        h.tick_with_entries(_entries(h.clock.now, {"1": 100.0, **peers}, r5))

    def test_own_limits_do_not_hide_real_room_at_the_wall(self, temp_home):
        h = _harness(temp_home, n=3)
        root = h.switcher.backup_dir
        from claude_swap.account_policy import set_account_policy

        for email in ("u2@example.com", "u3@example.com"):
            set_account_policy(root, email, "", max_5h=90)
        self._wall(h, {"2": 60.0, "3": 55.0})
        moves = _switches(h)
        assert [s.trigger for s in moves] == ["at-limit"]
        assert h.active_number() == 3  # the most real room under its line

    def test_candidates_ranked_on_real_room_not_clamped_projections(self, temp_home):
        h = _harness(temp_home, n=3)
        self._wall(h, {"2": 90.0, "3": 55.0})
        assert h.active_number() == 3


class TestLoweredLineIsNotAPersonalLimit:
    def _setup(self, temp_home, **kw):
        h = _harness(temp_home, spread_steps="50,70,80", burn_rate_line=False, **kw)
        from claude_swap.account_policy import set_account_policy

        set_account_policy(h.switcher.backup_dir, "u1@example.com", "", max_5h=90)
        return h

    def _tick(self, h):
        r5 = h.clock.now + 4 * H
        h.tick_with_entries(_entries(h.clock.now, {"1": 50.0, "2": 10.0}, r5))

    def test_manual_hold_stands(self, temp_home):
        from claude_swap.autoswitch import PolicyLimitEvent

        h = self._setup(temp_home)
        with patch.object(h.engine, "_manual_hold_until", return_value=h.clock.now + H):
            self._tick(h)
        assert not _switches(h) and h.active_number() == 1
        assert not [e for e in h.events if isinstance(e, PolicyLimitEvent)]

    def test_cooldown_stands(self, temp_home):
        h = self._setup(temp_home, cooldown_seconds=3600.0)
        h.engine._mutate_state(lambda s: s.update(lastSwitchAt=h.clock.now))
        self._tick(h)
        assert not _switches(h) and h.active_number() == 1

    def test_without_cooldown_it_is_a_proactive_departure(self, temp_home):
        h = self._setup(temp_home, cooldown_seconds=0.0)
        self._tick(h)
        assert [s.trigger for s in _switches(h)] == ["proactive"]


class TestUrgentPollGuards:
    def _entry(self, t0):
        return UsageEntry(
            last_good=_u(70, t0 + H), fetched_at=t0, next_poll_at=t0 + 10 * M,
            poll_interval_s=300.0,
        )

    def _next(self, h):
        return h.switcher._usage_store.entries(
            {"1": ("u1@example.com", "")}
        )["1"].next_poll_at

    def _plan(self, h, t0):
        h.switcher._usage_store.set_poll_plan(
            {"1": (t0 + 10 * M, 300.0)}, {"1": ("u1@example.com", "")}
        )

    def test_not_at_or_over_the_line_or_at_100(self, temp_home):
        h = _harness(temp_home)
        t0 = h.clock.now
        self._plan(h, t0)
        h.engine._maybe_poll_urgently("1", self._entry(t0), 80, 80, 5.0, t0)
        h.engine._maybe_poll_urgently("1", self._entry(t0), 100, 98, 5.0, t0)
        assert self._next(h) == t0 + 10 * M

    def test_not_while_paused(self, temp_home):
        h = _harness(temp_home)
        t0 = h.clock.now
        self._plan(h, t0)
        h.engine._paused_until = "forever"
        h.engine._maybe_poll_urgently("1", self._entry(t0), 70, 80, 5.0, t0)
        assert self._next(h) == t0 + 10 * M
        # a pause that still switches at the limit has to see it coming
        h.engine._pause_at_limit = True
        h.engine._maybe_poll_urgently("1", self._entry(t0), 90, 100, 5.0, t0)
        assert self._next(h) == t0 + M

    def test_capped_per_hour(self, temp_home):
        from claude_swap import poll_policy

        h = _harness(temp_home)
        t0 = h.clock.now
        for i in range(poll_policy.BURN_URGENT_MAX_PER_HOUR + 3):
            self._plan(h, t0 + i)
            h.engine._maybe_poll_urgently("1", self._entry(t0 + i), 70, 80, 5.0, t0 + i)
        assert len(h.engine._burn_urgent_at) == poll_policy.BURN_URGENT_MAX_PER_HOUR
        assert self._next(h) == t0 + poll_policy.BURN_URGENT_MAX_PER_HOUR + 2 + 10 * M


class TestReadingGap:
    def test_a_backoff_widens_the_margin(self, temp_home):
        def line_with(**entry_kw):
            h = _harness(temp_home)
            _burn(h, 9, start=20)  # 3 points a minute
            now = h.clock.now + 6 * M + 1
            if "backoff_until" in entry_kw:
                entry_kw["backoff_until"] += now
            usage = {"1": _u(38, h.clock.now + 4 * H)}
            entries = {"1": UsageEntry(last_good=usage["1"], fetched_at=now, age_s=0, **entry_kw)}
            h.engine._apply_dynamic_lines(
                "1", entries, usage, PolicyTable(), ThresholdMap({}, 98.0),
                h.settings, {}, set(), learn=False, now=now + 200,
            )
            return h.engine._line_info

        normal = line_with(poll_interval_s=180.0)
        backed_off = line_with(poll_interval_s=180.0, backoff_until=900.0)
        assert backed_off["leadS"] > normal["leadS"]
        assert backed_off["line"] < normal["line"]


class TestBurnStatePersists:
    def test_a_new_process_keeps_the_rate(self, temp_home):
        h = _harness(temp_home)
        _burn(h, 15, start=30)
        rate = h.engine._line_info["burnRate5hPerMin"]
        assert rate and rate > 3
        doc = (h.switcher.backup_dir / "autoswitch_burn.json").read_text(encoding="utf-8")
        assert "@" not in doc
        # a fresh engine (restart, `cswap auto --once`): nothing in memory
        e = h.engine
        e._burn_tracks, e._burn_loaded, e._burn_active = {}, False, None
        t = h.clock.now + 7 * M
        _apply(h, {"1": _u(65, h.clock.now + 4 * H)}, now=t)
        assert e._line_info["burnRate5hPerMin"] == pytest.approx(rate, rel=0.3)
        assert e._line_info["reason"] == "burn-rate"


class TestNothingBelowIsJudgedOnRealRoom:
    def test_no_move_to_a_peer_with_less_real_room(self, temp_home):
        h = _harness(temp_home, n=3, cooldown_seconds=0.0)
        t0 = h.clock.now
        r5 = t0 + 4 * H
        soon = t0 + 9 * M + 30 * M  # #2's 5h window returns in 30 minutes
        for minute, pct in ((0, 20), (3, 40), (6, 60), (9, 65)):
            h.clock.now = t0 + minute * M
            entries = _entries(h.clock.now, {"1": pct, "3": 75.0}, r5)
            entries["2"] = UsageEntry(last_good=_u(70, soon), fetched_at=h.clock.now, age_s=0)
            h.tick_with_entries(entries)
        assert h.engine._line_info["line"] <= 70  # the projection crosses
        assert h.active_number() != 2, _switches(h)


class TestARoundNeverCancelsTheMaxLine:
    """Spread only brings a switch forward."""

    def _climb(self, h, others):
        """#1 climbs 5 points a minute from 30 until it leaves; (pct, trigger)
        of its switch, with what the ticks before it said."""
        r = h.clock.now + 4 * H
        said = []
        for pct in range(30, 101, 5):
            h.clock.advance(M)
            before = len(h.events)
            h.tick_with_usage({"1": _u(pct, r), **others(r)})
            said += [e.reason for e in h.events[before:] if isinstance(e, NoSwitchEvent)]
            if h.active_number() != 1:
                return pct, _switches(h)[-1], said
        raise AssertionError(f"never left #1: {said}")

    def test_an_account_near_its_weekly_line_does_not_hold_the_round(self, temp_home):
        h = _harness(
            temp_home, n=3, spread_steps="50,70,80", cooldown_seconds=0.0,
            burn_rate_line=False,
        )
        pct, switch, said = self._climb(
            h, lambda r: {"2": _u(60, r), "3": _u(0, r, 96)}
        )
        assert (pct, str(h.active_number()), switch.trigger) == (80, "2", "proactive")
        assert "no-qualifying-candidate" not in said

    def test_nor_one_with_too_little_weekly_room_to_land_on(self, temp_home):
        # Short of its line, but under the hysteresis the ranking asks for.
        h = _harness(temp_home, n=3, spread_steps="50,70,80", burn_rate_line=False)
        r = h.clock.now + 4 * H
        usage = {"1": _u(55, r), "2": _u(60, r), "3": _u(0, r, 90)}
        _apply(h, usage)
        assert h.engine._line_info["spreadStep"] == 70
        usage["3"] = _u(0, r, 80)
        _apply(h, usage)
        assert h.engine._line_info["spreadStep"] == 50
        # the same against its own weekly limit
        own = PolicyTable({("u3@example.com", ""): AccountPolicy("u3@example.com", max_7d=85)})
        _apply(h, usage, policy=own)
        assert h.engine._line_info["spreadStep"] == 70

    def test_nor_one_spent_on_a_watched_model(self, temp_home):
        h = _harness(
            temp_home, n=3, spread_steps="50,70,80", cooldown_seconds=0.0,
            burn_rate_line=False,
        )
        h.engine._models = ("Fable",)

        def others(r):
            spent = _u(0, r)
            spent["scoped"] = [{"name": "Fable", "pct": 99.0, "resets_at": _iso_at(r)}]
            return {"2": _u(60, r), "3": spent}

        pct, switch, said = self._climb(h, others)
        assert (pct, str(h.active_number()), switch.trigger) == (80, "2", "proactive")
        assert "no-qualifying-candidate" not in said

    def test_a_real_crossing_judges_targets_without_the_round(self, temp_home):
        h = _harness(temp_home, n=3, spread_steps="50,70,80", burn_rate_line=False)
        r = h.clock.now + 4 * H
        # #3 holds the round at 50 whatever becomes of it (a no-return bar,
        # say): #2 must still be a target once #1 is really at its line.
        below = _apply(h, {"1": _u(97, r), "2": _u(60, r), "3": _u(0, r)})
        assert below["2"]["five_hour"]["pct"] == 99.99
        over = _apply(h, {"1": _u(98, r), "2": _u(60, r), "3": _u(0, r)})
        assert h.engine._line_info["spreadStep"] == 50
        assert over["2"]["five_hour"]["pct"] == 60
        assert over["3"]["five_hour"]["pct"] == 0

    def test_nor_when_the_burn_rate_reaches_the_wall(self, temp_home):
        h = _harness(temp_home, n=3, spread_steps="50,70,80")
        r = h.clock.now + 4 * H
        _burn(h, 15, start=30)
        t = h.clock.now + 7 * M
        out = _apply(h, {"1": _u(80, r), "2": _u(60, r), "3": _u(0, r)}, now=t)
        assert h.engine._burn_escape
        assert out["2"]["five_hour"]["pct"] == 60


class TestLoweredLineDepartureRefetches:
    """A burn or spread line far below the escalation band: the provisional
    pick rides rows up to CANDIDATE_MAX_INTERVAL_S old, so it is re-decided on
    fresh ones before the switch (each hop rebuilds every prompt cache)."""

    def _tick(self, h, stored, fresh):
        fetches = []

        def collect(fetch=None, **_kw):
            requested = set(fetch or ())
            fetches.append(requested)
            view = fresh if requested == {"1", "2", "3"} else stored
            return {
                n: UsageEntry(last_good=v, fetched_at=h.clock.now, age_s=0.0)
                for n, v in view.items()
            }

        with patch.object(h.switcher, "usage_entries_by_account", side_effect=collect):
            h.engine.tick()
        return fetches

    def test_a_spread_step(self, temp_home):
        h = _harness(
            temp_home, n=3, spread_steps="50,70,80", burn_rate_line=False,
            cooldown_seconds=0.0,
        )
        r = h.clock.now + 4 * H
        stored = {"1": _u(50, r), "2": _u(10, r), "3": _u(30, r)}
        fetches = self._tick(h, stored, {**stored, "2": _u(92, r)})
        assert {"1", "2", "3"} in fetches
        assert str(h.active_number()) == "3"
        assert [s.trigger for s in _switches(h)] == ["proactive"]

    def test_the_burn_line(self, temp_home):
        h = _harness(temp_home, n=3, cooldown_seconds=0.0)
        r = h.clock.now + 4 * H
        for pct in (30, 45, 60):
            h.tick_with_usage({"1": _u(pct, r), "2": _u(10, r), "3": _u(30, r)})
            h.clock.advance(3 * M)
        assert h.active_number() == 1
        stored = {"1": _u(75, r), "2": _u(10, r), "3": _u(30, r)}
        assert 75 < 98 - 15 - 1  # outside the band: nothing refetched yet
        fetches = self._tick(h, stored, {**stored, "2": _u(92, r)})
        assert {"1", "2", "3"} in fetches
        assert str(h.active_number()) == "3"

    def test_a_pick_that_holds_is_taken(self, temp_home):
        h = _harness(
            temp_home, n=3, spread_steps="50,70,80", burn_rate_line=False,
            cooldown_seconds=0.0,
        )
        r = h.clock.now + 4 * H
        stored = {"1": _u(50, r), "2": _u(10, r), "3": _u(30, r)}
        self._tick(h, stored, stored)
        assert str(h.active_number()) == "2"


    def test_fresh_numbers_that_raise_the_line_cancel_the_departure(self, temp_home):
        h = _harness(
            temp_home, n=3, spread_steps="50,70,80", burn_rate_line=False,
            cooldown_seconds=0.0,
        )
        r = h.clock.now + 4 * H
        stored = {"1": _u(55, r), "2": _u(10, r), "3": _u(42, r)}
        # #2 held the round at 50 and is spent: the round is 70 and #1 is under
        # it. #3 would pass the hysteresis, but nothing asks to leave any more.
        fresh = {**stored, "2": _u(92, r)}
        self._tick(h, stored, fresh)
        assert h.active_number() == 1
        assert _switches(h) == []
        said = [e for e in h.events if isinstance(e, NoSwitchEvent)]
        assert said[-1].reason == "below-threshold"
        assert h.engine._line_info["spreadStep"] == 70

    def test_the_wall_on_the_fresh_reading_is_the_escape(self, temp_home):
        h = _harness(temp_home, n=3, cooldown_seconds=0.0)
        r = h.clock.now + 4 * H
        for pct in (30, 45, 60):
            h.tick_with_usage({"1": _u(pct, r), "2": _u(10, r), "3": _u(30, r)})
            h.clock.advance(3 * M)
        stored = {"1": _u(75, r), "2": _u(10, r), "3": _u(30, r)}
        # Carrying the burn, neither target would pass; #1 is already out.
        self._tick(h, stored, {"1": _u(100, r), "2": _u(80, r), "3": _u(85, r)})
        assert str(h.active_number()) == "2"
        assert [s.trigger for s in _switches(h)] == ["at-limit"]


class TestTheBarJudgesRealNumbers:
    """A projection puts the active at 99.99: to the no-return bar anything
    would beat that, and every hop could be undone at once."""

    def _left_two(self, h, room, recovery):
        h.engine._mutate_state(
            lambda s: s.update(
                lastSwitchFrom=2, lastSwitchTo="1", leftHeadroom=room,
                leftRecoveryAt=recovery, leftTrigger="proactive",
            )
        )

    def _climb(self, h, r, peer, top):
        for pct in (top - 33, top - 16.5, top):
            h.tick_with_usage({"1": _u(pct, r), "2": _u(peer, r)})
            h.clock.advance(3 * M)

    def test_the_account_just_left_stays_barred(self, temp_home):
        h = _harness(temp_home, cooldown_seconds=0.0)
        r = h.clock.now + 4 * H
        self._left_two(h, 45.0, r)
        # 45 of real room against 30 is the gain the escape asks for, but #2
        # is no better than when it was left.
        self._climb(h, r, 55, 70)
        assert h.engine._burn_escape and not h.engine._burn_last_chance
        assert h.active_number() == 1
        assert _switches(h) == []

    def test_except_at_the_last_chance_before_the_wall(self, temp_home):
        h = _harness(temp_home, cooldown_seconds=0.0)
        r = h.clock.now + 4 * H
        # 22 of room against 10: barred on the ratio too, but #1 is out next tick.
        self._left_two(h, 22.0, r)
        self._climb(h, r, 78, 90)
        assert str(h.active_number()) == "2"
        assert [s.trigger for s in _switches(h)] == ["proactive"]


class TestLastChance:
    def _at(self, h, pct, peer):
        r = h.clock.now + 4 * H
        _burn(h, 15, start=55)
        t = h.clock.now + 360
        return _apply(h, {"1": _u(pct, r), "2": _u(peer, r)}, now=t)

    def test_the_room_to_beat_is_what_is_left_by_the_next_tick(self, temp_home):
        out = self._at(_h := _harness(temp_home), 90, 82)
        assert _h.engine._burn_last_chance
        assert out["2"]["five_hour"]["pct"] == 82  # 18 real vs about 2 next tick

    def test_earlier_it_is_the_room_read_now(self, temp_home):
        out = self._at(_h := _harness(temp_home), 85, 77)
        assert _h.engine._burn_escape and not _h.engine._burn_last_chance
        assert out["2"]["five_hour"]["pct"] > 77  # 23 vs 15: below the gain

    def test_the_reading_age_counts(self, temp_home):
        h = _harness(temp_home)
        r = h.clock.now + 4 * H
        _burn(h, 15, start=55)
        # 85 fresh leaves a tick to spare; read two minutes ago it does not.
        read_at = h.clock.now + 360 - 120
        usage = {"1": _u(85, r), "2": _u(70, r)}
        entries = {
            "1": UsageEntry(last_good=usage["1"], fetched_at=read_at, age_s=120.0),
            "2": UsageEntry(last_good=usage["2"], fetched_at=read_at, age_s=120.0),
        }
        h.engine._apply_dynamic_lines(
            "1", entries, usage, PolicyTable(), ThresholdMap({}, 98.0), h.settings,
            {}, set(), now=read_at + 120, learn=False,
        )
        assert h.engine._burn_last_chance

    def test_a_carried_rate_is_not_enough(self, temp_home):
        h = _harness(temp_home)
        now = h.clock.now
        r = now + 4 * H
        h.engine._burn_active = "1"
        h.engine._burn_carry = (now, {"five_hour": 10.0})
        out = _apply(h, {"1": _u(90, r), "2": _u(82, r)}, now=now)
        assert h.engine._burn_escape and not h.engine._burn_last_chance
        assert out["2"]["five_hour"]["pct"] > 82  # 18 vs 10: below the gain

    def test_staying_with_the_wall_in_reach_brings_the_poll_forward(self, temp_home):
        h = _harness(temp_home, cooldown_seconds=0.0)
        r = h.clock.now + 4 * H
        ident = {"1": ("u1@example.com", "")}
        for pct in (37, 53.5):
            h.tick_with_usage({"1": _u(pct, r), "2": _u(65, r)})
            h.clock.advance(3 * M)
        now = h.clock.now
        store = h.switcher._usage_store
        store.set_poll_plan({"1": (now + 3 * M, 180.0)}, ident)
        h.tick_with_entries({
            "1": UsageEntry(
                last_good=_u(70, r), fetched_at=now, age_s=0.0,
                next_poll_at=now + 3 * M, poll_interval_s=180.0,
            ),
            "2": UsageEntry(last_good=_u(65, r), fetched_at=now, age_s=0.0),
        })
        assert h.active_number() == 1
        said = [e for e in h.events if isinstance(e, NoSwitchEvent)]
        assert said[-1].reason == "no-qualifying-candidate"
        assert store.entries(ident)["1"].next_poll_at == now + 60.0
        assert h.engine._burn_urgent_at == [now]


class TestTheRateFollowsTheWorkload:
    def _feed_one(self, h):
        """#1 burning 5 points a minute; the time just after."""
        t0 = h.clock.now
        for i in range(3):
            _apply(h, {"1": _u(30 + i * 15, t0 + 4 * H)}, now=t0 + i * 180)
        return t0 + 2 * 180 + 60

    def test_a_quick_hop_keeps_the_carried_rate(self, temp_home):
        h = _harness(temp_home, n=3)
        t = self._feed_one(h)
        r = t + 4 * H
        _apply(h, {"2": _u(40, r)}, current="2", now=t)
        carried = h.engine._line_info["burnRate5hPerMin"]
        assert carried > 4
        _apply(h, {"3": _u(45, r)}, current="3", now=t + 60)
        assert h.engine._line_info["burnRate5hPerMin"] == carried

    def test_it_expires_with_the_carry(self, temp_home):
        h = _harness(temp_home, n=3)
        t = self._feed_one(h)
        r = t + 4 * H
        _apply(h, {"2": _u(40, r)}, current="2", now=t)
        _apply(h, {"3": _u(45, r)}, current="3", now=t + bl.CARRY_S + 60)
        assert h.engine._line_info["burnRate5hPerMin"] is None

    def test_idle_time_on_an_old_account_does_not_read_as_slow(self, temp_home):
        h = _harness(temp_home, n=3)
        t = self._feed_one(h)
        r = t + 4 * H
        # #2's last turn: 60 ten minutes ago, 62 now, and idle in between.
        track = h.engine._burn_tracks.setdefault(("2", "five_hour"), bl.WindowTrack())
        track.add(t - 600, 60, r)
        track.add(t - 60, 62, r)
        _apply(h, {"2": _u(62, r)}, current="2", now=t)
        assert h.engine._line_info["burnRate5hPerMin"] > 4


class TestTwoEnginesShareTheBurnFile:
    def _doc(self, h):
        return json.loads(
            (h.switcher.backup_dir / "autoswitch_burn.json").read_text(encoding="utf-8")
        )

    def _write(self, h, doc):
        (h.switcher.backup_dir / "autoswitch_burn.json").write_text(
            json.dumps(doc), encoding="utf-8"
        )

    def test_the_urgent_cap_counts_the_other_engines_polls(self, temp_home):
        h = _harness(temp_home)
        r = h.clock.now + 4 * H
        _apply(h, {"1": _u(30, r)})
        # A `--once` beside this loop engine spent the budget since then.
        doc = self._doc(h)
        stamps = [h.clock.now - i for i in range(1, 4)]
        doc["urgentAt"] = stamps
        self._write(h, doc)
        h.clock.advance(M)
        _apply(h, {"1": _u(31, r)})
        assert self._doc(h)["urgentAt"] == sorted(stamps)
        assert sorted(h.engine._burn_urgent_at) == sorted(stamps)

    def test_the_hour_still_trims(self, temp_home):
        h = _harness(temp_home)
        r = h.clock.now + 4 * H
        _apply(h, {"1": _u(30, r)})
        doc = self._doc(h)
        doc["urgentAt"] = [h.clock.now - 2 * H, h.clock.now - 60.0]
        self._write(h, doc)
        h.clock.advance(M)
        _apply(h, {"1": _u(31, r)})
        assert self._doc(h)["urgentAt"] == [h.clock.now - M - 60.0]

    def test_readings_of_both_are_kept_in_order(self):
        mine = bl.BurnState({("1", "five_hour"): bl.WindowTrack([bl.Sample(100, 10, None), bl.Sample(300, 30, None)], 5.0)}, "1", (float("-inf"), {}), [])
        disk = bl.BurnState(
            {
                ("1", "five_hour"): bl.WindowTrack([bl.Sample(200, 20, None), bl.Sample(300, 30, None)], 9.0),
                ("2", "five_hour"): bl.WindowTrack([bl.Sample(50, 1, None)], 2.0),
            },
            "2", (float("-inf"), {}), [],
        )
        out = bl.merge_states(mine, disk, 400)
        assert [s.t for s in out.tracks[("1", "five_hour")].samples] == [100, 200, 300]
        assert out.tracks[("1", "five_hour")].margin == 5.0  # this process's
        assert out.tracks[("2", "five_hour")].margin == 2.0
        assert out.active == "1"

    def test_a_reset_the_other_saw_still_clears(self):
        mine = bl.BurnState({("1", "five_hour"): bl.WindowTrack([bl.Sample(100, 90, None)])}, "1", (float("-inf"), {}), [])
        disk = bl.BurnState({("1", "five_hour"): bl.WindowTrack([bl.Sample(200, 2, None)])}, "1", (float("-inf"), {}), [])
        out = bl.merge_states(mine, disk, 300)
        assert [s.pct for s in out.tracks[("1", "five_hour")].samples] == [2]

    def test_an_unchanged_state_is_not_rewritten(self, temp_home):
        h = _harness(temp_home)
        r = h.clock.now + 4 * H
        _apply(h, {"1": _u(30, r)})
        path = h.switcher.backup_dir / "autoswitch_burn.json"
        path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        marked = path.read_text(encoding="utf-8")
        h.clock.advance(M)
        h.engine._save_burn_state(h.clock.now)
        assert path.read_text(encoding="utf-8") == marked


class TestClockSteppedBack:
    def test_a_small_step_does_not_lose_the_first_reading(self, temp_home):
        # Ahead by less than CLOCK_BACK_S: only the load can tell.
        h = _harness(temp_home)
        now = h.clock.now
        r = now + 4 * H
        (h.switcher.backup_dir / "autoswitch_burn.json").write_text(
            json.dumps(
                {
                    "active": "1",
                    "carry": {},
                    "urgentAt": [],
                    "tracks": [
                        {
                            "account": "1",
                            "window": "five_hour",
                            "margin": 0.0,
                            "samples": [[now, 50.0, r], [now + 200, 70.0, r]],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        _apply(h, {"1": _u(60, r)}, now=now + 10)
        assert [s.pct for s in h.engine._burn_tracks[("1", "five_hour")].samples] == [50, 60]

    def test_a_track_takes_the_new_readings_at_once(self):
        t = bl.WindowTrack([bl.Sample(5000, 60, None), bl.Sample(5300, 70, None)], 12.0)
        assert not t.add(5299, 71, None)  # a late arrival is still ignored
        assert t.add(5300 - bl.CLOCK_BACK_S, 40, None)
        assert [s.pct for s in t.samples] == [40]
        assert t.margin == 0.0

    def test_what_lies_ahead_of_the_clock_is_not_loaded(self, temp_home):
        h = _harness(temp_home)
        now = h.clock.now
        ahead = now + 20 * M
        r = now + 4 * H
        (h.switcher.backup_dir / "autoswitch_burn.json").write_text(
            json.dumps(
                {
                    "active": "1",
                    "carryAt": ahead,
                    "carry": {"five_hour": 9.0},
                    "urgentAt": [ahead, now - 60.0],
                    "tracks": [
                        {
                            "account": "1",
                            "window": "five_hour",
                            "margin": 30.0,
                            "samples": [[ahead - 360, 50.0, r], [ahead, 70.0, r]],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        e = h.engine
        _apply(h, {"1": _u(40, r)})
        assert [s.t for s in e._burn_tracks[("1", "five_hour")].samples] == [now]
        assert e._burn_urgent_at == [now - 60.0]
        assert e._burn_carry == (float("-inf"), {})
        # No frozen rate and no future carry: the max line until a real span.
        assert e._line_info["burnRate5hPerMin"] is None
        assert e._line_info["line"] == 98.0
        # ... and the new burst counts from its own readings.
        for i, pct in enumerate((55, 70), start=1):
            _apply(h, {"1": _u(pct, r)}, now=now + i * 180)
        assert e._line_info["burnRate5hPerMin"] > 4

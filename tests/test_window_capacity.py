"""Window capacity (window_capacity.py) and its consume-first integration."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pytest

from claude_swap import cli
from claude_swap import window_capacity as wc
from unittest.mock import patch

from claude_swap.account_policy import (
    AccountPolicy,
    paced_final_limit,
    set_account_policy,
)
from claude_swap.autoswitch import (
    CapacityRiskEvent,
    NoSwitchEvent,
    SettingsReloadedEvent,
    SwitchEvent,
    TickOutcome,
)
from claude_swap.autoswitch_files import append_history, read_status
from claude_swap.settings import (
    AutoSwitchSettings,
    load_settings,
    merged_with_cli,
    set_setting,
    settings_path,
    unset_setting,
)
from claude_swap.usage_store import FetchRecord, UsageEntry
from tests.test_autoswitch import EngineHarness, _iso_at

H = 3600.0
NOW = 1_000_000.0


def _r(at, pct5, reset5, pct7, reset7=NOW + 100 * H):
    return wc.Reading(at=at, pct5=pct5, reset5=reset5, pct7=pct7, reset7=reset7)


def _cap(pct5, reset5_h, pct7, reset7_h, *, k=0.14, line5=98.0, line7=98.0, **kw):
    return wc.window_capacity(
        now=NOW,
        pct5=pct5,
        reset5=None if reset5_h is None else NOW + reset5_h * H,
        pct7=pct7,
        reset7=None if reset7_h is None else NOW + reset7_h * H,
        line5=line5,
        line7=line7,
        k=k,
        **kw,
    )


def _ac(cap, at_risk=None):
    return wc.AccountCapacity(
        capacity=cap,
        at_risk=wc.at_risk(cap, None) if at_risk is None else at_risk,
        ratio_learned=False,
        ratio_samples5h=0.0,
    )


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestReadings:
    def test_reading_from(self):  # P1
        lg = {
            "five_hour": {"pct": 4, "resets_at": _iso_at(NOW + H)},
            "seven_day": {"pct": 10, "resets_at": _iso_at(NOW + 9 * H)},
        }
        r = wc.reading_from(lg, NOW)
        assert r == wc.Reading(NOW, 4.0, NOW + H, 10.0, NOW + 9 * H)
        assert wc.reading_from(lg, None) is None
        assert wc.reading_from("nope", NOW) is None
        no_reset7 = {"five_hour": {"pct": 4}, "seven_day": {"pct": 10}}
        assert wc.reading_from(no_reset7, NOW) is None
        unstarted = {
            "five_hour": {"pct": 0},
            "seven_day": {"pct": 10, "resets_at": _iso_at(NOW + 9 * H)},
        }
        assert wc.reading_from(unstarted, NOW).reset5 is None

    def test_pair_delta_table(self):  # P2
        r5 = NOW + 3 * H
        prev = _r(NOW, 10, r5, 5)
        assert wc.pair_delta(prev, _r(NOW + 60, 13, r5, 6)) == (3, 1)
        assert wc.pair_delta(prev, _r(NOW + 60, 13, r5 + 2 * H, 6)) is None
        unstarted = _r(NOW, 0, None, 5)
        assert wc.pair_delta(unstarted, _r(NOW + 60, 2, NOW + 60 + 5 * H, 5)) == (2, 0)
        # The window began well before prev was read: not a window start.
        assert wc.pair_delta(unstarted, _r(NOW + 60, 2, NOW + 2 * H, 5)) is None
        assert wc.pair_delta(prev, _r(NOW + 60, 13, r5, 6, NOW + 200 * H)) is None
        assert wc.pair_delta(prev, _r(NOW + 60, 9, r5, 6)) is None
        assert wc.pair_delta(prev, _r(NOW + 60, 13, r5, 4)) is None
        assert wc.pair_delta(prev, _r(NOW + 60, 11, r5, 9)) is None  # d7 > d5+2
        assert wc.pair_delta(prev, _r(NOW + 60, 100, r5, 6)) is None
        assert wc.pair_delta(prev, _r(NOW + 60, 10, r5, 6)) == (0, 1)

    def test_learn_idempotent(self):  # P3
        r5 = NOW + 3 * H
        st = wc.learn(wc.RatioState(), _r(NOW, 10, r5, 5))
        st = wc.learn(st, _r(NOW + 60, 20, r5, 7))
        assert (st.sum5, st.sum7) == (10, 2)
        assert wc.learn(st, _r(NOW + 60, 30, r5, 9)) is st
        assert wc.learn(st, _r(NOW, 30, r5, 9)) is st
        bad = wc.learn(st, _r(NOW + 120, 5, r5 + 3 * H, 8))
        assert (bad.sum5, bad.sum7) == (10, 2) and bad.last.at == NOW + 120

    @staticmethod
    def _walk(k, windows, drop_zero_pairs=False):
        st = wc.RatioState()
        t = NOW
        p7 = 0.0
        reset7 = NOW + 200 * H
        for w in range(windows):
            r5 = t + 5 * H
            for i in range(0, 34):
                p5 = i * 3
                if p5 >= 100:
                    break
                r = _r(t + i * 60, round(p5), r5, round(p7 + k * p5), reset7)
                if drop_zero_pairs and st.last is not None:
                    d = wc.pair_delta(st.last, r)
                    if d is not None and d[0] == 0 or (d and d[1] == 0):
                        st = wc.RatioState(st.sum5, st.sum7, r)
                        continue
                st = wc.learn(st, r)
            p7 += k * 99
            t = r5 + 60
        return st

    def test_telescoping_keeps_rounding_honest(self):  # P4
        st = self._walk(0.146, 5)
        assert abs(wc.ratio(st) - 0.146) < 0.01
        dropped = self._walk(0.146, 5, drop_zero_pairs=True)
        assert abs(wc.ratio(dropped) - 0.146) >= 0.01

    def test_ratio(self):  # P5
        assert wc.ratio(wc.RatioState()) == 0.14
        assert wc.ratio(wc.RatioState(100, 20)) == pytest.approx(0.17)
        assert wc.ratio(wc.RatioState(1000, 0)) == wc.RATIO_MIN
        assert wc.ratio(wc.RatioState(100, 500)) == wc.RATIO_MAX
        assert not wc.ratio_learned(wc.RatioState(199.9, 0))
        assert wc.ratio_learned(wc.RatioState(200, 0))

    @pytest.mark.parametrize("new_windows,floor", [(20, 0.22), (30, 0.23)])
    def test_forgetting(self, new_windows, floor):  # P6
        # The prior and the decay put 20 windows of 90 points at 0.222; the
        # 0.23 of the design needs about 25, so both points are pinned.
        st = wc.RatioState()
        t = NOW
        for k, n in ((0.14, 15), (0.25, new_windows)):
            for _ in range(n):
                r5 = t + 5 * H
                reset7 = t + 100 * H
                st = wc.learn(st, _r(t, 0, None, 0, reset7))
                st = wc.learn(st, _r(t + 60, 0, r5, 0, reset7))
                st = wc.learn(st, _r(t + 120, 90, r5, round(90 * k, 3), reset7))
                assert st.sum5 <= wc.SUM_CAP_5H
                t = r5 + 60
        assert wc.ratio(st) > floor


class TestCapacityNumbers:  # P7
    def test_live_five(self):
        c = _cap(4, 4.9, 0, 6.4)
        assert round(c.usable7, 1) == 26.9 and round(c.expiring7, 1) == 71.1
        assert round(c.windows_left, 2) == 1.96
        assert round(c.windows_needed, 2) == 7.14
        assert round(c.slack, 2) == -5.18

    def test_fleet(self):
        one = _cap(0, None, 34, 123)
        assert round(one.slack, 2) == 20.34 and one.expiring7 == 0
        three = _cap(83, 2, 94, 86)
        assert three.remaining7 == 4 and round(three.slack, 2) == 16.86
        assert round(_cap(0, None, 88, 20).slack, 2) == 3.27
        b = _cap(0, None, 8, 30)
        assert round(b.slack, 2) == -0.56 and round(b.expiring7, 1) == 7.7
        assert round(_cap(40, 3, 8, 30).slack, 2) == 0.03

    def test_edges(self):
        assert _cap(0, None, 10, -1) is None
        assert _cap(0, None, 10, None) is None
        assert _cap(99, 2, 10, 50).current_room7 == 0
        # Paced: line7 is the day-7 cap, today's line caps the current room.
        p = _cap(0, None, 20, 50, line7=70, line7_now=22)
        assert p.remaining7 == 50 and p.current_room7 == 2
        # frac: the last window starts 30 min before the 7d reset.
        c = _cap(0, 1, 0, 1.5, line5=100)
        assert c.windows_left == pytest.approx(1.0 / 1.0 + 0.5)

    def test_paced_final_limit(self):
        assert paced_final_limit(None) is None
        assert paced_final_limit(AccountPolicy("a@x", daily_7d=10)) == 70
        assert paced_final_limit(AccountPolicy("a@x", daily_7d=10, max_7d=50)) == 50


class TestFlagsAndRanking:
    def test_at_risk_hysteresis(self):  # P8
        def c(slack, remaining=50.0):
            base = _cap(0, None, 98 - remaining, 100)
            return wc.Capacity(**{
                **base.__dict__,
                "remaining7": remaining,
                "windows_needed": base.windows_left - slack,
            })
        assert wc.at_risk(c(0.9), None) is True
        assert wc.at_risk(c(1.2), True) is True
        assert wc.at_risk(c(1.6), True) is False
        assert wc.at_risk(c(1.2), False) is False
        assert wc.at_risk(c(-3, remaining=2.5), None) is False
        assert wc.at_risk(None, True) is False

    def test_consume_first_qualifies(self):  # P9
        q = wc.consume_first_qualifies
        risky = _ac(_cap(0, None, 8, 30))
        safe = _ac(_cap(0, None, 88, 20))
        assert risky.at_risk and not safe.at_risk
        assert q(risky, safe, NOW + 30 * H, NOW + 20 * H)
        act_open4 = _ac(_cap(10, 4, 50, 20), True)
        assert q(_ac(_cap(10, 3, 50, 20), True), act_open4, None, None)
        assert not q(_ac(_cap(10, 3 + 40 / 60, 50, 20), True), act_open4, None, None)
        assert not q(_ac(_cap(0, None, 50, 20), True), act_open4, None, None)
        a = _ac(_cap(0, None, 50, 20), True)
        assert q(_ac(_cap(0, None, 50, 18), True), a, None, None)
        assert not q(safe, risky, NOW, NOW + 30 * H)
        # Active at risk but with gain < 3: the reset rule decides.
        spent = _ac(_cap(97.5, 2, 50, 20), True)
        assert not wc.pulls(spent) and not wc.holds(spent)
        # An at-risk active with less than MIN_GAIN_PCT but a real window
        # left still holds (staying costs no switch).
        late = _ac(_cap(80, 0.9, 8, 30), True)
        assert not wc.pulls(late) and wc.holds(late)
        assert not q(safe, late, NOW + 10 * H, NOW + 30 * H)
        assert q(safe, spent, NOW + 10 * H, NOW + 20 * H)
        assert not q(safe, spent, NOW + 30 * H, NOW + 20 * H)
        # Candidate at risk but max5h 5 (gain < 3): the reset rule decides.
        tiny = _ac(_cap(0, None, 8, 30, line5=5), True)
        assert not wc.pulls(tiny)
        assert not q(tiny, safe, NOW + 30 * H, NOW + 20 * H)

    def test_expiring_lasts_to_the_last_weekly_point(self):
        # 26 minutes before the 7d reset: 4 points left, then 2, then none
        assert wc.at_risk(_cap(72, 2.5, 94, 26 / 60), None)
        two = _cap(80, 2.5, 96, 26 / 60)
        assert not wc.at_risk(two, True) and wc.expiring(two, None)
        assert not wc.expiring(_cap(80, 2.5, 98, 26 / 60), True)
        assert not wc.expiring(_cap(80, 2.5, 96, 60), None)  # plenty of time
        # At risk with slack 1.0-1.5 does not drop out at the last 3 points,
        # where the stored flag (``was``) has just turned False.
        def c(remaining):
            return wc.Capacity(**{
                **two.__dict__, "remaining7": remaining,
                "windows_left": 1.6, "windows_needed": 0.4,
            })
        assert wc.expiring(c(3.5), True) and wc.expiring(c(2.5), False)

    def test_it_holds_to_the_last_weekly_point(self):
        cap = _cap(50, 3, 96, 40 / 60)
        act = wc.AccountCapacity(cap, False, False, 0.0, expiring=True)
        assert wc.holds(act)
        assert not wc.consume_first_qualifies(
            _ac(_cap(10, 2, 40, 12), True), act, None, None
        )
        assert not wc.expiring(None, True)

    def test_an_expiring_week_ends_the_open_window(self):
        # The active's 5h window runs 3 more hours but its week ends in 1: a
        # window ending in 2 hours is not sooner, and with too little room to
        # be switched to it is still worth staying on.
        week_ends = _ac(_cap(40, 3, 50, 1), True)
        assert wc.expiry_ts(week_ends.capacity) == NOW + H
        other = _ac(_cap(10, 2, 50, 20), True)
        assert not wc.consume_first_qualifies(other, week_ends, None, None)
        assert wc.consume_first_qualifies(week_ends, other, None, None)
        late = _ac(_cap(80, 3, 90, 0.5), True)
        assert wc.gain_now(late.capacity) < wc.MIN_GAIN_PCT and wc.holds(late)
        assert not wc.consume_first_qualifies(other, late, None, None)

    def test_capacity_sort_key(self):  # P10
        risky = _ac(_cap(0, None, 8, 30))
        safe = _ac(_cap(0, None, 88, 20))
        assert wc.capacity_sort_key(risky, NOW + 30 * H, 0) < wc.capacity_sort_key(
            safe, NOW, 90
        )
        early = _ac(_cap(10, 1, 50, 20), True)
        late = _ac(_cap(10, 2, 50, 10), True)
        assert wc.capacity_sort_key(early, 0, 0) < wc.capacity_sort_key(late, 0, 0)
        assert wc.capacity_sort_key(risky, 0, 50) < wc.capacity_sort_key(risky, 0, 10)


class TestState:  # P11
    def test_round_trip_and_prune(self):
        st = wc.RatioState(12.0, 2.0, _r(NOW, 10, NOW + H, 5))
        state: dict = {}
        wc.store_entry(state, "k", "a@x", "", st, True, NOW)
        state = json.loads(json.dumps(state))
        got, flag = wc.load_entry(state, "k")
        assert got == st and flag is True
        assert state["windowCapacity"]["k"]["atRiskSince"] == NOW
        wc.store_entry(state, "k", "a@x", "", st, True, NOW + 60)
        assert state["windowCapacity"]["k"]["atRiskSince"] == NOW
        wc.store_entry(state, "k", "a@x", "", st, False, NOW + 120)
        assert state["windowCapacity"]["k"]["atRiskSince"] is None
        assert wc.load_entry(state, "missing") == (wc.RatioState(), None)
        state["windowCapacity"]["bad"] = {"sum5h": "x", "atRisk": 1}
        assert wc.load_entry(state, "bad") == (wc.RatioState(), None)
        wc.prune(state, NOW + 120 + wc.STATE_MAX_IDLE_S + 1)
        assert state["windowCapacity"] == {}


# ---------------------------------------------------------------------------
# Engine scenarios
# ---------------------------------------------------------------------------


def _u(clock_now, pct5, reset5_h, pct7, reset7_h):
    five: dict = {"pct": pct5}
    if reset5_h is not None:
        five["resets_at"] = _iso_at(clock_now + reset5_h * H)
    return {
        "five_hour": five,
        "seven_day": {"pct": pct7, "resets_at": _iso_at(clock_now + reset7_h * H)},
    }


def _harness(temp_home: Path, active: int = 1, n: int = 2, **kw) -> EngineHarness:
    h = EngineHarness(temp_home, strategy="consume-first", threshold=98.0, **kw)
    emails = {1: "a@example.com", 2: "b@example.com", 3: "c@example.com"}
    for num in range(1, n + 1):
        h.seed(num, emails[num])
    data = h.switcher._get_sequence_data()
    data["activeAccountNumber"] = active
    h.switcher._write_json(h.switcher.sequence_file, data)
    h.make_live(emails[active], active)
    return h


def _ab(h):
    t = h.clock.now
    return {"1": _u(t, 0, None, 88, 20), "2": _u(t, 0, None, 8, 30)}


def _no_switch(h):
    return [e for e in h.events if isinstance(e, NoSwitchEvent)]


class TestEngine:
    def test_e1_at_risk_candidate_pulls(self, temp_home):
        h = _harness(temp_home, active=1)
        assert h.tick_with_usage(_ab(h)) is TickOutcome.SWITCHED
        sw = next(e for e in h.events if isinstance(e, SwitchEvent))
        assert sw.trigger == "consume-first"
        assert sw.to_json()["capacity"]["reason"] == "at-risk"
        assert "weekly quota at risk" in sw.human()

    def test_e1_rule_off_stays(self, temp_home):
        h = _harness(temp_home, active=1, window_capacity=False)
        assert h.tick_with_usage(_ab(h)) is TickOutcome.NO_ACTION
        assert [e.reason for e in _no_switch(h)] == ["already-consuming-soonest"]

    def test_e2_at_risk_active_holds(self, temp_home):
        h = _harness(temp_home, active=2)
        assert h.tick_with_usage(_ab(h)) is TickOutcome.NO_ACTION
        holds = _no_switch(h)
        assert [e.reason for e in holds] == ["consuming-at-risk"]
        assert holds[0].detail.startswith("#2 weekly quota at risk")
        assert "@" not in holds[0].detail

    def test_e2_rule_off_switches(self, temp_home):
        h = _harness(temp_home, active=2, window_capacity=False)
        assert h.tick_with_usage(_ab(h)) is TickOutcome.SWITCHED
        assert h.active_number() == 1

    def test_e6_flag_and_events_persist(self, temp_home):
        h = _harness(temp_home, active=2)
        h.tick_with_usage(_ab(h))
        risk = [e for e in h.events if isinstance(e, CapacityRiskEvent)]
        assert [(e.number, e.at_risk) for e in risk] == [("2", True)]
        assert "@" not in risk[0].human()
        entry = h.state()["windowCapacity"]["b@example.com"]
        assert entry["atRisk"] is True and entry["atRiskSince"] is not None
        # Same data again: no repeated flip event.
        h.clock.advance(60)
        h.tick_with_usage(_ab(h))
        assert len([e for e in h.events if isinstance(e, CapacityRiskEvent)]) == 1

    def test_e7_learning_once_per_reading(self, temp_home):
        h = _harness(temp_home, active=1)
        t0 = h.clock.now
        reset5 = t0 + 4 * H
        for i in range(6):
            t = h.clock.now
            usage = {
                "1": {
                    "five_hour": {"pct": 10 + 5 * i, "resets_at": _iso_at(reset5)},
                    "seven_day": {"pct": 10 + i, "resets_at": _iso_at(t0 + 120 * H)},
                },
                "2": _u(t, 0, None, 10, 100),
            }
            h.tick_with_usage(usage)
            h.clock.advance(60)
        entry = h.state()["windowCapacity"]["a@example.com"]
        assert (entry["sum5h"], entry["sum7d"]) == (25.0, 5.0)
        # An unchanged fetchedAt adds nothing, even through a second engine.
        last_at = entry["last"]["at"]
        entries = {
            "1": UsageEntry(
                last_good={
                    "five_hour": {"pct": 90, "resets_at": _iso_at(reset5)},
                    "seven_day": {"pct": 30, "resets_at": _iso_at(t0 + 120 * H)},
                },
                fetched_at=last_at,
                age_s=h.clock.now - last_at,
            ),
            "2": UsageEntry(last_good=_u(h.clock.now, 0, None, 10, 100),
                            fetched_at=h.clock.now, age_s=0.0),
        }
        h.tick_with_entries(entries)
        h.engine = h._make_engine()
        h.tick_with_entries(entries)
        entry = h.state()["windowCapacity"]["a@example.com"]
        assert (entry["sum5h"], entry["sum7d"]) == (25.0, 5.0)

    def test_e13_dry_run_writes_nothing(self, temp_home):
        h = _harness(temp_home, active=1)
        h.engine = h._make_engine(dry_run=True)
        assert h.tick_with_usage(_ab(h)) is TickOutcome.SWITCHED
        sw = next(e for e in h.events if isinstance(e, SwitchEvent))
        assert sw.dry_run and sw.capacity is not None
        assert "windowCapacity" not in h.state()

    def test_e14_best_unchanged_but_learns(self, temp_home):
        h = EngineHarness(temp_home, threshold=98.0)
        h.seed(1, "a@example.com")
        h.seed(2, "b@example.com")
        h.make_live("a@example.com", 1)
        assert h.tick_with_usage(_ab(h)) is TickOutcome.NO_ACTION
        assert h.active_number() == 1
        assert h.state()["windowCapacity"]["b@example.com"]["atRisk"] is True

    def test_e18_unknown_active_reset_does_not_block(self, temp_home):
        h = _harness(temp_home, active=1)
        usage = _ab(h)
        del usage["1"]["seven_day"]["resets_at"]
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert h.active_number() == 2

    def test_e17_tiny_max5h_is_not_pulled(self, temp_home):
        h = _harness(temp_home, active=1)
        set_account_policy(h.switcher.backup_dir, "b@example.com", "", max_5h=5)
        assert h.tick_with_usage(_ab(h)) is TickOutcome.NO_ACTION
        assert h.active_number() == 1


def test_switch_event_json_omits_capacity_when_unset():
    ev = SwitchEvent(trigger="consume-first", from_ref=None, to_ref=None)
    assert "capacity" not in ev.to_json()


# ---------------------------------------------------------------------------
# Engine scenarios on fleets
# ---------------------------------------------------------------------------


def _fleet(temp_home: Path, nums, active: int, **kw) -> EngineHarness:
    kw.setdefault("strategy", "consume-first")
    h = EngineHarness(temp_home, threshold=98.0, **kw)
    for num in nums:
        h.seed(num, f"u{num}@example.com")
    data = h.switcher._get_sequence_data()
    data["activeAccountNumber"] = active
    h.switcher._write_json(h.switcher.sequence_file, data)
    h.make_live(f"u{active}@example.com", active)
    return h


def _switches(h):
    return [e for e in h.events if isinstance(e, SwitchEvent)]


def _abs(pct5, reset5, pct7, reset7):
    """Usage with absolute reset times (the window does not move with the
    clock)."""
    five: dict = {"pct": pct5}
    if reset5 is not None:
        five["resets_at"] = _iso_at(reset5)
    return {
        "five_hour": five,
        "seven_day": {"pct": pct7, "resets_at": _iso_at(reset7)},
    }


def _live(h):
    t = h.clock.now
    return {
        "5": _u(t, 4, 4.9, 0, 6.4),
        "3": _u(t, 83, 2, 94, 86),
        "1": _u(t, 0, None, 34, 123),
        "4": _u(t, 44, 3, 19, 157),
    }


class TestFleets:
    def test_e3_live_data_holds_five(self, temp_home):
        h = _fleet(temp_home, (1, 3, 4, 5), 5, reserve_mode="latest-reset")
        assert h.tick_with_usage(_live(h)) is TickOutcome.NO_ACTION
        assert _no_switch(h)[-1].reason == "consuming-at-risk"
        assert h.active_number() == 5

    def test_e3_rule_off(self, temp_home):
        h = _fleet(
            temp_home, (1, 3, 4, 5), 5,
            reserve_mode="latest-reset", window_capacity=False,
        )
        assert h.tick_with_usage(_live(h)) is TickOutcome.NO_ACTION
        assert _no_switch(h)[-1].reason == "already-consuming-soonest"

    def test_e3_active_one_goes_to_five(self, temp_home):
        h = _fleet(temp_home, (1, 3, 4, 5), 1, reserve_mode="latest-reset")
        assert h.tick_with_usage(_live(h)) is TickOutcome.SWITCHED
        assert h.active_number() == 5

    @pytest.mark.parametrize(
        "cand_h,switched", [(1.0, True), (3 + 40 / 60, False)]
    )
    def test_e4_at_risk_against_at_risk(self, temp_home, cand_h, switched):
        h = _fleet(temp_home, (1, 2), 1)
        t = h.clock.now
        usage = {"1": _u(t, 40, 4, 8, 30), "2": _u(t, 40, cand_h, 8, 30)}
        outcome = h.tick_with_usage(usage)
        assert (outcome is TickOutcome.SWITCHED) is switched

    def test_e4_reverse_leg_does_not_switch_back(self, temp_home):
        h = _fleet(temp_home, (1, 2), 1)
        t = h.clock.now
        a, b = _abs(40, t + 4 * H, 8, t + 30 * H), _abs(40, t + H, 8, t + 30 * H)
        assert h.tick_with_usage({"1": a, "2": b}) is TickOutcome.SWITCHED
        h.clock.advance(400)
        assert h.tick_with_usage({"1": a, "2": b}) is TickOutcome.NO_ACTION
        assert h.active_number() == 2

    def test_e5_flap_guard_exactly_two_switches(self, temp_home):
        # The capacity flap guard alone: 1 pt/min would lower the line
        # (burn_line.py), which test_burn_line covers.
        h = _fleet(temp_home, (1, 2), 2, burn_rate_line=False)
        t0 = h.clock.now
        reset5, a7, b7 = t0 + H, t0 + 20 * H, t0 + 30 * H
        for i in range(30):
            pct = 70 + i
            h.tick_with_usage({
                "1": _abs(10, t0 + 4 * H, 88, a7),
                "2": _abs(pct, reset5, 8, b7),
            })
            assert h.active_number() == (2 if pct < 98 else 1), i
            h.clock.advance(60)
        assert len(_switches(h)) == 1
        assert _switches(h)[0].trigger == "proactive"
        h.clock.now = reset5 + 60
        for _ in range(10):
            h.tick_with_usage({
                "1": _abs(10, t0 + 4 * H, 88, a7),
                "2": _abs(0, None, 8, b7),
            })
            h.clock.advance(60)
        assert len(_switches(h)) == 2
        assert h.active_number() == 2

    def test_e6_hysteresis_through_state(self, temp_home):
        h = _fleet(temp_home, (1, 2), 2)
        per_window = 0.14 * 98
        flags = []
        for slack in (0.9, 1.2, 1.4, 1.6):
            t = h.clock.now
            h.tick_with_usage({
                "1": _u(t, 0, None, 88, 100),
                "2": _u(t, 0, None, 98 - (6 - slack) * per_window, 30),
            })
            flags.append(h.state()["windowCapacity"]["u2@example.com"]["atRisk"])
            h.clock.advance(60)
        assert flags == [True, True, True, False]
        risk = [e for e in h.events if isinstance(e, CapacityRiskEvent)]
        assert [e.at_risk for e in risk] == [True, False]
        lines = [e.human() for e in risk] + [e.detail for e in _no_switch(h)]
        assert not any("@" in line for line in lines)

    def test_e7_rollover_adds_nothing(self, temp_home):
        h = _fleet(temp_home, (1, 2), 1)
        t = h.clock.now
        other = _abs(0, None, 10, t + 100 * H)
        h.tick_with_usage({"1": _abs(50, t + H, 20, t + 120 * H), "2": other})
        h.clock.advance(2 * H)
        h.tick_with_usage({
            "1": _abs(5, t + 6 * H, 22, t + 120 * H),
            "2": _abs(0, None, 10, t + 100 * H),
        })
        entry = h.state()["windowCapacity"]["u1@example.com"]
        assert (entry["sum5h"], entry["sum7d"]) == (0.0, 0.0)

    def test_e7_two_engines_count_a_reading_once(self, temp_home):
        h = _fleet(temp_home, (1, 2), 1)
        t = h.clock.now
        other = _abs(0, None, 10, t + 100 * H)
        h.tick_with_usage({"1": _abs(10, t + H, 20, t + 120 * H), "2": other})
        h.clock.advance(60)
        usage = {"1": _abs(20, t + H, 22, t + 120 * H), "2": other}
        second = h._make_engine()
        h.tick_with_usage(usage)
        h.engine = second
        h.tick_with_usage(usage)
        entry = h.state()["windowCapacity"]["u1@example.com"]
        assert (entry["sum5h"], entry["sum7d"]) == (10.0, 2.0)

    def test_e8_adopted_readings_of_another_computer_learn(self, temp_home):
        h = _fleet(temp_home, (1, 2), 1)
        t0 = h.clock.now
        for i in range(9):
            now = h.clock.now
            h.tick_with_entries({
                "1": UsageEntry(
                    last_good=_abs(0, None, 10, t0 + 20 * H),
                    fetched_at=now, age_s=0.0,
                ),
                "2": UsageEntry(
                    last_good=_abs(10 * i, t0 + 3 * H, 90 + i, t0 + 120 * H),
                    fetched_at=now - 30, age_s=30.0,
                ),
            })
            h.clock.advance(60)
        st, _ = wc.load_entry(h.state(), "u2@example.com")
        assert (st.sum5, st.sum7) == (80.0, 8.0)
        assert wc.ratio(st) < wc.DEFAULT_RATIO

    def test_e9_unread_account_is_never_pulled(self, temp_home):
        h = _fleet(temp_home, (1, 2), 1)
        usage = _ab_fleet(h)
        entries = {
            "1": UsageEntry(last_good=usage["1"], fetched_at=h.clock.now, age_s=0.0),
            "2": UsageEntry(),
        }
        assert h.tick_with_entries(entries) is not TickOutcome.SWITCHED
        assert h.active_number() == 1
        assert h.tick_with_usage(_ab_fleet(h)) is TickOutcome.SWITCHED

    def test_e10_reserve_is_not_pulled(self, temp_home):
        h = _fleet(temp_home, (1, 2), 1, reserve_mode="latest-reset")
        assert h.tick_with_usage(_ab_fleet(h)) is TickOutcome.NO_ACTION
        assert h.active_number() == 1
        assert h.state()["windowCapacity"]["u2@example.com"]["atRisk"] is True

    def test_e11_lower_priority_is_not_pulled(self, temp_home):
        h = _fleet(temp_home, (1, 2), 1)
        root = h.switcher.backup_dir
        set_account_policy(root, "u1@example.com", "", priority=1)
        set_account_policy(root, "u2@example.com", "", priority=5)
        assert h.tick_with_usage(_ab_fleet(h)) is TickOutcome.NO_ACTION
        assert h.active_number() == 1

    def test_e12_cooldown(self, temp_home):
        h = _fleet(temp_home, (1, 2, 3), 1)
        t = h.clock.now
        safe = _u(t, 0, None, 88, 20)
        assert h.tick_with_usage({
            "1": safe, "2": safe, "3": _u(t, 0, None, 8, 30),
        }) is TickOutcome.SWITCHED
        h.clock.advance(60)
        t = h.clock.now
        assert h.tick_with_usage({
            "1": _u(t, 0, None, 88, 20),
            "2": _u(t, 0, None, 8, 30),
            "3": _u(t, 0, None, 88, 20),
        }) is TickOutcome.NO_ACTION
        assert _no_switch(h)[-1].reason == "cooldown"

    def test_e12_manual_hold(self, temp_home):
        h = _fleet(temp_home, (1, 2), 1)
        append_history(
            h.switcher.backup_dir, from_number=2, to_number=1,
            trigger="manual", at=h.clock.now - 60, hold=True,
        )
        assert h.tick_with_usage(_ab_fleet(h)) is TickOutcome.NO_ACTION
        assert _no_switch(h)[-1].reason == "manual-hold"

    def test_e12_paused_still_learns_and_flags(self, temp_home):
        h = _fleet(temp_home, (1, 2), 1)
        set_setting(h.switcher.backup_dir, "autoswitch.pausedUntil", "forever")
        assert h.tick_with_usage(_ab_fleet(h)) is TickOutcome.NO_ACTION
        assert _no_switch(h)[-1].reason == "paused"
        entry = h.state()["windowCapacity"]["u2@example.com"]
        assert entry["atRisk"] is True and entry["last"] is not None

    def test_e15_phase_two_drops_a_stale_pull(self, temp_home):
        h = _fleet(temp_home, (1, 2), 1)
        t = h.clock.now
        stored = {
            n: UsageEntry(last_good=v, fetched_at=t - 200, age_s=200.0)
            for n, v in _ab_fleet(h).items()
        }
        fresh = {
            "1": UsageEntry(last_good=_ab_fleet(h)["1"], fetched_at=t, age_s=0.0),
            "2": UsageEntry(
                last_good=_u(t, 0, None, 90, 30), fetched_at=t, age_s=0.0
            ),
        }
        calls = []

        def entries(*args, **kwargs):
            calls.append(1)
            return stored if len(calls) == 1 else fresh

        with patch.object(
            h.switcher, "usage_entries_by_account", side_effect=entries
        ):
            outcome = h.engine.tick()
        assert len(calls) >= 2
        assert outcome is not TickOutcome.SWITCHED
        assert h.active_number() == 1

    def _leave_b(self, temp_home):
        """#2 at risk fills its window; #3 (sooner reset) is full too, so the
        engine lands on #1."""
        h = _fleet(temp_home, (1, 2, 3), 2)
        t = h.clock.now
        self.a = _abs(10, t + 4 * H, 88, t + 20 * H)
        self.reset5 = t + H
        self.b7, self.c7 = t + 30 * H, t + 10 * H
        assert h.tick_with_usage({
            "1": self.a,
            "2": _abs(98, self.reset5, 8, self.b7),
            "3": _abs(99, t + H, 88, self.c7),
        }) is TickOutcome.SWITCHED
        assert h.active_number() == 1
        return h

    def test_e16_recovered_at_risk_account_beats_a_third(self, temp_home):
        h = self._leave_b(temp_home)
        h.clock.now = self.reset5 + 60
        assert h.tick_with_usage({
            "1": self.a,
            "2": _abs(0, None, 8, self.b7),
            "3": _abs(0, None, 88, self.c7),
        }) is TickOutcome.SWITCHED
        assert h.active_number() == 2

    def test_e16_without_the_rollover_the_bar_holds(self, temp_home):
        h = self._leave_b(temp_home)
        h.clock.advance(400)
        h.tick_with_usage({
            "1": self.a,
            "2": _abs(97, self.reset5, 8, self.b7),
            "3": _abs(0, None, 88, self.c7),
        })
        assert h.active_number() != 2


def _ab_fleet(h):
    t = h.clock.now
    return {"1": _u(t, 0, None, 88, 20), "2": _u(t, 0, None, 8, 30)}


# ---------------------------------------------------------------------------
# Settings and JSON
# ---------------------------------------------------------------------------


_CONTRACT_KEYS = {
    "ratio", "ratioLearned", "ratioSamples5h", "defaultRatio", "line5h", "line7d",
    "remaining7d", "usable7d", "expiring7d", "currentRoom7d",
    "currentWindowOpen", "currentWindowResetsAt", "windowsLeft",
    "windowsNeeded", "slackWindows", "atRisk", "resetsAt7d",
    "readingAgeSeconds",
}


class TestSettingsAndJson:
    def test_s1_setting_and_flag(self, tmp_path):
        assert load_settings(tmp_path).window_capacity is True
        set_setting(tmp_path, "autoswitch.windowCapacity", "false")
        assert load_settings(tmp_path).window_capacity is False
        unset_setting(tmp_path, "autoswitch.windowCapacity")
        assert load_settings(tmp_path).window_capacity is True
        merged = merged_with_cli(
            AutoSwitchSettings(), argparse.Namespace(window_capacity=False)
        )
        assert merged.window_capacity is False

    def test_s2_reload_event_and_status(self, temp_home):
        h = _fleet(temp_home, (1, 2), 1)
        assert SettingsReloadedEvent(
            AutoSwitchSettings(window_capacity=False)
        ).to_json()["windowCapacity"] is False
        h.tick_with_usage(_ab_fleet(h))
        status = read_status(h.switcher.backup_dir)
        assert status["settings"]["windowCapacity"] is True

    @pytest.fixture
    def listed(self, temp_home, capsys, request):
        h = _fleet(temp_home, (1, 2), 1)
        # A reading taken `age` seconds ago (param), then read "now".
        age = getattr(request, "param", 0)
        h.switcher._usage_store.clock = lambda: time.time() - age
        root = h.switcher.backup_dir
        settings_path(root).write_text(
            json.dumps({"autoswitch": {"threshold": 98}})
        )
        now = time.time()
        pct7 = 98 - 4.8 * 0.14 * 98  # slack 1.2 with a 30h week
        h.switcher._usage_store.record(
            {
                "1": FetchRecord(usage=_u(now, 0, None, 88, 20)),
                "2": FetchRecord(usage=_u(now, 0, None, pct7, 30)),
            },
            {"1": ("u1@example.com", ""), "2": ("u2@example.com", "")},
        )
        (root / "autoswitch_state.json").write_text(json.dumps({
            "windowCapacity": {"u2@example.com": {
                "email": "u2@example.com", "organizationUuid": "",
                "sum5h": 0.0, "sum7d": 0.0, "last": None, "atRisk": True,
                "atRiskSince": now, "updatedAt": now,
            }},
        }))

        def doc() -> dict:
            h.switcher._usage_store.clock = time.time
            capsys.readouterr()
            with patch("os.geteuid", return_value=1000, create=True):
                cli._policy_command(["list", "--json"])
            return json.loads(capsys.readouterr().out)

        h.doc = doc
        return h

    def test_s3_rows_and_block(self, listed):
        data = listed.doc()
        rows = {row["number"]: row for row in data["accounts"]}
        assert set(rows["1"]["capacity"]) == _CONTRACT_KEYS
        cap = rows["2"]["capacity"]
        assert cap["slackWindows"] == pytest.approx(1.2, abs=0.02)
        assert cap["atRisk"] is True  # the stored flag holds it up to 1.5
        block = data["autoswitch"]
        assert block["atRisk"] == ["2"]
        assert block["windowCapacity"] is True
        assert block["capacityDefaultRatio"] == 0.14

    def test_s3_block_lists_only_accounts_the_engine_can_use(self, listed):
        listed.switcher.set_account_disabled("2", True)
        data = listed.doc()
        rows = {row["number"]: row for row in data["accounts"]}
        assert rows["2"]["capacity"]["atRisk"] is True  # the row still says so
        assert data["autoswitch"]["atRisk"] == []

    @pytest.mark.parametrize("listed", [4000], indirect=True)
    def test_s3_old_reading_gives_null(self, listed):
        rows = listed.doc()["accounts"]
        assert all(row["capacity"] is None for row in rows)

    @pytest.mark.parametrize("listed", [1200], indirect=True)
    def test_s3_7d_reset_since_the_reading_gives_null(self, listed):
        # #2 was read 20 min ago at 95% of a week that reset 10 min ago: that
        # reading says nothing about the new week's capacity.
        now = time.time()
        listed.switcher._usage_store.record(
            {"2": FetchRecord(usage=_u(now, 30, 2, 95, -600 / H))},
            {"2": ("u2@example.com", "")},
        )
        rows = {row["number"]: row for row in listed.doc()["accounts"]}
        assert rows["2"]["capacity"] is None
        assert rows["1"]["capacity"] is not None  # its week has not reset
        # The last reading's own figures ride along, additive.
        assert rows["2"]["lastUsage5h"] == 30
        assert rows["2"]["lastUsage7d"] == 95
        assert rows["2"]["usage7d"] is None
        assert rows["1"]["lastUsage7d"] == 88
        # Which window reset, and when the reading was taken.
        assert rows["2"]["expired7d"] is True
        assert "expired5h" not in rows["2"]
        assert rows["2"]["lastSeenAt"] == pytest.approx(now - 1200, abs=5)
        assert "expired7d" not in rows["1"] and "lastSeenAt" not in rows["1"]

    @pytest.mark.parametrize("listed", [1200], indirect=True)
    def test_s3_rolled_5h_is_not_a_limit(self, listed):
        # #2 read 20 min ago at 99% of a 5h window that reset 10 min ago,
        # its fetches refused since: not over the line, just unknown.
        now = time.time()
        ident = {"2": ("u2@example.com", "")}
        store = listed.switcher._usage_store
        store.record({"2": FetchRecord(usage=_u(now, 99, -600 / H, 10, 30))}, ident)
        store.record({"2": FetchRecord(error="http-403")}, ident)
        row = next(r for r in listed.doc()["accounts"] if r["number"] == "2")
        assert row["usage5h"] is None and row["lastUsage5h"] == 99
        assert row["state"] != "limit" and row["blockedWindow"] is None


# ---------------------------------------------------------------------------
# Plan-based starting ratio (saved oauthAccount plan fields, never credentials)
# ---------------------------------------------------------------------------


class TestPlanRatio:
    def test_plan_fields(self):
        from claude_swap import window_capacity as w

        assert w.plan_of({"organizationType": "claude_pro", "organizationRateLimitTier": "default_claude_ai"}) == "pro"
        assert w.plan_of({"organizationType": "claude_max", "organizationRateLimitTier": "default_claude_max_5x"}) == "max_5x"
        assert w.plan_of({"organizationType": "claude_max", "organizationRateLimitTier": "default_claude_max_20x"}) == "max_20x"
        assert w.plan_of(None) is None and w.plan_of({}) is None
        assert w.default_ratio({"organizationRateLimitTier": "default_claude_max_5x"}) == 0.10
        assert w.default_ratio({"organizationType": "claude_pro"}) == w.DEFAULT_RATIO
        assert w.default_ratio({"organizationRateLimitTier": "default_claude_max_20x"}) == w.DEFAULT_RATIO

    def test_prior_sets_the_start_and_learning_still_moves_it(self):
        from claude_swap import window_capacity as w

        empty = w.RatioState()
        assert w.ratio(empty) == pytest.approx(w.DEFAULT_RATIO)
        assert w.ratio(empty, 0.10) == pytest.approx(0.10)
        learned = w.RatioState(sum5=900.0, sum7=900.0 * 0.14)
        assert w.ratio(learned, 0.10) == pytest.approx((126 + 10) / 1000)

    def test_plan_ratio_reads_the_saved_config_and_falls_back(self):
        import json as _json
        from claude_swap import window_capacity as w

        class S:
            def __init__(self, raw):
                self.raw = raw

            def _read_account_config(self, num, email):
                if isinstance(self.raw, Exception):
                    raise self.raw
                return self.raw

        cfg = {"oauthAccount": {"organizationType": "claude_max", "organizationRateLimitTier": "default_claude_max_5x"}}
        assert w.plan_ratio(S(_json.dumps(cfg)), "2", "x") == 0.10
        assert w.plan_ratio(S(""), "2", "x") == w.DEFAULT_RATIO
        assert w.plan_ratio(S("{not json"), "2", "x") == w.DEFAULT_RATIO
        assert w.plan_ratio(S(OSError("gone")), "2", "x") == w.DEFAULT_RATIO

    def test_account_capacity_reports_its_start(self):
        from claude_swap import window_capacity as w

        ac = w.account_capacity(None, None, 98.0, None, 0.0, None, w.RatioState(), None, 0.10)
        assert ac.default_ratio == 0.10

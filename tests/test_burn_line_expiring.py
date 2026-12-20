"""An account whose weekly quota is about to expire is used up to its max line
instead of being left early for its burn rate (2026-12-20 12:33: #3 left at 5h
72%, 7d 96%, 26 minutes before its weekly reset, because the burn rate had
lowered its line from 98% to 68%)."""

from __future__ import annotations

import pytest

from claude_swap import burn_line as bl
from claude_swap import poll_policy
from claude_swap.account_policy import PolicyTable
from claude_swap.autoswitch import ThresholdMap
from claude_swap.usage_store import UsageEntry
from tests.test_burn_line import H, M, _harness, _polls, _switches, _u


def _apply(h, pct5, *, at=None, now=None, pct7=90.0, peer=10.0, expiring=True, **kw):
    """One tick's lines for #1, read at ``at``; #2 sits at ``peer``."""
    now = h.clock.now if now is None else now
    at = now if at is None else at
    r = h.clock.now + 4 * H
    usage = {"1": _u(pct5, r, pct7, h.clock.now + H), "2": _u(peer, r)}
    entries = {
        n: UsageEntry(last_good=v, fetched_at=at, age_s=now - at)
        for n, v in usage.items()
    }
    return h.engine._apply_dynamic_lines(
        "1", entries, usage, PolicyTable(), ThresholdMap({}, h.settings.threshold),
        h.settings, {}, set(), expiring={"1": expiring}, now=now, **kw,
    )


def _burn(h, step: float, start: float, **kw):
    """Three readings 3 minutes apart; returns the last tick's projection."""
    t0 = h.clock.now
    for i in range(3):
        out = _apply(h, start + i * step, now=t0 + i * 180, **kw)
    return out


class TestLines:
    def test_the_floor_is_98_and_never_above_the_max_line(self):
        assert bl.burn_line(100, 40, bl.EXPIRING_FLOOR_PCT) == 98
        assert bl.burn_line(100, 1, bl.EXPIRING_FLOOR_PCT) == 99
        assert bl.burn_line(90, 40, bl.EXPIRING_FLOOR_PCT) == 90

    def test_it_keeps_its_line_and_the_others_keep_the_margin(self, temp_home):
        h = _harness(temp_home)
        out = _burn(h, 12, 48)  # 4 points a minute, at 72%
        info = h.engine._line_info
        assert (info["line"], info["reason"], info["expiring"]) == (98, "max", True)
        assert out["1"]["five_hour"]["pct"] == 72
        assert out["2"]["five_hour"]["pct"] > 10 + 20  # what it would burn
        assert not h.engine._burn_escape

    def test_any_other_account_still_leaves_early(self, temp_home):
        h = _harness(temp_home)
        out = _burn(h, 12, 48, expiring=False)
        info = h.engine._line_info
        assert info["line"] < 72 and not info["expiring"]
        assert out["1"]["five_hour"]["pct"] > 98

    def test_the_weekly_line_stops_at_98_of_100(self, temp_home):
        h = _harness(temp_home, threshold=100.0)
        t0 = h.clock.now
        for i, pct7 in enumerate((92, 95, 98)):  # 1 point a minute
            out = _apply(h, 20, now=t0 + i * 180, pct7=pct7)
        assert h.engine._line_info["weeklyLine"] == 98
        assert out["1"]["seven_day"]["pct"] >= 99.99

    def test_it_leaves_when_the_next_tick_would_find_it_at_100(self, temp_home):
        h = _harness(temp_home)
        _burn(h, 12, 64)  # 88%, about 4 a minute: about 94% by then
        assert h.engine._line_info["reason"] == "max"
        # the same reading two minutes old: past 100% by the next tick's switch
        t = h.clock.now + 360
        out = _apply(h, 88, at=t, now=t + 120, learn=False)
        assert h.engine._line_info["reason"] == "burn-rate"
        assert out["1"]["five_hour"]["pct"] > 98
        assert h.engine._burn_escape and h.engine._burn_last_chance

    def test_spread_lets_it_be_down_to_the_last_point(self, temp_home):
        h = _harness(temp_home, spread_steps="50,70")
        _apply(h, 60, pct7=97)
        assert h.engine._line_info["spreadStep"] == 50
        assert h.engine._line_info["line"] == 98


    def test_only_the_active_account_is_let_be_for_the_last_points(self, temp_home):
        h = _harness(temp_home, spread_steps="50,70")
        out = h.engine._apply_dynamic_lines(
            "1", {}, {"1": _u(30, h.clock.now + H), "2": _u(60, h.clock.now + H, 96)},
            PolicyTable(), ThresholdMap({}, 98.0), h.settings, {}, set(),
            expiring={"2": True}, now=h.clock.now,
        )
        assert out["2"]["five_hour"]["pct"] > 60  # a round still counts for #2


class TestNoReadings:
    """A 429: the last reading gets older while the burn goes on."""

    @pytest.mark.parametrize("pct,rate", [
        (60, 2.0), (50, 2.5), (55, 3.0), (70, 1.5), (80, 0.9), (70, 3.0), (76, 6.0),
        (45, 5.75),
    ])
    @pytest.mark.parametrize("peer", [20, 70])
    @pytest.mark.parametrize("wait", [600.0, 3600.0])
    def test_it_still_leaves_before_the_wall(self, temp_home, pct, rate, peer, wait):
        h = _harness(temp_home, strategy="consume-first")
        t0 = h.clock.now
        for minute in range(60):
            now = h.clock.now = t0 + minute * M
            true = pct + rate * (minute - 6)
            at = t0 + min(minute // 3 * 3, 6) * M  # read at 0, 3 and 6, then no more
            read = round(pct + rate * ((at - t0) / M - 6))
            h.tick_with_entries({
                "1": UsageEntry(
                    last_good=_u(read, t0 + 4 * H, 90, t0 + 100 * M), fetched_at=at,
                    age_s=now - at, poll_interval_s=180.0,
                    backoff_until=t0 + 6 * M + wait if minute >= 6 else None,
                ),
                "2": UsageEntry(
                    last_good=_u(peer, t0 + 5 * H, 16, t0 + 40 * H),
                    fetched_at=now, age_s=0.0,
                ),
            })
            if h.active_number() != 1:
                break
            assert true < 100, "the wall"
        assert h.active_number() == 2

    def _across_the_reset(self, h, rate, *, until=30):
        """Read at 0, 3 and 6 minutes (45% at 0), then a long 429; the week
        ends at 10. Returns the minute #1 was left, or None."""
        t0 = h.clock.now
        for minute in range(until):
            now = h.clock.now = t0 + minute * M
            at = t0 + min(minute // 3 * 3, 6) * M
            good = _u(45 + rate * (at - t0) / M, t0 + 4 * H, 88, t0 + 10 * M)
            rolled = minute >= 10
            h.tick_with_entries({
                "1": UsageEntry(
                    last_good=good, fetched_at=at, age_s=now - at,
                    poll_interval_s=180.0, trust_extended=True,
                    backoff_until=t0 + 2 * H if minute >= 6 else None,
                    window_rolled=rolled,
                    unrolled={"five_hour": good["five_hour"]} if rolled else None,
                ),
                "2": UsageEntry(
                    last_good=_u(5, t0 + 5 * H, 16, t0 + 40 * H), fetched_at=now,
                    age_s=0.0,
                ),
            })
            if h.active_number() != 1:
                return minute
        return None

    def test_the_weekly_reset_without_a_reading(self, temp_home):
        """Kept up to its weekly reset and no reading after it: the 5h window
        still fills, 100% at minute 18.3."""
        h = _harness(temp_home, strategy="consume-first")
        left = self._across_the_reset(h, 3.0)
        assert left is not None and 12 <= left <= 18
        assert [s.trigger for s in _switches(h)] == ["failover"]

    def test_the_weekly_reset_while_idle_changes_nothing(self, temp_home):
        h = _harness(temp_home, strategy="consume-first")
        assert self._across_the_reset(h, 0.0) is None

    def test_an_account_that_was_not_kept_is_held_as_before(self, temp_home):
        h = _harness(temp_home, strategy="consume-first")
        entry = UsageEntry(last_good=None, fetched_at=h.clock.now - 600, age_s=600.0)
        held = {"five_hour": {"pct": 90.0}}
        h.engine._own_rates = {"five_hour": 3.0}
        h.engine._collected_at = h.clock.now
        assert not h.engine._kept_at_wall("1", entry, held, h.settings)
        h.engine._kept_expiring = "1"
        assert h.engine._kept_at_wall("1", entry, held, h.settings)
        assert not h.engine._kept_at_wall("2", entry, held, h.settings)
        assert not h.engine._kept_at_wall("1", entry, {}, h.settings)

    def test_a_carried_rate_counts_for_the_wall(self, temp_home):
        h = _harness(temp_home)
        t0 = h.clock.now
        h.engine._burn_active = "1"
        h.engine._burn_carry = (t0, {"five_hour": 4.0})
        _apply(h, 62, now=t0)
        assert h.engine._line_info["line"] == 98
        _apply(h, 62, at=t0, now=t0 + 9 * M)  # 62 + 4 * 10.5
        assert h.engine._line_info["line"] <= 62


class TestReadMoreOften:
    def _next_poll(self, h, expiring):
        t0 = h.clock.now
        ident = {"1": ("u1@example.com", "")}
        _burn(h, 12, 36, expiring=expiring)  # 60%: 98% is 9 minutes away
        now = t0 + 540
        store = h.switcher._usage_store
        store.set_poll_plan({"1": (now + 180, 180.0)}, ident)
        usage = {"1": _u(72, t0 + 4 * H, 90, t0 + H)}
        entry = UsageEntry(
            last_good=usage["1"], fetched_at=now, age_s=0.0,
            next_poll_at=now + 180, poll_interval_s=180.0,
        )
        h.engine._apply_dynamic_lines(
            "1", {"1": entry}, usage, PolicyTable(), ThresholdMap({}, 98.0),
            h.settings, {}, set(), expiring={"1": expiring}, now=now,
        )
        return store.entries(ident)["1"].next_poll_at - now

    def test_past_the_line_it_would_have_left_at(self, temp_home):
        assert self._next_poll(_harness(temp_home), True) == (
            poll_policy.URGENT_INTERVAL_S
        )


def _run(h, rate: float, *, start5=15.0, start7=89.0, reset7_min=50.0, ratio=0.13):
    """#1 burns ``rate`` points a minute, its week ending ``reset7_min`` from
    the start; #2 has all its room. Readings come when the engine's own plan
    asks for them. Returns (minute, true 5h, true 7d) of the switch or the
    wall, whichever comes first."""
    t0 = h.clock.now
    ident = {"1": ("u1@example.com", "")}
    store = h.switcher._usage_store
    read_at, due = None, t0
    for minute in range(int(reset7_min)):
        now = h.clock.now = t0 + minute * M
        true5 = min(100.0, start5 + rate * minute)
        true7 = min(100.0, start7 + rate * minute * ratio)
        if true5 >= 100 or true7 >= 100:
            return "wall", minute, true5, true7
        if now >= due:
            usage = _u(round(true5), t0 + 4 * H, round(true7), t0 + reset7_min * M)
            read_at, near = now, true5 >= 98 - poll_policy.ESCALATION_MARGIN_PCT
            gap = 60.0 if near else 180.0
            due = now + gap
            store.set_poll_plan({"1": (due, gap)}, ident)
        h.tick_with_entries({
            "1": UsageEntry(
                last_good=usage, fetched_at=read_at, age_s=now - read_at,
                next_poll_at=due, poll_interval_s=gap,
            ),
            "2": UsageEntry(
                last_good=_u(0, t0 + 5 * H, 16, t0 + 40 * H), fetched_at=now, age_s=0.0
            ),
        })
        if h.active_number() != 1:
            return "switched", minute, true5, true7
        due = min(due, store.entries(ident)["1"].next_poll_at or due)
    return "reset", reset7_min, true5, true7


class TestTheTwentieth:
    def _harness(self, temp_home, **kw):
        return _harness(
            temp_home, strategy="consume-first", cooldown_seconds=0.0, **kw
        )

    def test_it_is_used_to_the_end(self, temp_home):
        """That day's burn: 4.3 points a minute, gone at 12:33 with 5h 72%."""
        h = self._harness(temp_home)
        what, _, pct5, _ = _run(h, 4.3)
        assert what == "switched" and pct5 >= 90
        assert [s.trigger for s in _switches(h)] == ["proactive"]
        assert any("not left early" in p.human() for p in _polls(h))

    def test_window_capacity_off_is_as_before(self, temp_home):
        h = self._harness(temp_home, window_capacity=False)
        what, _, pct5, _ = _run(h, 4.3)
        assert what == "switched" and pct5 < 80

    @pytest.mark.parametrize("rate", [1.0, 2.0, 3.0, 4.3, 6.0, 8.0])
    def test_steady_burns_leave_late_but_before_the_wall(self, temp_home, rate):
        what, _, pct5, pct7 = _run(self._harness(temp_home), rate)
        assert what != "wall", (pct5, pct7)
        if what == "switched":
            assert pct5 >= 98 - 2.5 * rate or pct7 >= 97

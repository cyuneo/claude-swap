"""The burn-rate line holds still on one burn rate (R10, 2026-11-21 06:29-06:53:
69% → 53% → 69% with nothing but the poll cadence changing, five proactive
switches in 23 minutes, a target picked under a 69% line over its own 53% one
tick later), and the hold says which value it compared."""

from __future__ import annotations

from claude_swap import burn_line as bl
from claude_swap import poll_policy
from claude_swap.account_policy import PolicyTable
from claude_swap.autoswitch import NoSwitchEvent, SwitchEvent, ThresholdMap
from claude_swap.usage_store import UsageEntry
from tests.test_burn_line import H, M, _harness, _u

URGENT = poll_policy.URGENT_INTERVAL_S
NORMAL = poll_policy.MIN_INTERVAL_S


def _entry(pct: float, reset: float, at: float, interval: float) -> UsageEntry:
    return UsageEntry(
        last_good=_u(pct, reset, 10), fetched_at=at, age_s=0.0,
        poll_interval_s=interval,
    )


def _line(h, now: float, read_at: float, interval: float, reset: float) -> float:
    """One tick's lines for #1, read at ``read_at`` on a steady 5.5 points a
    minute from 22% at the start, with the given poll plan."""
    pct = 22 + 5.5 * (read_at - h.clock.now) / 60
    usage = {"1": _u(pct, reset, 10)}
    h.engine._apply_dynamic_lines(
        "1", {"1": _entry(pct, reset, read_at, interval)}, usage, PolicyTable(),
        ThresholdMap({}, h.settings.threshold), h.settings, {}, set(), now=now,
    )
    return h.engine._line_info["line"]


def _warm(h, reset: float) -> float:
    """#1 polled every 3 minutes (22%, 38.5%, 55%); returns the time of the
    last reading."""
    t0 = h.clock.now
    for i in range(3):
        _line(h, t0 + i * 180, t0 + i * 180, NORMAL, reset)
    return t0 + 360


class TestOneRateOneLine:
    def test_a_brought_forward_poll_does_not_lift_the_line(self, temp_home):
        h = _harness(temp_home, threshold=90.0)
        reset = h.clock.now + 4 * H
        t = _warm(h, reset)
        low = h.engine._line_info["line"]
        assert low < 60  # 5.5 points a minute over a 3-minute gap
        # the urgent poll (60 s) for one reading, then the normal plan again:
        # one burn rate, so one line
        lines = [
            _line(h, t + 60, t, URGENT, reset),  # brought forward
            _line(h, t + 120, t + 120, NORMAL, reset),  # read, normal plan
            _line(h, t + 180, t + 120, NORMAL, reset),
            _line(h, t + 240, t + 120, URGENT, reset),  # and again
            _line(h, t + 300, t + 300, NORMAL, reset),
        ]
        assert lines == [low] * 5

    def test_a_shorter_gap_that_lasts_lifts_it(self, temp_home):
        h = _harness(temp_home, threshold=90.0)
        reset = h.clock.now + 4 * H
        t = _warm(h, reset)
        low = h.engine._line_info["line"]
        lines = [
            _line(h, t + 60 * i, t + 60 * i, URGENT, reset) for i in range(1, 6)
        ]
        assert lines[:3] == [low] * 3
        assert lines[-1] > low + bl.RELAX_PCT  # after RELEASE_S, not before

    def test_a_faster_burn_still_lowers_it_at_once(self, temp_home):
        h = _harness(temp_home, threshold=90.0)
        reset = h.clock.now + 4 * H
        t = _warm(h, reset)
        low = h.engine._line_info["line"]
        h.clock.now -= 180  # the next reading 33 points up: 11 a minute
        assert _line(h, t + 180, t + 180, NORMAL, reset) < low

    def test_a_margin_from_an_earlier_stint_is_not_carried_in(self, temp_home):
        h = _harness(temp_home, threshold=90.0)
        reset = h.clock.now + 4 * H
        track = h.engine._burn_tracks.setdefault(("1", "five_hour"), bl.WindowTrack())
        track.margin = 40.0  # latched hours ago, on another workload
        h.engine._burn_active = "2"
        assert _line(h, h.clock.now, h.clock.now, NORMAL, reset) == 90.0


class TestTargetBelowItsNextLine:
    def _depart(self, h, peer: float):
        """#1 read every minute (status line) at 5.5 points a minute: a
        21-point margin, its line at 69%. #2 sits at ``peer``. Ticks until a
        switch, then one tick on the new account, read once more and
        re-planned at the active floor the way a switch leaves it: no spaced
        readings of its own yet, so a 3-minute gap. Returns the switches and
        the new account's line and pct on that tick."""
        t0 = h.clock.now
        reset = t0 + 4 * H
        for minute in range(10):  # to 71.5%: 100% not yet in reach
            h.clock.now = t0 + minute * M
            pct = 22 + 5.5 * minute
            h.tick_with_entries({
                "1": _entry(pct, reset, h.clock.now, NORMAL),
                "2": _entry(peer, reset, h.clock.now, 300.0),
            })
            if h.active_number() != 1:
                break
        moved = [e for e in h.events if isinstance(e, SwitchEvent)]
        h.clock.advance(M)
        landed = peer + 5.5
        h.tick_with_entries({
            "1": _entry(pct, reset, h.clock.now - M, 300.0),
            "2": _entry(landed, reset, h.clock.now, NORMAL),
        })
        return moved, h.engine._line_info, landed

    def test_no_move_onto_an_account_over_the_line_it_would_have(self, temp_home):
        # 55% clears the active's 21 points, not the ~37 a 3-minute gap gives
        # it once active: it would be over its line the tick it lands
        h = _harness(temp_home, threshold=90.0, cooldown_seconds=300.0)
        moved, _, _ = self._depart(h, 55)
        assert moved == []
        assert h.active_number() == 1

    def test_a_target_lands_below_its_line(self, temp_home):
        h = _harness(temp_home, threshold=90.0, cooldown_seconds=300.0)
        moved, info, landed = self._depart(h, 40)
        assert [s.trigger for s in moved] == ["proactive"]
        assert info["account"] == "2" and landed < info["line"]
        assert h.active_number() == 2
        assert len([e for e in h.events if isinstance(e, SwitchEvent)]) == 1


class TestTheHoldNamesWhatItCompared:
    def test_below_threshold_quotes_projection_and_reading(self, temp_home):
        h = _harness(temp_home, threshold=90.0)
        t0 = h.clock.now
        reset = t0 + 4 * H
        for i, pct in enumerate((20, 30, 40, 50)):
            h.clock.now = t0 + i * 180
            h.tick_with_entries({
                "1": _entry(pct, reset, h.clock.now, NORMAL),
                "2": _entry(10, reset, h.clock.now, 300.0),
            })
        held = [e for e in h.events if isinstance(e, NoSwitchEvent)]
        assert held[0].detail == "5h 20% < 90%"  # no margin yet: one number
        line = h.engine._line_info["line"]
        projected = 50 + (90 - line)
        assert held[-1].reason == "below-threshold"
        assert held[-1].detail == (
            f"5h projected {projected:g}% < 90% (reading 50%)"
        )


class TestReplanKeepsTheActiveCadence:
    def test_a_sooner_candidate_poll_is_kept_at_the_active_interval(self, temp_home):
        h = _harness(temp_home)
        store = h.switcher._usage_store
        ident = {"2": ("u2@example.com", "")}
        from claude_swap.usage_store import FetchRecord

        store.record({"2": FetchRecord(usage=_u(10, h.clock.now + H))}, ident)
        soon = h.clock.now + 60.0
        store.set_poll_plan({"2": (soon, 600.0)}, ident)
        h.switcher._replan_new_active("2", "u2@example.com", "")
        row = store.entries(ident)["2"]
        assert row.next_poll_at == soon  # never pushed later
        assert row.poll_interval_s == NORMAL

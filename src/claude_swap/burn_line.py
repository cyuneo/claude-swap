"""Burn-rate switch line and spread (平摊) rounds — pure math, no I/O.

The max line (``autoswitch.threshold``, 最高额度, or an account's own
``cswap threshold`` / ``max5h`` / ``max7d``) stays the single top line. Two
things may lower it for one tick; neither may ever raise it:

* **Burn-rate line.** Readings arrive every few minutes (polls), or with each
  finished request when the status line hands them over. Parallel agents can
  burn 5-10 points a minute, so an account read at 70% can be at 100% before
  the next reading. The line is lowered by what the account is expected to
  burn before a newer reading can arrive and a switch can land::

      line = max_line - rate * (reading_gap + tick + SWITCH_LATENCY_S) * SAFETY

  floored at ``FLOOR_PCT`` (never below the max line's own value when that is
  lower). Slow use (under ``MIN_RATE_PER_MIN``) keeps the max line. The rate
  counts only readings since the account became active (idle time would dilute
  it); until it has its own, the rate of the account it replaced carries over.

  A candidate carries the same margin, or the one it would get on its first
  tick as the active account when that is larger (its reading gap after the
  switch), so a target is not over its line one tick after landing on it.
  Except when the active account would reach 100% before a newer reading:
  then an account with clearly more real room is a target. On the last tick
  that can still leave in time (judged on the account's own rate, with the
  reading's age) the room to beat is what will be left by the next tick, and
  the no-return bar lifts: the at-limit escape, one tick before the wall.

  An active account whose weekly quota is about to expire keeps its max line
  (``EXPIRING_FLOOR_PCT`` is the floor instead): what it has left is lost at
  the reset, so leaving early only wastes it. Readings come faster instead,
  and it still leaves when at its rate it would be at 100% before a later
  tick could get a switch through (no safety factor: the expected burn), or
  when no reading came for ``EXPIRING_BLIND_S``.

  The margin grows at once but shrinks only after ``RELEASE_S`` of clearly
  smaller ones: a poll brought forward shortens the gap for one reading, and
  the line it raised would fall straight back.

* **Spread rounds.** With ``autoswitch.spreadSteps`` (e.g. 50,70,80) every
  eligible account is filled round by round: the round is the first step some
  eligible account is still at least ``hysteresis`` points below; the max line
  is the last round. A window reset lowers usage, so the round falls back by
  itself. Accounts whose weekly quota would expire unused (capacity at risk)
  are exempt and keep the max line. Eligible means the ranking could land on
  it, and a round only brings a switch forward: once the active account is
  over its real max line, or about to hit the wall, targets are judged without
  the round's margin.

The engine applies both as a *projection*: an account is judged on
``pct + margin`` against its own lines, which is exactly ``pct`` against
``line - margin`` for every window and every line kind at once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Seconds between the decision to switch and the new login being used by the
# open sessions (credential write, pickup), on top of the engine tick.
SWITCH_LATENCY_S = 30.0
# Multiplier on the expected burn: rates accelerate as agents fan out.
SAFETY = 1.5
# The burn-rate line never drops below this (unless the max line itself is
# lower): past it the burn rate is noise or the reading gap is the real fix.
FLOOR_PCT = 50.0
# The floor for an active account whose weekly quota is about to expire.
EXPIRING_FLOOR_PCT = 98.0
# It is judged on its last reading plus its burn since; past this age that is
# too much of a guess, and the ordinary burn-rate line applies again.
EXPIRING_BLIND_S = 600.0
# Below this rate (points/minute) the max line is kept unchanged.
MIN_RATE_PER_MIN = 0.5
# Samples older than this do not count toward the rate.
LOOKBACK_S = 900.0
# Two readings closer than this are too short a span for a rate (integer
# steps would read as huge rates).
MIN_SPAN_S = 150.0
# A window counts as reset when its reset time moves by more than this, or
# its pct falls by more than RESET_DROP_PCT.
RESET_MOVE_S = 600.0
RESET_DROP_PCT = 2.0
# A freshly switched-to account has no samples yet; the workload's rate from
# the account it replaced carries over for this long.
CARRY_S = 900.0
# Anti-jitter: a margin may grow at once (safety), but shrinks only when the
# new one is at least this many points smaller, and has been for RELEASE_S.
RELAX_PCT = 3.0
# A brought-forward poll shortens the reading gap for one reading only: the
# line it would raise falls straight back with the next normal plan (69% →
# 53% → 69% on one burn rate, a switch each way). One normal poll gap.
RELEASE_S = 180.0
# Keep at most this many samples per window.
MAX_SAMPLES = 32
# A reading this much older than the last sample is not a late arrival: the
# clock stepped back (NTP, WSL after a host sleep), so the history is void.
CLOCK_BACK_S = 300.0
# A stored time this far ahead of the clock was written before such a step.
FUTURE_SLACK_S = 120.0


@dataclass(frozen=True)
class Sample:
    t: float
    pct: float
    reset: float | None


@dataclass
class WindowTrack:
    """Readings of one window of one account, newest last."""

    samples: list[Sample] = field(default_factory=list)
    margin: float = 0.0  # latched margin (anti-jitter)
    # (since, margin): a clearly smaller margin waiting out RELEASE_S
    pending: tuple[float, float] | None = None

    def add(self, t: float, pct: float, reset: float | None) -> bool:
        """Add a reading; returns False when it is not newer than the last.
        A window reset or a clock stepped back clears the history (and the
        latched margin)."""
        if not (math.isfinite(t) and math.isfinite(pct)):
            return False
        if self.samples:
            last = self.samples[-1]
            if t <= last.t - CLOCK_BACK_S:
                self.samples.clear()
                self.margin, self.pending = 0.0, None
            elif t <= last.t:
                return False
        if self.samples:
            moved = (
                reset is not None
                and last.reset is not None
                and abs(reset - last.reset) > RESET_MOVE_S
            )
            if moved or pct < last.pct - RESET_DROP_PCT:
                self.samples.clear()
                self.margin, self.pending = 0.0, None
        self.samples.append(Sample(t, pct, reset))
        cutoff = t - LOOKBACK_S
        while len(self.samples) > 1 and (
            self.samples[0].t < cutoff or len(self.samples) > MAX_SAMPLES
        ):
            self.samples.pop(0)
        return True

    def rate(self, now: float, since: float = -math.inf) -> float | None:
        """Points per minute, or None without a long enough span.

        The larger of the whole-lookback rate and the latest pair spanning at
        least ``MIN_SPAN_S``: the first is steady, the second catches an
        acceleration. Half a point is taken off each rise so integer steps on
        slow use do not read as a rate. ``since``: readings before it do not
        count (the account sat idle after them, which would dilute the rate
        of the workload now on it)."""
        pts = [
            s for s in self.samples
            if now - s.t <= LOOKBACK_S + MIN_SPAN_S and s.t >= since
        ]
        if len(pts) < 2:
            return None
        last = pts[-1]
        rates = []
        first = pts[0]
        if last.t - first.t >= MIN_SPAN_S:
            rates.append(_slope(first, last))
        for prev in reversed(pts[:-1]):
            if last.t - prev.t >= MIN_SPAN_S:
                rates.append(_slope(prev, last))
                break
        if not rates:
            return None
        return max(0.0, *rates)


@dataclass
class BurnState:
    """What the rate needs to survive a restart or a ``--once`` run."""

    tracks: dict[tuple[str, str], WindowTrack]
    active: str | None
    carry: tuple[float, dict[str, float]]
    urgent_at: list[float]


def state_to_json(state: BurnState) -> dict:
    """Numbers only: slot numbers, times and percentages."""
    return {
        "active": state.active,
        "carryAt": state.carry[0] if math.isfinite(state.carry[0]) else None,
        "carry": state.carry[1],
        "urgentAt": state.urgent_at,
        "tracks": [
            {
                "account": num,
                "window": key,
                "margin": track.margin,
                "pending": list(track.pending) if track.pending else None,
                "samples": [[s.t, s.pct, s.reset] for s in track.samples],
            }
            for (num, key), track in state.tracks.items()
            if track.samples
        ],
    }


def state_from_json(doc: dict) -> BurnState:
    """The inverse; raises on anything malformed (the caller starts empty)."""
    tracks = {}
    for row in doc["tracks"]:
        track = WindowTrack(margin=float(row["margin"]))
        pending = row.get("pending")  # absent in files from older versions
        if pending is not None:
            track.pending = (float(pending[0]), float(pending[1]))
        for t, pct, reset in row["samples"]:
            track.samples.append(
                Sample(float(t), float(pct), None if reset is None else float(reset))
            )
        tracks[(str(row["account"]), str(row["window"]))] = track
    carry_at = doc.get("carryAt")
    return BurnState(
        tracks,
        None if doc.get("active") is None else str(doc["active"]),
        (
            float("-inf") if carry_at is None else float(carry_at),
            {str(k): float(v) for k, v in doc.get("carry", {}).items()},
        ),
        [float(t) for t in doc.get("urgentAt", [])],
    )


def drop_future(state: BurnState, now: float) -> BurnState:
    """Without what lies ahead of the clock (it stepped back since the save):
    samples that would refuse every new reading, stamps that would count
    against the urgent-poll cap and a carried rate that would never expire."""
    limit = now + FUTURE_SLACK_S
    tracks = {}
    for key, track in state.tracks.items():
        kept = [s for s in track.samples if s.t <= limit]
        if len(kept) == len(track.samples):
            tracks[key] = track
        elif kept:
            pending = track.pending
            if pending is not None and pending[0] > limit:
                pending = None
            tracks[key] = WindowTrack(kept, track.margin, pending)
    return BurnState(
        tracks,
        state.active,
        (float("-inf"), {}) if state.carry[0] > limit else state.carry,
        [t for t in state.urgent_at if t <= limit],
    )


def merge_states(mine: BurnState, disk: BurnState | None, now: float) -> BurnState:
    """This process's state over the file's, for two engines side by side:
    every reading either saw (replayed in order, so resets still apply) and
    every urgent poll of the trailing hour. The rest stays this process's."""
    mine = drop_future(mine, now)
    tracks = dict(mine.tracks)
    urgent = set(mine.urgent_at)
    if disk is not None:
        disk = drop_future(disk, now)
        urgent.update(disk.urgent_at)
        for key, other in disk.tracks.items():
            own = tracks.get(key)
            if own is None:
                tracks[key] = other
                continue
            merged = WindowTrack()
            for s in sorted({*own.samples, *other.samples}, key=lambda s: s.t):
                merged.add(s.t, s.pct, s.reset)
            merged.margin, merged.pending = own.margin, own.pending
            tracks[key] = merged
    return BurnState(
        tracks,
        mine.active,
        mine.carry,
        sorted(t for t in urgent if now - t < 3600.0),
    )


def _slope(a: Sample, b: Sample) -> float:
    rise = b.pct - a.pct
    rise = max(0.0, rise - 0.5) if rise > 0 else rise
    return rise / ((b.t - a.t) / 60.0)


def lead_seconds(reading_gap_s: float, tick_s: float) -> float:
    """How long a crossing can go unseen and unacted on."""
    return max(0.0, reading_gap_s) + max(0.0, tick_s) + SWITCH_LATENCY_S


def raw_margin(rate_per_min: float | None, lead_s: float) -> float:
    """Expected burn (points) before the next reading lands and a switch
    takes effect, with the safety factor; 0 on slow or unknown use."""
    if rate_per_min is None or rate_per_min < MIN_RATE_PER_MIN:
        return 0.0
    return math.ceil(rate_per_min * lead_s / 60.0 * SAFETY)


def latch(track: WindowTrack, margin: float, now: float) -> float:
    """Anti-jitter: grow at once, shrink only by at least ``RELAX_PCT`` and
    only once every margin since ``RELEASE_S`` ago was that much smaller (to
    the largest of them). A tick that is not clearly smaller starts over."""
    if margin >= track.margin:
        track.margin, track.pending = margin, None
    elif margin > track.margin - RELAX_PCT:
        track.pending = None
    elif track.pending is None or now < track.pending[0]:
        track.pending = (now, margin)
    else:
        since, smaller = track.pending
        smaller = max(smaller, margin)
        if now - since >= RELEASE_S:
            track.margin, track.pending = smaller, None
        else:
            track.pending = (since, smaller)
    return track.margin


def burn_line(max_line: float, margin: float, floor: float = FLOOR_PCT) -> float:
    """The lowered line, never above ``max_line`` nor below the floor."""
    floor = min(max_line, floor)
    return max(floor, min(max_line, max_line - margin))


def seconds_to_line(pct: float, line: float, rate_per_min: float | None) -> float | None:
    """When the window reaches ``line`` at the current rate (None: never)."""
    if rate_per_min is None or rate_per_min <= 0:
        return None
    return max(0.0, (line - pct) / rate_per_min * 60.0)


def spread_round(
    steps: tuple[float, ...],
    max_line: float,
    pcts: list[float],
    hysteresis: float,
) -> float:
    """The current spread step: the first step some eligible account is still
    at least ``hysteresis`` points below; the max line when none is (or no
    steps are below it). ``pcts`` are the eligible accounts' 5h usage."""
    for step in steps:
        if step >= max_line:
            break
        if any(p < step - hysteresis for p in pcts):
            return step
    return max_line

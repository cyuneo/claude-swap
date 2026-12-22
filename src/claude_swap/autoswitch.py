"""Auto-switch engine: poll usage, switch accounts before they hit rate limits.

``AutoSwitchEngine`` is UI-agnostic — no printing, no argparse, no TUI
imports. It composes a :class:`ClaudeAccountSwitcher`, evaluates a threshold
policy each :meth:`~AutoSwitchEngine.tick`, and reports everything through
typed events handed to an ``on_event`` callback; the CLI renders them as
human lines or JSONL, and any future frontend (TUI dashboard, menubar) can
consume the same stream.

Policy in one paragraph: when any of the active account's usage windows (5h,
7d, and the per-model windows named by ``settings.model``) reaches its own
switch line — that account's **effective threshold** (its per-account
override where one is set, otherwise ``settings.threshold``), or
``settings.weekly_threshold`` for the windows that reset weekly once that is
set — switch to the candidate with the most headroom measured against its
own lines (see ``lines.py``; with one line it is plain ``100 - max pct``) —
proactively, so the old account is
still valid while a running Claude Code picks the new one up (this is what
makes the macOS ~30s Keychain cache latency harmless). Candidates must sit
below every one of their lines and beat the active account by
``hysteresis_pct`` points so two accounts hovering at a line never
ping-pong, and a ``cooldown_seconds`` floor bounds the switch rate (bypassed
only when the active account is hard at its limit). Physical questions —
exhausted, at its limit, when does quota return — read the raw percentages. Before
activation the target's token is *freshened* (refreshed if it expires within
10 minutes — twice Claude Code's refresh buffer, so a running Claude Code's
under-lock re-read sees a fresh token and aborts its own refresh); a target
whose refresh token is dead gets quarantined instead of activated. When the
active account's own usage becomes unreadable for ``unhealthy_ticks``
consecutive ticks, the engine fails over to any healthy candidate.

Cooldown and quarantine persist in ``<backup_root>/autoswitch_state.json``
(so cron-driven ``cswap auto --once`` ticks behave across processes), mutated
read-modify-write under a dedicated file lock.
"""

from __future__ import annotations

import enum
import json
import logging
import math
import os
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import ClassVar

from claude_swap import oauth, poll_policy
from claude_swap.account_policy import (
    AccountPolicyStatus,
    Identity,
    PolicyTable,
    all_policy_blocked,
    candidate_tiers,
    evaluate_account_policy,
    latest_reset_reserve,
    load_policies,
    paced_7d_limit,
    policy_key,
    with_single_reserve,
)
from claude_swap.autoswitch_files import (
    STATUS_SCHEMA_VERSION,
    manual_hold_end,
    read_history,
    redact_emails,
    write_status,
)
from claude_swap.exceptions import ClaudeSwitchError, LockError
from claude_swap.json_output import SCHEMA_VERSION, USAGE_TOKEN_EXPIRED
from claude_swap.lines import BindingWindow, binding_window, window_line
from claude_swap.locking import FileLock
from claude_swap.paths import (
    get_claude_settings_path,
    get_credentials_path,
    get_global_config_path,
)
from claude_swap.poll_policy import (
    ESCALATION_MARGIN_PCT,
    RESET_SLACK_S,
    binding_pct,
)
from claude_swap.process_detection import busy_chats
from claude_swap.settings import (
    AutoSwitchSettings,
    atomic_write_json,
    load_settings,
    parse_model_names,
    pause_active,
    read_account_check,
    settings_path,
)
from claude_swap.switcher import ClaudeAccountSwitcher
from claude_swap.usage_store import due_candidate, plan_oversleeps_interval
from claude_swap.window_capacity import plan_ratio
from claude_swap import window_capacity as wcap
from claude_swap import burn_line as bl
from claude_swap.settings import parse_spread_steps
from claude_swap.window_capacity import AccountCapacity

STATE_FILENAME = "autoswitch_state.json"
BURN_STATE_FILENAME = "autoswitch_burn.json"
STATE_SCHEMA_VERSION = 1

# Triggers that are optimizations rather than escapes: they honor the
# proactive cooldown. `policy-limit` is deliberately absent — a personal limit
# is a hard constraint, so like `at-limit` it must not keep burning the
# account through a cooldown. `reserve-return` (leave a reserve account once a
# normal one qualifies again) and `schedule` (move onto an account whose own
# time window is open) are optimizations and wait.
_COOLDOWN_TRIGGERS = ("proactive", "consume-first", "reserve-return", "schedule")
# Voluntary moves: never onto a reserve account, and they hold (NO_ACTION)
# rather than report BLOCKED when nothing qualifies.
_VOLUNTARY_POLICY_TRIGGERS = ("reserve-return", "schedule")

# autoswitch.waitForIdle: a move that is about the account's schedule, not a
# limit, waits this long for the chats to be idle, then goes anyway.
SCHEDULE_WAIT_MAX_S = 30 * 60.0
# A wait picked up again after a longer silence than this (engine stopped,
# machine asleep) is a new one. Wide enough for a cron-driven ``--once``.
WAIT_GAP_MAX_S = 3600.0
# The state file's records of a wait (see AutoSwitchEngine._idle_waits).
_WAIT_KEYS = ("waitingIdle", "waitingSchedule")
# ... and of Claude Code's account check being off (_account_check_off_since).
_CHECK_KEYS = ("accountCheckOffSince", "accountCheckFile")
# What an account without any burn rate of its own is taken to burn (points a
# minute, the fastest seen; see burn_line.py) when readings do not come at
# the normal pace (a recent 429, a backoff, a hold): a wait must not run past
# the max line unseen.
UNKNOWN_BURN_PER_MIN = 10.0
# Reasons of a tick where the user keeps the account: a schedule starts over.
_SCHEDULE_ENDING_REASONS = ("paused", "manual-hold")
# Reasons of a tick that could not judge the move: it does not end a wait.
_WAIT_KEEPING_REASONS = ("stale-usage", "active-usage-unknown", "active-idle")

_logger = logging.getLogger("claude-swap")

# Systemic freshen refusals, MOST ACTIONABLE FIRST. Deterministic conditions
# that every candidate hits identically, so the tick reports one of them —
# and the order decides which, because reporting the wrong one is how a cause
# needing a human hides behind one that clears itself. store-unmirrored and
# invalid_client stay until somebody unsets an env var or fixes a client
# registration, and stash-unreadable until they unlock a keychain, fix a mode,
# or purge the row; consume-busy is gone by the next pass. stash-unreadable is
# the one that is per-SLOT rather than global, which costs nothing here: this
# message is only ever emitted when NO candidate freshened, so naming the real
# cause of the only slot that had one beats "(network?)".
_SYSTEMIC_MESSAGES = {
    "store-unmirrored": "CLAUDE_SECURESTORAGE_CONFIG_DIR is set — unset it or "
                        "run cswap from a normal shell",
    "invalid_client": "cswap's OAuth client was rejected — systemic, not this "
                      "account",
    "stash-unreadable": "a stashed successor is unreadable — unlock the "
                        "keychain or fix the file, then retry; "
                        "`cswap unclaimed` inspects it",
    "consume-busy": "another cswap surface holds the slot — retries next pass",
}
# Insertion order IS the precedence order, so the remedy and its rank cannot
# drift apart.
_SYSTEMIC_STATUSES = tuple(_SYSTEMIC_MESSAGES)

# Freshen targets whose access token expires within this window: twice Claude
# Code's own 5-minute refresh buffer, so its post-lock "abort refresh if not
# expired" re-read holds with margin after our swap.
FRESHEN_BUFFER_MS = 10 * 60 * 1000

# Sleep caps around a known quota reset (RESET_SLACK_S lives in poll_policy
# with the rest of the cadence numbers). Recheck at the exhausted-account poll
# cadence: providers can grant quota before the previously reported reset, and
# a long engine sleep must not suppress the fetch that discovers it.
MAX_SLEEP_S = poll_policy.EXHAUSTED_INTERVAL_S
NO_RESET_FALLBACK_S = 300.0

# Idle-hold cap (elapsed, not ticks — the hold itself slows the cadence to
# NO_RESET_FALLBACK_S): an owned-and-expired token normally means Claude Code
# is idle and will self-heal on next use, but a *dead* refresh token with an
# active user would look identical forever, so after this long the engine
# falls back to normal unhealthy counting.
IDLE_HOLD_MAX_S = 30 * 60.0

# Anti-flap margin for the every-account-above-threshold escape, measured on
# the axis that escape ranks by: a target must come back at least this much
# sooner than the account we are leaving. Five minutes is comfortably longer
# than one poll cycle, so two accounts whose windows roll over close together
# cannot trade places on measurement jitter — the reverse move never clears
# the margin. The percentage-point hysteresis is unmeetable in this state by
# construction (everything is within a few points of its limit), which is why
# it needs its own unit rather than a reused one.
RECOVERY_HYSTERESIS_S = 300.0

# Horizon past which a sooner reset stops being worth real headroom. The escape
# above was measured on minutes-scale resets; days-scale is the opposite trade,
# since neither account returns within the session. 4h keeps most of a 5-hour
# cycle on the recovery ranking: a 5h window can be up to 5h from resetting, so
# a peer bound by one that is 4h-5h out falls back to headroom ranking instead.
# Deliberately the conservative side of that boundary -- ranking by headroom
# where the reset is still an hour away costs at most one extra move, while a
# wider horizon would rank by a reset the session may never see.
RECOVERY_HORIZON_S = 4 * 3600.0

# Anti-flap margin on the headroom axis, as a RATIO rather than percentage
# points: strictly-more is no margin at all — one point moves the engine, the
# target burns it back, and it ping-pongs. A ratio makes the move one-way.
HORIZON_HEADROOM_RATIO = 2.0

# The two anti-flap thresholds are both anchored to `active_headroom`, which
# leaves a band where a peer is VISIBLE (the spent clause goes false, so the
# reset axis switches off) yet UNCHOOSABLE (it misses the margin). Measured,
# active 3.00 pts took a 0.10-pt peer over a 5.99-pt one, discarding 60x the
# runway; and inside the band monotonicity inverts, so adding headroom flips a
# move into a refusal.
#
# No single constant removes both ends — the two band widths sum to
# `active x HORIZON_HEADROOM_RATIO - SPENT_HEADROOM_PCT`, so shrinking one
# grows the other. Measured, not argued. The fix is in the ranking instead:
# `best_candidate_headroom` carries no floor, and margin failures are
# re-admitted through a one-way fallback used only when nothing else
# qualifies.

# Below this an account is spent, and headroom comparisons between two spent
# accounts compare noise (a point is under ten minutes of work, less than two
# poll intervals). When EVERY candidate is down here, rank by reset instead —
# sit where quota returns first, however far out — rather than parking on
# whichever account we happen to hold.
SPENT_HEADROOM_PCT = 3.0

# An escape (at-limit, policy-limit, failover) lands where there is room to
# work. Ranked on the strategy's key alone, consume-first took the account
# whose week resets first even with 1% of its 5h window left, and had to
# leave it again minutes later (12-21 11:48 #3->#1, 11:50 #1->#4). Accounts
# with at least this much headroom go first; below it only when none has.
ESCAPE_ROOM_PCT = 5.0
_ESCAPE_TRIGGERS = ("at-limit", "policy-limit", "failover")


def escape_room_tier(headroom: float) -> int:
    """0 for an escape target with room to work, 1 for one nearly spent."""
    return 0 if headroom >= ESCAPE_ROOM_PCT else 1


def _recovery_is_useful(
    candidate_recovery_ts: float,
    active_recovery_ts: float,
    active_headroom: float,
    best_candidate_headroom: float,
    now: float,
) -> bool:
    """Rank THIS candidate by soonest reset, rather than by headroom?

    Two clauses, one place. Deciding it from four scattered gates left
    reachable holes in four of the sixteen combinations.

    Reset wins when everything worth having is spent — below
    ``SPENT_HEADROOM_PCT`` a headroom edge is under two poll intervals, so the
    only real question is which account returns first. Asked of the active and
    the BEST candidate, not of every account: an unknown headroom is not
    evidence of an empty one, and requiring all of them let a single sentinel
    row veto the check for everybody.

    It also wins when THIS candidate is back soon. Asked per candidate, not
    once on the active: an active bound by its weekly window sits days out
    while a peer's five-hour window returns in minutes.

    Past the horizon we rank by headroom, and when no candidate meets the ratio
    nobody qualifies — an active holding more quota than any peer can offer
    should keep the work.

    THE AXIS IS A PROPERTY OF THE PAIR, not of the candidate alone, and that
    is what stops the two guards leaking into each other. Each anti-flap gate
    is one-way on its OWN axis — hysteresis on recovery, a ratio on headroom —
    but a switch swaps which account is "active". Keying the choice on the
    candidate alone flipped the axis with it, so a pair straddling the horizon
    took one gate going out and the OTHER coming back, and neither guard ever
    saw both legs:

        acct 1   8 points, reset 109h out      acct 2   3 points, reset 3.5h out
        active=1 -> candidate inside  -> recovery: 3.5h < 109h      moves
        active=2 -> candidate outside -> headroom: 8 >= 3*2         moves back

    Measured: 47 credential rewrites over 3.9h on frozen inputs, ending only
    when the sooner reset landed. ``either side inside`` is symmetric under
    that swap, so the axis survives the move and the gate that permitted the
    outbound leg is the one asked about the return — where hysteresis refuses
    it, because the account we just left is now the distant one.

    Why EITHER and not BOTH: requiring both would refuse the #202 case this
    horizon exists to preserve — a weekly-bound active sitting days out while
    a peer's five-hour window returns in eight minutes. Measured across
    multiple ticks, both rules were checked against both shapes:

        rule    oscillating pair        #202 pair
        cand    moves, moves back       moves, moves back   (the bug)
        both    never moves             never moves         (breaks #202)
        either  moves, then holds       moves, then holds   (wanted)

    The #202 case oscillated on the original code too — its test ticks once,
    so it only ever observed the outbound leg.

    The step between the two axes is NOT monotone, and an earlier version of
    this docstring claimed it was ("0 inversions"). Re-swept directly over the
    predicate — active 1..12 pts against a peer walked 0.5..40 at 0.05, four
    reset shapes — a strictly-better peer does flip a move into a refusal, and
    every case sits on one point: `peer_h` crossing SPENT_HEADROOM_PCT, where
    the spent clause goes false and the axis changes underneath the comparison.

    That is the axis boundary, not a leak, and it is NOT reachable through
    `tick()`: the fallback at the bottom of the ranking loop re-admits exactly
    those candidates. A reviewer re-took the same sweep and got a different
    count from mine, which is the point — the count depends on the sweep's step
    and reset shapes, so it is stated as WHERE rather than HOW MANY.
    """
    if (
        active_headroom <= SPENT_HEADROOM_PCT
        and best_candidate_headroom <= SPENT_HEADROOM_PCT
    ):
        # The axis CAN change as the fleet burns, and that is not a leak:
        #
        #     out    active 2.0 / peer 4.0   headroom axis, 4.0 >= 2.0x2
        #     back   active 3.0 / peer 2.0   recovery  axis, 10h vs 80h
        #
        # Each leg is legitimate on the axis its own state selects, and the
        # transition is in the DATA rather than in the gates: constraining
        # either gate does not remove it.
        return True
    return (
        candidate_recovery_ts - now <= RECOVERY_HORIZON_S
        or active_recovery_ts - now <= RECOVERY_HORIZON_S
    )


# Adaptive scheduling: the baseline request volume is O(1) per tick — the
# active account plus ONE due candidate (stalest data first) — instead of
# every account in parallel, and the per-account cadence itself (movement,
# threshold distance, urgent mode, 429 recovery) lives in poll_policy, is
# persisted in the usage store by whichever collector fetched, and is shared
# by every surface. The engine escalates to a full candidate refresh only
# when a switch could actually be near: one of the active account's windows
# within ESCALATION_MARGIN_PCT of its own switch line, or active usage unknown
# (failover needs fresh candidate data). The consume-first trigger can fire outside
# that escalation band; there it decides provisionally on the stored
# snapshot and escalates at commit time, when a switch would actually fire
# (the two-phase commit in _tick_inner).


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _pause_detail(paused_until: float | str) -> str:
    if paused_until == "forever":
        return "until resumed (cswap auto --resume)"
    try:
        stamp = time.strftime(
            "%Y-%m-%d %H:%M", time.localtime(float(paused_until))
        )
    except (OverflowError, ValueError, OSError):
        # A far-future epoch (hand-set) is still a pause; never fail a tick
        # over its display.
        stamp = f"epoch {float(paused_until):.0f}"
    return f"until {stamp} (cswap auto --resume to end early)"


_PAUSE_AT_LIMIT_NOTE = "; still switches at the limit"


def pct_label(value: float) -> str:
    """A percentage for display, as configured: 85.555555 stays itself
    (never a rounded "85.5556") and 99.9 never becomes a lying "100" the
    way ``.0f`` renders it. Ten significant digits still absorb IEEE float
    noise (~15th digit) in computed utilizations (100.0 - headroom).
    Displayed comparisons must format BOTH sides with this helper — mixing
    formatters can render an impossible "85.5556% < 85.555555%"."""
    return f"{value:.10g}"


def _below_line_detail(
    binding: BindingWindow | None,
    active_headroom: float,
    threshold: float,
    readings: Mapping[str, float] | None = None,
) -> str:
    """The below-threshold hold, quoting the comparison the engine made: the
    binding window's own pct against its own line ("7d 93% < 97%"), so the
    detail cannot read as a contradiction once the lines differ. The
    account-wide form is only for an account with no readable window, which
    a readable headroom rules out. ``readings``: the real window pcts; when
    a burn-rate or spread margin raised the compared one, it is named as the
    projection with the reading beside it ("5h projected 88% < 90% (reading
    67%)"), or the 67% beside a 5h 67% in the poll line reads as a typo."""
    if binding is None:
        return f"{pct_label(100.0 - active_headroom)}% < {pct_label(threshold)}%"
    compared = f"{pct_label(binding.pct)}% < {pct_label(binding.line)}%"
    reading = (readings or {}).get(binding.label)
    if reading is not None and reading != binding.pct:
        return f"{binding.label} projected {compared} (reading {pct_label(reading)}%)"
    return f"{binding.label} {compared}"


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


_UNSET = object()  # not set yet
# How far back a manual hold is looked for past tools' hold=False switches
HOLD_HISTORY_LINES = 20


@dataclass(frozen=True)
class AutoSwitchEvent:
    """Base event. ``to_json()`` payloads are additive: consumers must ignore
    unknown ``event`` kinds and unknown fields."""

    kind: ClassVar[str] = "event"
    ts: str = field(default_factory=_now_iso, kw_only=True)

    def _fields(self) -> dict:
        return {}

    def to_json(self) -> dict:
        return {
            "schemaVersion": SCHEMA_VERSION,
            "event": self.kind,
            "ts": self.ts,
            **self._fields(),
        }

    def human(self) -> str:  # pragma: no cover - overridden
        return self.kind


@dataclass(frozen=True)
class PollEvent(AutoSwitchEvent):
    kind: ClassVar[str] = "poll"
    active: dict | None  # account_ref shape, or None
    headroom: dict[str, float | None]  # account number → headroom pct (None=unknown)
    threshold: float
    # account number → last fetch-error cause ("http-429", "timeout", ...) for
    # accounts whose usage is unknown this tick, else why the last reading
    # does not count ("last reading 7m old", "window reset"). Additive field.
    fetch_errors: dict[str, str] = field(default_factory=dict)
    # account number → ordered window label → utilization pct ("5h", "7d",
    # then scoped model display names). Additive field: the binding pct alone
    # (e.g. "89%") hides which window binds — #115 was reported off that
    # ambiguity.
    windows: dict[str, dict[str, float]] = field(default_factory=dict)
    # The switch line of the weekly windows (7d and per-model) when one is
    # configured; ``threshold`` stays the 5h window's. Additive field, emitted
    # only when set. Every pct above stays RAW: the lines are applied where
    # the engine compares, never to the numbers it logs.
    weekly_threshold: float | None = None
    # Active account's personal 5h/7d limits (account_limits.json) when it has
    # its own max5h/max7d, e.g. {"5h": 30.0, "7d": 30.0}. Additive field.
    personal_limits: dict[str, float] = field(default_factory=dict)
    # Human-only label of the active account ("#2" or "#2 (alias)"); never an
    # email, so the journal of a long-running `cswap auto` carries none.
    label: str = ""
    # The active account's effective 5h line and why (burn_line.py): numbers
    # only, e.g. {"line": 78, "maxLine": 98, "reason": "burn-rate",
    # "burnRate5hPerMin": 5.2, ...}. Additive field, emitted when set.
    line_info: dict = field(default_factory=dict)

    def _fields(self) -> dict:
        fields = {
            "active": self.active,
            "headroomPct": self.headroom,
            "threshold": self.threshold,
        }
        if self.line_info:
            fields["effectiveLine"] = self.line_info
        if self.fetch_errors:
            fields["fetchErrors"] = self.fetch_errors
        if self.windows:
            fields["windowsPct"] = self.windows
        if self.weekly_threshold is not None:
            fields["weeklyThreshold"] = self.weekly_threshold
        if self.personal_limits:
            fields["personalLimitsPct"] = self.personal_limits
        return fields

    def _describe(self, num: str) -> str:
        wins = self.windows.get(num)
        if wins:
            return " · ".join(f"{name} {pct:.0f}%" for name, pct in wins.items())
        h = self.headroom.get(num)
        if h is not None:
            return f"{100 - h:.0f}%"
        err = self.fetch_errors.get(num)
        return f"? ({err})" if err else "?"

    def human(self) -> str:
        if self.active is None:
            return "poll: no active account"
        num = self.active.get("number")
        h = self.headroom.get(str(num))
        line = self.threshold
        wins = self.windows.get(str(num))
        if wins:
            # Name the binding window and quote ITS line: "93% used (switch
            # at 85%)" reads as a contradiction once the weekly window has a
            # line of its own, and the bare pct hid which window bound (the
            # #115 ambiguity). Same rule as the engine's trigger.
            binding = binding_window(
                ((label, pct, None) for label, pct in wins.items()),
                self.threshold,
                self.weekly_threshold,
            )
            used = f"{binding.label} {binding.pct:.0f}% used"
            line = binding.line
        elif h is not None:
            used = f"{100 - h:.0f}% used"
        else:
            err = self.fetch_errors.get(str(num))
            used = f"usage unknown ({err})" if err else "usage unknown"
        others = ", ".join(
            f"#{n}: {self._describe(n)}"
            for n in self.headroom
            if n != str(num)
        )
        tail = f" | others: {others}" if others else ""
        if self.personal_limits:
            switch_at = "personal limit " + ", ".join(
                f"{name} {pct_label(pct)}%"
                for name, pct in self.personal_limits.items()
            )
        else:
            switch_at = f"switch at {pct_label(line)}%"
        info = self.line_info
        if info and info.get("reason") in ("burn-rate", "spread"):
            eff = info.get("line")
            if info["reason"] == "burn-rate":
                rate = info.get("burnRate5hPerMin")
                why = f"burn {rate:g}/min" if rate is not None else "burn rate"
            else:
                why = f"spread step {pct_label(info.get('spreadStep') or 0)}%"
            switch_at += f", now {pct_label(eff)}% ({why})"
        elif info and info.get("expiring"):
            switch_at += ", weekly quota expiring: not left early"
        return f"{self.label or f'#{num}'}: {used} ({switch_at}){tail}"


@dataclass(frozen=True)
class SwitchEvent(AutoSwitchEvent):
    kind: ClassVar[str] = "switch"
    # "proactive" | "at-limit" | "failover" | "consume-first" |
    # "policy-limit" | "reserve-return" | "schedule"
    trigger: str
    from_ref: dict | None
    to_ref: dict | None
    warnings: list[str] = field(default_factory=list)
    dry_run: bool = False
    # Human-only label of the target ("#3" or "#3 (alias)"); the JSON keeps
    # the full ``to`` ref, the human line never names an email.
    to_label: str = ""
    # Set when the window-capacity rule chose the target because its weekly
    # quota is at risk: {"reason": "at-risk", "usable7dPct", "expiring7dPct",
    # "slackWindows"}. Additive field, emitted only when set.
    capacity: dict | None = None

    def _fields(self) -> dict:
        fields = {
            "trigger": self.trigger,
            "from": self.from_ref,
            "to": self.to_ref,
            "warnings": self.warnings,
            "dryRun": self.dry_run,
        }
        if self.capacity is not None:
            fields["capacity"] = self.capacity
        return fields

    def human(self) -> str:
        src = f"#{self.from_ref.get('number')}" if self.from_ref else "(none)"
        dst = (
            self.to_label or f"#{self.to_ref.get('number')}"
            if self.to_ref
            else "?"
        )
        prefix = "[dry-run] would switch" if self.dry_run else "Switched"
        why = ", weekly quota at risk" if self.capacity is not None else ""
        return f"{prefix} {src} -> {dst} ({self.trigger}{why})"


@dataclass(frozen=True)
class NoSwitchEvent(AutoSwitchEvent):
    kind: ClassVar[str] = "no-switch"
    reason: str
    detail: str = ""
    # A hold over the active account's line: {window, pct, line}, the real
    # reading against the line in effect. Only on manual-hold.
    line_crossed: dict | None = None
    # Only on waiting-idle: {busy, since, forceAt, forceAtTime} (see
    # AutoSwitchEngine._wait_for_idle).
    waiting_idle: dict | None = None

    def _fields(self) -> dict:
        fields = {"reason": self.reason, "detail": self.detail}
        if self.waiting_idle is not None:
            fields["waitingIdle"] = dict(self.waiting_idle)
        if self.line_crossed is not None:
            fields["lineCrossed"] = dict(self.line_crossed)
        return fields

    def human(self) -> str:
        return f"no switch: {self.reason}" + (f" ({self.detail})" if self.detail else "")


def _unknown_cause(entry: object) -> str | None:
    """Why an account with no fetch error has no usage this tick: its last
    reading is past the trusted age, or a window in it has reset since. None
    when it has never been read."""
    if getattr(entry, "last_good", None) is None:
        return None
    if getattr(entry, "window_rolled", False):
        return "window reset"
    age = getattr(entry, "age_s", None)
    if isinstance(age, (int, float)):
        return f"last reading {age / 60:.0f}m old"
    return None


@dataclass(frozen=True)
class QuarantineEvent(AutoSwitchEvent):
    kind: ClassVar[str] = "account-quarantined"
    number: str
    email: str
    reason: str

    def _fields(self) -> dict:
        return {"number": self.number, "email": self.email, "reason": self.reason}

    def human(self) -> str:
        return (
            f"Account-{self.number} ({self.email}) quarantined: {self.reason}. "
            f"Log in with it and run 'cswap --add-account --slot {self.number}' "
            "to recover."
        )


@dataclass(frozen=True)
class UnquarantineEvent(AutoSwitchEvent):
    kind: ClassVar[str] = "account-unquarantined"
    number: str
    email: str
    reason: str = "credentials-replaced"

    def _fields(self) -> dict:
        return {"number": self.number, "email": self.email, "reason": self.reason}

    def human(self) -> str:
        return f"Account-{self.number} ({self.email}) back in rotation ({self.reason})"


@dataclass(frozen=True)
class AllExhaustedEvent(AutoSwitchEvent):
    kind: ClassVar[str] = "all-exhausted"
    earliest_reset_at: str | None

    def _fields(self) -> dict:
        return {"earliestResetAt": self.earliest_reset_at}

    def human(self) -> str:
        if self.earliest_reset_at:
            return f"all accounts exhausted; earliest reset {self.earliest_reset_at}"
        return "all accounts exhausted; no reset time known"


@dataclass(frozen=True)
class SleepEvent(AutoSwitchEvent):
    kind: ClassVar[str] = "sleep"
    seconds: float
    until: str

    def _fields(self) -> dict:
        return {"seconds": round(self.seconds, 1), "until": self.until}

    def human(self) -> str:
        return f"sleeping {self.seconds / 60:.0f}m (until {self.until})"


@dataclass(frozen=True)
class ErrorEvent(AutoSwitchEvent):
    kind: ClassVar[str] = "error"
    message: str
    transient: bool = True

    def _fields(self) -> dict:
        return {"message": self.message, "transient": self.transient}

    def human(self) -> str:
        return f"error: {self.message}" + (" (will retry)" if self.transient else "")


@dataclass(frozen=True)
class ConfigWarningEvent(AutoSwitchEvent):
    """A configuration value is syntactically fine but provably inert (e.g.
    an ``autoswitch.model`` name no account reports). Not an error: the
    engine keeps running on the axes that do exist."""

    kind: ClassVar[str] = "config-warning"
    message: str

    def _fields(self) -> dict:
        return {"message": self.message}

    def human(self) -> str:
        return f"warning: {self.message}"


@dataclass(frozen=True)
class SettingsReloadedEvent(AutoSwitchEvent):
    """settings.json changed and the running engine now uses its values."""

    kind: ClassVar[str] = "settings-reloaded"
    settings: AutoSwitchSettings

    def _fields(self) -> dict:
        s = self.settings
        return {
            "threshold": s.threshold,
            "weeklyThreshold": s.weekly_threshold,
            "intervalSeconds": s.interval_seconds,
            "cooldownSeconds": s.cooldown_seconds,
            "hysteresisPct": s.hysteresis_pct,
            "strategy": s.strategy,
            "reserveMode": s.reserve_mode,
            "windowCapacity": s.window_capacity,
            "burnRateLine": s.burn_rate_line,
            "spreadSteps": s.spread_steps,
            "waitForIdle": s.wait_for_idle,
            "pausedUntil": s.paused_until,
        }

    def human(self) -> str:
        s = self.settings
        weekly = (
            f", weekly {pct_label(s.weekly_threshold)}%"
            if s.weekly_threshold is not None
            else ""
        )
        return (
            f"settings reloaded (threshold {pct_label(s.threshold)}%{weekly}, "
            f"every {s.interval_seconds:.0f}s)"
        )


@dataclass(frozen=True)
class PolicyLimitEvent(AutoSwitchEvent):
    """The active account reached a PERSONAL limit (account_limits.json).

    Deliberately distinct from an Anthropic rate limit: the account still
    works, the user's own policy just stops treating it as usable. ``name``
    is a display label ("#2" or "#2 (alias)"), never an email."""

    kind: ClassVar[str] = "policy-limit"
    number: str
    name: str
    reason: str

    def _fields(self) -> dict:
        return {"number": self.number, "name": self.name, "reason": self.reason}

    def human(self) -> str:
        return (
            f"{self.name}: {self.reason} "
            "(personal policy, not an Anthropic rate limit); "
            "selecting next eligible account"
        )


@dataclass(frozen=True)
class PolicyExhaustedEvent(AutoSwitchEvent):
    """Every candidate is at its personal limit: hold, never overrun one."""

    kind: ClassVar[str] = "policy-exhausted"
    # account number → human reason ("policy limit reached", ...)
    accounts: dict[str, str] = field(default_factory=dict)
    # account number → display label ("#2 (alias)"); never an email.
    names: dict[str, str] = field(default_factory=dict)

    def _fields(self) -> dict:
        fields: dict = {"accounts": self.accounts}
        if self.names:
            fields["names"] = self.names
        return fields

    def human(self) -> str:
        lines = ["No account is available under your personal usage policy."]
        lines += [
            f"    {self.names.get(num, f'#{num}')}: {why}"
            for num, why in self.accounts.items()
        ]
        return "\n".join(lines)


@dataclass(frozen=True)
class ReserveInUseEvent(AutoSwitchEvent):
    """A switch landed on a reserve account (no normal account qualified).
    ``name`` is a display label, never an email."""

    kind: ClassVar[str] = "reserve-in-use"
    number: str
    name: str

    def _fields(self) -> dict:
        return {"number": self.number, "name": self.name}

    def human(self) -> str:
        return f"Using reserve account {self.name} (no normal account is available)"


@dataclass(frozen=True)
class ReserveChangedEvent(AutoSwitchEvent):
    """``autoswitch.reserveMode`` ``latest-reset`` picked another reserve
    account; ``number`` is None when no account qualifies. ``name`` is a
    display label, never an email."""

    kind: ClassVar[str] = "reserve-changed"
    number: str | None
    name: str | None

    def _fields(self) -> dict:
        return {"number": self.number, "name": self.name}

    def human(self) -> str:
        if self.number is None:
            return (
                "No reserve account (none qualifies: it needs a recent 7d "
                "reading, and per-day or scheduled accounts never hold it)"
            )
        return f"Reserve is now {self.name} (its 7d window resets last)"


@dataclass(frozen=True)
class CapacityRiskEvent(AutoSwitchEvent):
    """An account's weekly quota became (or stopped being) at risk of
    expiring unused (window_capacity.py). Emitted on a flip only, and on
    the first observation only when at risk. ``name`` is a display label,
    never an email."""

    kind: ClassVar[str] = "capacity-at-risk"
    number: str
    name: str
    at_risk: bool
    remaining7: float
    usable7: float
    expiring7: float
    slack: float
    resets_at7: float
    # Hours until the 7d reset, for the human line (the clock is the
    # engine's, which tests fake).
    hours_to_reset: float = 0.0

    def _fields(self) -> dict:
        return {
            "number": self.number,
            "name": self.name,
            "atRisk": self.at_risk,
            "remaining7dPct": round(self.remaining7, 1),
            "usable7dPct": round(self.usable7, 1),
            "expiring7dPct": round(self.expiring7, 1),
            "slackWindows": round(self.slack, 2),
            "resetsAt7d": self.resets_at7,
        }

    def human(self) -> str:
        if not self.at_risk:
            return (
                f"{self.name}: weekly quota no longer at risk "
                f"(slack {self.slack:.1f} windows)"
            )
        return (
            f"{self.name}: weekly quota at risk: {self.remaining7:.0f}% left, "
            f"about {self.usable7:.0f}% usable before its 7d reset in "
            f"{self.hours_to_reset:.1f}h, about {self.expiring7:.0f}% will "
            f"expire (slack {self.slack:.1f} windows)"
        )


def _capacity_note(c: wcap.Capacity) -> dict:
    """SwitchEvent.capacity for a target chosen because it is at risk."""
    return {
        "reason": "at-risk",
        "usable7dPct": round(c.usable7, 1),
        "expiring7dPct": round(c.expiring7, 1),
        "slackWindows": round(c.slack, 2),
    }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class TickOutcome(enum.Enum):
    """Outcome of one evaluation tick; values double as --once exit codes."""

    SWITCHED = 0
    ERROR = 1
    NO_ACTION = 2
    BLOCKED = 3  # wanted to switch but no viable target / all exhausted


# Quarantine state persisted fingerprints from a local refresh-token-only
# helper; oauth.credential_fingerprint is identical for refresh-token creds.
# Setup-token quarantines stored None where the shared helper now yields a
# full-content hash — those release once on first recheck and re-quarantine on
# the next dead freshen (one harmless extra cycle, migration only).
_refresh_fingerprint = oauth.credential_fingerprint


def _window_pcts(
    usage: dict | None, models: tuple[str, ...] = ()
) -> dict[str, float]:
    """Ordered window label → pct: "5h", "7d", then configured scoped names.

    Deliberately restricted to the windows the *decision* reads (same
    ``models`` filter): showing an unconfigured scoped window at 100% next
    to a switch onto that account would look like a bug, when the engine
    correctly ignored it. Full per-model usage lives in ``cswap list``.
    """
    return {
        name: pct for name, pct, _ in oauth.relevant_windows(usage, models)
    }


# Reset math moved to poll_policy with the cadence numbers; aliased for the
# engine's sleep scheduling and the test suite.
_limiting_reset_ts = poll_policy.limiting_reset_ts
_earliest_future_reset_ts = poll_policy.earliest_future_reset_ts
_parse_reset_ts = poll_policy.parse_reset_ts


def _seven_day_reset_ts(usage: dict | str | None, now: float) -> float | None:
    """Epoch of an account's 7-day (weekly) window reset, or None if unknown
    or already past.

    The consume-first strategy ranks by this — the weekly window is the
    perishable quota (the 5-hour one recycles too fast to be worth planning
    around). A stale snapshot can carry a ``resets_at`` that has since
    elapsed; treated as a real instant it would sort the *just-rolled-over*
    account (the least perishable quota of all) as "soonest", so past ==
    unknown. Plain ``ts <= now``: RESET_SLACK_S is poll-scheduling lag
    tolerance, not ranking input — padding here would turn a genuinely
    imminent reset into a false reset-unknown hold.
    """
    if isinstance(usage, dict):
        window = usage.get("seven_day")
        if isinstance(window, dict):
            ts = _parse_reset_ts(window.get("resets_at"))
            if ts is not None and ts > now:
                return ts
    return None


def _binding_recovery_ts(
    usage: dict | str | None,
    models: Sequence[str],
    now: float,
    *,
    threshold: float | None = None,
    weekly_threshold: float | None = None,
    scale: float | None = None,
) -> float:
    """When this account's *binding* window comes back, as a sort key.

    The binding window is the one holding the account back — the window with
    the least headroom against its own switch line (``lines.binding_window``),
    which with one line is simply the highest utilization among the windows
    that gate it (the same set ``account_headroom`` measures, so ranking and
    headroom can never disagree about which window matters). Its reset is the
    moment the account becomes useful again. With a weekly line both lines
    are required; without one the threshold cannot change the answer.

    Not the weekly window: with every account in the 90s the thing that
    decides where to go is which 5-hour window rolls over first, and that is
    routinely minutes away while the weekly one is days away.

    Returns ``inf`` when unknown or already past, so such accounts sort last
    rather than masquerading as "back immediately" — a stale ``resets_at``
    would otherwise rank a snapshot nobody has refreshed above a measured,
    genuinely imminent one.
    """
    # Pick the BINDING window first, then ask for its reset. Filtering on the
    # reset before the max lets a lower window win whenever the binding one's
    # reset is unknown or past — measured: 7d at 95% with no resets_at and 5h
    # at 40% resetting in an hour returned "back in an hour", which is the
    # opposite of what binds. An account whose binding window has no usable
    # reset is one we cannot schedule around, and inf sorts it last.
    windows = list(oauth.relevant_windows(usage, models))
    if not windows:
        return float("inf")
    if weekly_threshold is None:
        _label, _pct, resets_at = max(windows, key=lambda w: w[1])
    else:
        if threshold is None:
            raise ValueError("threshold is required alongside weekly_threshold")
        resets_at = binding_window(
            windows, threshold, weekly_threshold, scale=scale
        ).resets_at
    ts = _parse_reset_ts(resets_at)
    return ts if ts is not None and ts > now else float("inf")


def escape_candidate(
    candidates: Sequence[str],
    statuses: Mapping[str, AccountPolicyStatus],
    headroom: Mapping[str, float | None],
    *,
    sort_key: Callable[[str], tuple] | None = None,
) -> tuple[str | None, int | None, list[list[str]]]:
    """Where an escape (policy-limit, at-limit, failover) would land now.

    The engine's own pieces with an escape's settings: ``candidate_tiers``
    with every tier (reserve included), then, group by group, an account
    with room to work first (``escape_room_tier``), then the strategy's key
    (``sort_key``: consume-first's soonest weekly reset; default the most
    headroom). h > 0, unknown skipped; ties keep sequence order — escapes
    skip the hysteresis and no-return gates. Read-only: ``cswap policy
    list`` reports it as ``nextCandidate``. Returns ``(number, tier index,
    tiers)``; number is None when nothing qualifies.
    """
    def key(n: str) -> tuple:
        h = headroom[n]
        return (
            escape_room_tier(h),
            *(sort_key(n) if sort_key is not None else (-h,)),
        )

    tiers = candidate_tiers(candidates, statuses, include_reserve=True)
    for index, tier in enumerate(tiers):
        usable = [
            n for n in tier
            if (h := headroom.get(n)) is not None and h > 0
        ]
        if usable:
            return min(usable, key=key), index, tiers
    return None, None, tiers


# autoswitch_state.json: the reserve ``latest-reset`` chose last, by stable
# identity, so its hysteresis holds across ticks and processes.
RESERVE_STATE_KEY = "latestResetReserve"


def _stored_reserve(state: Mapping) -> Identity | None:
    entry = state.get(RESERVE_STATE_KEY)
    if not isinstance(entry, dict) or not isinstance(entry.get("email"), str):
        return None
    org = entry.get("organizationUuid")
    return (entry["email"], org if isinstance(org, str) else "")


def effective_policy_table(
    reserve_mode: str,
    table: PolicyTable,
    accounts: Sequence[tuple],
    state: Mapping,
    now: float,
) -> tuple[PolicyTable, Identity | None]:
    """The policy table every reserve decision reads, plus the reserve
    ``latest-reset`` picked (None in ``manual`` mode or when no account
    qualifies).

    ``manual`` returns ``table`` as stored. ``latest-reset`` marks exactly
    one account as the reserve (``latest_reset_reserve``; ``accounts`` as it
    documents), starting from the one remembered in ``state``. Shared by the
    engine and ``cswap policy list`` so both name the same reserve; only the
    engine writes the pick back (``RESERVE_STATE_KEY``)."""
    if reserve_mode != "latest-reset":
        return table, None
    reserve = latest_reset_reserve(table, accounts, _stored_reserve(state), now)
    return with_single_reserve(table, reserve), reserve


class ThresholdMap(dict):
    """Effective switch threshold per account number — total by construction.

    Every account with a per-account override maps to that override; every
    other account, including one that is not in the fleet at all, reads the
    global ``autoswitch.threshold``. Totality lives here rather than at each
    of the ten call sites: they subscript directly (``thresholds[num]``), and
    a ``.get(num, default)`` convention would be one forgotten default away
    from a ``KeyError`` mid-tick, in a code path that runs unattended.
    """

    def __init__(self, overrides: Mapping[str, float], default: float) -> None:
        super().__init__(overrides)
        self.default = default

    def __missing__(self, key: str) -> float:
        return self.default


def _every_account_above_threshold(
    candidates: Sequence[str],
    over: dict[str, bool | None],
    active_over: bool | None,
) -> bool:
    """Whether the active account AND every measured candidate are at or over
    their own switch lines — the state where "land somewhere healthy" has no
    answer.

    Requires the active account's own verdict to be known (``None`` = no
    readable window): without it we do not know we are in this state, and
    guessing here would relax the landing rule on an ordinary tick. An
    unmeasured candidate does not block the verdict (it may be healthy, but it
    cannot be *chosen* either — the caller skips unreadable rows) as long as
    at least one candidate was measured. Reads the same per-window verdict as
    the trigger and the landing gate, so the three cannot disagree about what
    "above the threshold" means.
    """
    if not active_over:
        return False
    # Each flag is that account's verdict against ITS OWN lines, so a fleet is
    # only "all above" when no account has room under the rule it is actually
    # governed by. One account with a higher line still sitting under it is a
    # real landing spot, and the all-above regime must not swallow it.
    measured = [over.get(n) for n in candidates if over.get(n) is not None]
    if not measured:
        return False
    return all(measured)


def _ref(number: str, email: str) -> dict:
    return {"number": int(number), "email": email}


def _headroom_by_account(
    usage: dict[str, dict | str | None], models: tuple[str, ...]
) -> dict[str, float | None]:
    """Per-account headroom derived from decision values."""
    return {
        num: oauth.account_headroom(
            value if isinstance(value, dict) else None, models
        )
        for num, value in usage.items()
    }


@dataclass(frozen=True)
class _IdleTerms:
    """A move that may wait for idle chats, and what ends the wait: the
    window and max line (``force_at``), or SCHEDULE_WAIT_MAX_S (``timed``).
    ``entry``: the account's usage row when its next poll is too late for the
    max line and has to come sooner, else None."""

    account: str
    trigger: str
    force_at: dict | None
    timed: bool
    entry: object = None


class AutoSwitchEngine:
    """Threshold-policy auto-switcher over a :class:`ClaudeAccountSwitcher`.

    ``on_event`` receives every :class:`AutoSwitchEvent`; exceptions it raises
    are not caught (a broken frontend should fail loudly in tests). ``clock``
    is wall time (persisted cooldown timestamps must survive processes).
    """

    def __init__(
        self,
        switcher: ClaudeAccountSwitcher,
        settings: AutoSwitchSettings,
        on_event: Callable[[AutoSwitchEvent], None],
        *,
        dry_run: bool = False,
        state_path: Path | None = None,
        clock: Callable[[], float] = time.time,
        settings_loader: Callable[[], AutoSwitchSettings] | None = None,
    ):
        self.switcher = switcher
        self.settings = settings
        # When given, the engine re-reads the autoswitch settings at the start
        # of a tick whenever settings.json's mtime changed, so `cswap config
        # set autoswitch.*` reaches a running loop like `cswap policy set`
        # does. The loader re-applies the host's own overrides (CLI flags);
        # hosts with session overrides (the TUI) leave it unset.
        self._settings_loader = settings_loader
        self._settings_mtime = self._read_settings_mtime()
        # Model(s) whose per-model weekly limit also binds the switch decision
        # (empty = account-wide 5h/7d only). ``settings.model`` is a comma-
        # separated list ("Fable", "Opus,Sonnet", "all"); parse once here and
        # pass everywhere usage windows are read — decisions, cadence, and
        # reset scheduling must all see the same axes.
        self._models = parse_model_names(settings.model)
        # account → its last seen 7d reset, so poll cadence can follow a
        # daily7d pace before this tick's usage is read.
        self._seven_day_resets: dict[str, float] = {}
        # Poll plans written by the collector must key on the same lines/
        # models the engine decides with (CLI overrides included), not on
        # whatever the settings file happens to say.
        # The fleet MINIMUM, not the global: poll_policy's urgent mode fires
        # at `new_pct >= threshold - 15`, so the lowest line in the fleet is
        # the one that decides when collection must already be tight. Taking
        # the minimum can only make collection earlier, never lazier — the
        # safe direction when accounts disagree about where their line is.
        switcher.set_poll_policy_inputs(
            self._min_effective_threshold(), settings.weekly_threshold, self._models
        )
        self.on_event = on_event
        self.dry_run = dry_run
        self.state_path = state_path or (switcher.backup_dir / STATE_FILENAME)
        self.clock = clock
        self._stop = threading.Event()
        # Cuts the current inter-tick sleep short (a session threshold change
        # from the TUI should show a fresh decision now, not next interval).
        self._wake = threading.Event()
        self._unhealthy_ticks = 0
        self._health_account: str | None = None
        # The active account this tick decided from (_perform rechecks it).
        self._tick_current: object = _UNSET
        # Both set per tick: a known-reset sleep target, and whether a BLOCKED
        # outcome is static enough (truly exhausted / no candidates) to wait
        # longer than the normal interval.
        self._sleep_until_ts: float | None = None
        self._blocked_wait_long = False
        # Idle-hold: when the active token expired while Claude Code owns it
        # (and is therefore idle), crawl instead of counting unhealthy ticks.
        # ``_idle_hold_since`` survives across ticks (elapsed-time cap);
        # ``_idle_hold_slow`` is per-tick like ``_blocked_wait_long``.
        self._idle_hold_since: float | None = None
        self._idle_hold_slow = False
        # One-shot typo guard for ``autoswitch.model``: resolved (and possibly
        # warned) on the first tick where every relevant account has readable
        # usage — adaptive polling legitimately leaves gaps before that.
        self._model_check_done = not self._models
        # account_limits.json warnings already reported (re-emitted only when
        # the set changes, so a bad hand edit doesn't spam every tick).
        self._policy_warnings_seen: tuple[str, ...] = ()
        # autoswitch_status.json: what this tick decided (filled from the
        # events it emits), and whether run_loop writes the file itself
        # (with the real next-tick time) instead of tick().
        self._started_at = clock()
        self._last_tick_at: float | None = None
        self._tick_record: dict = {}
        self._paused_until: float | str | None = None
        # The pause lets limit escapes through (autoswitch.pauseAtLimit).
        self._pause_at_limit = False
        # This tick's failover is for an account known to be at the wall
        # (``_kept_at_wall``), not for usage that is merely unreadable.
        self._failover_at_wall = False
        self._in_loop = False
        # Account records that disagree over the shared credential file
        # (switcher._config_split), checked once per real tick.
        self._config_split: dict | None = None
        # Realpaths of unused disagreeing records already named in the log
        # (once per process: a stale record is not news every switch).
        self._stale_records_noted: set[str] = set()
        # Window capacity: identity key → at-risk flag last reported. Only
        # dry-run reads it (it writes no state, so without it every tick
        # would re-announce the same flip); real ticks read the state file.
        self._risk_memory: dict[str, bool] = {}
        # Per tick: account → (policy entry, learned ratio state), so the
        # consume-first phase-2 refetch recomputes capacity on fresh usage.
        self._capacity_inputs: dict = {}
        # When this tick collected usage (set by `_collect_scheduled_usage`).
        self._collected_at: float = self._started_at
        # Burn-rate line: readings per (account, window), the active account
        # they were taken for, and the rates carried over a switch.
        self._burn_tracks: dict[tuple[str, str], bl.WindowTrack] = {}
        self._burn_active: str | None = None
        self._burn_carry: tuple[float, dict[str, float]] = (float("-inf"), {})
        self._burn_escape = False
        # This tick is the last one that can leave before the wall.
        self._burn_last_chance = False
        # The active account with only its own lines lowered (burn rate, not
        # a spread round), the points each window was raised by, and whether
        # this tick's departure crossed such a line (a manual hold yields).
        self._line_value: dict | str | None = None
        self._line_margins: dict[str, float] = {}
        # A burn escape on the active account's own rate, not one carried
        # over a switch (only that one counts as crossing the line).
        self._own_burn_escape = False
        self._line_crossed = False
        self._line_crossed_note: dict | None = None
        # Whether this tick's collection already refetched every candidate.
        self._collect_escalated = False
        self._line_info: dict = {}
        self._burn_loaded = False
        # When the burn-rate line last brought a poll forward (trailing hour).
        self._burn_urgent_at: list[float] = []
        # Waiting for idle chats: the terms of this tick's move (None: go
        # now), whether the tick met a busy chat, and the waits going on
        # ({account, trigger, since, seen}; kept in the state file too):
        # "waitingIdle", the move held back, and "waitingSchedule", how long a
        # schedule has been waiting, whatever the trigger of a single tick.
        self._idle_terms: _IdleTerms | None = None
        self._idle_waited = False
        self._idle_waits: dict[str, dict] = {}
        # Claude Code's account check (the variable in its settings file):
        # since when this engine has seen it off without interruption, None
        # while it is on; looked: whether this process has read it yet.
        self._check_off_since: float | None = None
        self._check_looked = False
        # Whether a schedule asks for a move: yes now (due), and not
        # certainly over (open; None: this tick could not tell).
        self._schedule_due = False
        self._schedule_open: bool | None = None
        # The active account's burn per window: its own rate, the last one
        # known when readings are too far apart for a new one, and the rate
        # in use (its own or carried over).
        self._own_rates: dict[str, float] = {}
        # The active account while it is kept at its max line because its
        # weekly quota expires (see _apply_dynamic_lines), else None.
        self._kept_expiring: str | None = None
        self._used_rates: dict[str, float | None] = {}
        # The last poll brought forward: (account, its reading's time, when).
        self._poll_moved: tuple[str, float | None, float] | None = None

    # -- state file ---------------------------------------------------------

    def _state_lock(self) -> FileLock:
        return FileLock(self.state_path.parent / ".autoswitch_state.lock")

    def _read_state(self) -> dict:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _mutate_state(self, mutator: Callable[[dict], None]) -> dict:
        """Read-modify-write the state file under its lock; returns new state.

        The lock prevents two concurrent engines (loop + cron ``--once``) from
        overwriting each other's quarantine/cooldown updates. Never called
        while any other lock is held.
        """
        with self._state_lock():
            state = self._read_state()
            state["schemaVersion"] = STATE_SCHEMA_VERSION
            mutator(state)
            atomic_write_json(self.state_path, state)
            return state

    # -- quarantine -----------------------------------------------------------

    def _quarantine(self, number: str, email: str, reason: str) -> None:
        creds = self.switcher.read_account_credentials(number, email)
        fingerprint = _refresh_fingerprint(creds) if creds else None

        record = self._slot_record(number)

        def add(state: dict) -> None:
            entry = {
                "email": email,
                "reason": reason,
                "at": _now_iso(),
                "refreshTokenFingerprint": fingerprint,
            }
            if record is not None:
                # What a re-add rewrites: an identity-conflict is released
                # when this changes, not when the login merely rotates.
                entry["slotRecord"] = record
            state.setdefault("quarantine", {})[number] = entry

        self._mutate_state(add)
        self._emit(QuarantineEvent(number=number, email=email, reason=reason))

    def _release_recovered_quarantines(self, state: dict) -> dict:
        """Drop quarantine entries whose credential was replaced since.

        A changed refresh-token fingerprint (or a removed/re-added slot) means
        the user re-logged in and re-captured the account — the dead lineage
        is gone, so it re-enters rotation.

        Not for an identity-conflict: an ordinary refresh of the idle slot
        changes the fingerprint too, and the login still belongs to the
        other account. That one is released when the slot's record was
        rewritten (a re-add: uuid, org or the time it was added), or when the
        token endpoint names the slot's own account (``_slot_identity``).
        Anything else keeps it, and the check runs once per new login.
        """
        quarantine = state.get("quarantine")
        if not isinstance(quarantine, dict) or not quarantine:
            return state
        to_release: list[tuple[str, str, str]] = []
        rechecked: dict[str, str | None] = {}
        for number, entry in quarantine.items():
            if not isinstance(entry, dict):
                continue
            email_now = self.switcher.account_email(number)
            if not email_now or email_now != entry.get("email"):
                to_release.append(
                    (number, entry.get("email", ""), "account-replaced")
                )
                continue
            creds = self.switcher.read_account_credentials(number, email_now)
            fingerprint = _refresh_fingerprint(creds) if creds else None
            if fingerprint == entry.get("refreshTokenFingerprint"):
                continue
            if entry.get("reason") != "identity-conflict":
                to_release.append((number, email_now, "credentials-replaced"))
                continue
            stored = entry.get("slotRecord")
            record = self._slot_record(number)
            if isinstance(stored, dict) and record is not None and record != stored:
                to_release.append((number, email_now, "account-readded"))
                continue
            verdict = self._slot_identity(number, email_now, creds)
            if verdict == "match":
                to_release.append((number, email_now, "identity-verified"))
                continue
            # Still the other account, or not provable: keep it, and wait for
            # the next new login before asking again.
            creds = self.switcher.read_account_credentials(number, email_now)
            rechecked[number] = _refresh_fingerprint(creds) if creds else None
        if not to_release and not rechecked:
            return state

        def drop(s: dict) -> None:
            q = s.get("quarantine")
            if isinstance(q, dict):
                for number, _, _ in to_release:
                    q.pop(number, None)
                for number, fp in rechecked.items():
                    if isinstance(q.get(number), dict):
                        q[number]["refreshTokenFingerprint"] = fp

        state = self._mutate_state(drop)
        for number, email, reason in to_release:
            self._emit(UnquarantineEvent(number=number, email=email, reason=reason))
        return state

    def _slot_record(self, number: str) -> dict | None:
        """The parts of a slot's record a re-add rewrites (uuid, org, when it
        was added); None when sequence.json cannot be read."""
        try:
            data = json.loads(
                self.switcher.sequence_file.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return None
        accounts = data.get("accounts") if isinstance(data, dict) else None
        acct = accounts.get(str(number)) if isinstance(accounts, dict) else None
        if not isinstance(acct, dict):
            return None
        return {
            key: acct.get(key) or ""
            for key in ("uuid", "organizationUuid", "added")
        }

    def _slot_identity(self, number: str, email: str, creds: str | None) -> str:
        """Who a quarantined slot's stored login is, asked of the token
        endpoint through the consume gate (the identity it returns with a
        refresh): ``"match"`` only when it names the slot's own account uuid
        (and no other org); ``"conflict"`` when it names another;
        ``"unknown"`` when the check cannot run or the answer carries no
        identity. Nothing is written to the slot's record."""
        if not creds or self.switcher.account_kind_for(number) == "api_key":
            return "unknown"
        if self.switcher.live_session_pids_for(number, email):
            return "unknown"  # a `cswap run` session owns this login
        outcome = self.switcher.consume_backup_grant(number, email, creds)
        if outcome.error is not None or not outcome.credentials:
            return "unknown"
        ta = outcome.token_account
        ta_uuid = ta.get("uuid") if isinstance(ta, dict) else None
        if not isinstance(ta_uuid, str) or not ta_uuid.strip():
            return "unknown"
        slot = self.switcher.account_identity(number)
        ta_org = ta.get("organizationUuid")
        if isinstance(ta_org, str) and ta_org and slot["organizationUuid"] and (
            ta_org != slot["organizationUuid"]
        ):
            return "conflict"
        if not slot["uuid"]:
            return "unknown"
        return "match" if slot["uuid"] == ta_uuid.strip() else "conflict"

    # -- freshening -----------------------------------------------------------

    def _freshen_target(self, number: str, email: str) -> str:
        """Ensure a candidate's stored token outlives Claude Code's 5-min
        refresh buffer before it gets activated.

        Returns ``"ok"``, ``"invalid_grant"`` (dead lineage — quarantine),
        ``"identity-conflict"`` (alive but authenticates as a different
        account — quarantine, do not activate), ``"transient"`` (network
        trouble — try again next tick), ``"skip-live-session"`` or
        ``"skip-live-login"`` (the live login already holds this slot's
        grant). Only ever touches the slot's *backup* store; the active
        credential belongs to Claude Code.
        """
        if self.switcher.account_kind_for(number) == "api_key":
            return "ok"  # API keys don't expire/refresh
        if self.switcher.live_session_pids_for(number, email):
            # A live `cswap run` session owns this account's token in its own
            # profile. Auto-activating it as the default login too would put
            # one rotating refresh token in two config dirs (the stale-copy
            # failure class) with nobody reading the warning — and its quota
            # is already being consumed by that session anyway. Manual
            # switch_to keeps its warn-and-proceed behavior; auto skips.
            return "skip-live-session"
        creds = self.switcher.read_account_credentials(number, email)
        if not creds:
            return "transient"
        data = oauth.extract_oauth_data(creds)
        if not data:
            return "invalid_grant"
        expires_at = data.get("expiresAt")
        now_ms = self.clock() * 1000
        near_expiry = (
            isinstance(expires_at, (int, float))
            and now_ms + FRESHEN_BUFFER_MS >= expires_at
        )
        if not near_expiry:
            return "ok"
        # The consume gate serializes every backup-rt POST (the recovery
        # branch in `_fetch_active_usage` is a second call site, under the
        # same per-slot consume lock):
        # it re-reads under the slot lock (our snapshot may be superseded),
        # consults the session profile for a newer generation, and persists
        # via fingerprint CAS — so a freshen racing the collector (or a
        # sibling surface) can no longer double-consume one grant.
        outcome = self.switcher.consume_backup_grant(number, email, creds)
        if outcome.error is None and outcome.credentials:
            # The gate already persisted the successor (or adopted a racing
            # writer's newer lineage) under its own lock.
            if self._note_token_identity(number, outcome.token_account):
                # The slot's stored credential authenticates as a *different*
                # account — activating it would put the user on the wrong
                # account with every gauge reading normal. Not a viable
                # target; the caller quarantines it (released automatically
                # once the credential is replaced by a re-add).
                return "identity-conflict"
            return "ok"
        if outcome.error in ("invalid_grant", "no_refresh_token"):
            return "invalid_grant"
        if outcome.error == "live-login":
            # The live login already holds this slot's grant, so the gate
            # left it to Claude Code. Not network trouble and not a dead
            # token: pass over the candidate for this tick.
            return "skip-live-login"
        if outcome.error in _SYSTEMIC_STATUSES:
            # Deterministic conditions, not network trouble: every candidate
            # refuses identically and keeps refusing until something outside
            # this process changes — the shell for store-unmirrored (an
            # inherited CLAUDE_SECURESTORAGE_CONFIG_DIR), our OAuth client
            # registration for invalid_client. Reported distinctly so the tick
            # error names the real cause instead of "(network?)", which would
            # send the user to check a connection that is fine.
            return outcome.error
        return "transient"

    def _note_token_identity(
        self, number: str, token_account: dict | None
    ) -> bool:
        """Use the token endpoint's free identity to verify/backfill a slot.

        The refresh grant just ran against the slot's own stored credential,
        so ``token_account`` (when the server includes it) names who that
        credential really is. Returns True on a *conflict*: the credential
        authenticates under a different organization than the slot records
        (org compared first, whenever both sides record one), or as a
        different account uuid. An empty slot uuid (blank-uuid records from
        older versions, add-token placeholders) is backfilled — but only
        when no org conflict exists: a wrong-org credential is evidence the
        slot holds the wrong account, and backfilling *its* uuid would
        poison the slot's identity record (backfill never rewrites a
        non-empty uuid, so that corruption would be sticky).

        ``_parse_token_account`` already enforces a strict boundary, but this
        identity is opportunistic — re-check types here so malformed data can
        never break the freshen that carried it (the successor credential is
        already persisted by the time this runs).
        """
        if not isinstance(token_account, dict):
            return False
        ta_uuid = token_account.get("uuid")
        if not isinstance(ta_uuid, str) or not ta_uuid.strip():
            return False
        ta_uuid = ta_uuid.strip()
        slot_identity = self.switcher.account_identity(number)
        ta_org = token_account.get("organizationUuid")
        slot_org = slot_identity.get("organizationUuid") or ""
        if isinstance(ta_org, str) and ta_org and slot_org and ta_org != slot_org:
            return True
        if not slot_identity.get("uuid"):
            try:
                self.switcher.backfill_account_uuid(number, ta_uuid)
            except Exception as e:  # never let bookkeeping break a freshen
                _logger.debug("uuid backfill failed for account %s: %r", number, e)
            return False
        return slot_identity["uuid"] != ta_uuid

    # -- settings reload (settings.json) --------------------------------------

    def _read_settings_mtime(self) -> float | None:
        try:
            return settings_path(self.switcher.backup_dir).stat().st_mtime
        except OSError:
            return None

    def _maybe_reload_settings(self) -> None:
        """Swap in freshly loaded settings when settings.json changed since
        the last look. Runs before the tick snapshots ``self.settings``, so a
        tick never mixes old and new values. Never raises: a failed load
        keeps the settings in use."""
        if self._settings_loader is None:
            return
        mtime = self._read_settings_mtime()
        if mtime == self._settings_mtime:
            return
        self._settings_mtime = mtime
        if not self._settings_file_ok():
            # load_settings would turn a half-written or hand-broken file
            # into all defaults; keep the values in use until it parses.
            _logger.warning("settings.json is not valid JSON; keeping current")
            self._emit(
                ConfigWarningEvent(
                    message="settings.json could not be parsed; keeping the "
                    "settings in use until it is fixed"
                )
            )
            return
        try:
            new = self._settings_loader()
        except Exception as e:
            _logger.warning("settings reload failed; keeping current: %r", e)
            return
        if new == self.settings:
            return
        if new.model != self.settings.model:
            self._models = parse_model_names(new.model)
            self._model_check_done = not self._models
        self.settings = new
        self._emit(SettingsReloadedEvent(settings=new))

    def _settings_file_ok(self) -> bool:
        """settings.json is absent or a JSON object (a malformed file would
        load as all defaults)."""
        try:
            raw = json.loads(
                settings_path(self.switcher.backup_dir).read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            return True
        except (OSError, ValueError):
            return False
        return isinstance(raw, dict)

    # -- personal policy (account_limits.json) --------------------------------

    def _load_policy(self) -> PolicyTable:
        """Re-read the policy file every tick so ``cswap policy set`` reaches a
        running loop. Never raises (a bad file loads as empty + warnings)."""
        table = load_policies(self.switcher.backup_dir)
        if table.warnings and table.warnings != self._policy_warnings_seen:
            for msg in table.warnings:
                self._emit(ConfigWarningEvent(message=f"account_limits.json: {msg}"))
        self._policy_warnings_seen = table.warnings
        return table

    def _policy_statuses(
        self,
        table: PolicyTable,
        nums: Sequence[str],
        usage: dict[str, dict | str | None],
        thresholds: Mapping[str, float] | float,
    ) -> dict[str, AccountPolicyStatus]:
        """Policy verdict per account, matched on the stable (email, org)
        identity so alias renames and slot renumbering never lose a policy.

        Limits the policy leaves unset fall back to the account's own switch
        line (``thresholds[num]``: its ``cswap threshold`` override, else
        ``autoswitch.threshold``) for 5h, and to ``autoswitch.weeklyThreshold``
        (else that same line) for 7d and per-model windows — the lines the
        engine itself uses for an account without a policy."""
        statuses: dict[str, AccountPolicyStatus] = {}
        for num in nums:
            ident = self.switcher.account_identity(num)
            reset = _seven_day_reset_ts(usage.get(num), self.clock())
            if reset is not None:
                self._seven_day_resets[num] = reset
            line = (
                thresholds[num] if isinstance(thresholds, Mapping) else thresholds
            )
            statuses[num] = evaluate_account_policy(
                table.get(ident["email"], ident["organizationUuid"]),
                usage.get(num),
                line,
                self._models,
                now=self.clock(),
                weekly_threshold=self.settings.weekly_threshold,
            )
        return statuses

    def _apply_reserve_mode(
        self,
        settings: AutoSwitchSettings,
        table: PolicyTable,
        entries: Mapping,
        quarantined: set[str],
        state: dict,
    ) -> PolicyTable:
        """``effective_policy_table`` for this tick. A changed
        ``latest-reset`` pick is remembered in the state file (its hysteresis
        then holds across processes) and announced; dry-run writes nothing.

        Ranked on each account's last reading (``last_good``, up to
        ``RESERVE_MAX_AGE_S`` old), not the decision value: a reset time
        stays true until it passes, and a candidate polled every few minutes
        would otherwise drop out of the ranking between polls."""
        if settings.reserve_mode != "latest-reset":
            return table
        accounts = []
        for num in self.switcher.switchable_account_numbers():
            if num in quarantined:
                continue
            ident = self.switcher.account_identity(num)
            entry = entries.get(num)
            accounts.append((
                num,
                (ident["email"], ident["organizationUuid"]),
                entry.last_good if entry is not None else None,
                entry.age_s if entry is not None else None,
            ))
        effective, reserve = effective_policy_table(
            settings.reserve_mode, table, accounts, state, self.clock()
        )
        if reserve != _stored_reserve(state) and not self.dry_run:

            def remember(s: dict) -> None:
                if reserve is None:
                    s.pop(RESERVE_STATE_KEY, None)
                else:
                    s[RESERVE_STATE_KEY] = {
                        "email": reserve[0],
                        "organizationUuid": reserve[1],
                    }

            self._mutate_state(remember)
            num = next((a[0] for a in accounts if a[1] == reserve), None)
            self._emit(
                ReserveChangedEvent(
                    number=num,
                    name=self._account_label(num) if num is not None else None,
                )
            )
        return effective

    def _capacity_accounts(self, quarantined: set[str]) -> list[str]:
        """Accounts the window-capacity rule looks at: switchable, not
        quarantined, not API-key (those have no weekly window)."""
        return [
            n
            for n in self.switcher.switchable_account_numbers()
            if n not in quarantined
            and self.switcher.account_kind_for(n) != "api_key"
        ]

    def _update_window_capacity(
        self,
        entries: Mapping,
        usage: dict[str, dict | str | None],
        policy: PolicyTable,
        thresholds: Mapping[str, float],
        settings: AutoSwitchSettings,
        state: dict,
        quarantined: set[str],
        now: float,
    ) -> dict[str, AccountCapacity]:
        """Learn each account's weekly-per-5h ratio from its latest reading,
        compute its window capacity and at-risk flag, persist both, and
        announce flips. Runs every tick whatever the strategy or pause (the
        status views read it); only consume-first ranking uses the result.

        Learning reads the measurement itself (``last_good`` and when it was
        fetched), not the decision value, so a slightly older reading still
        counts; readings are account-wide, so every computer's work is in
        them, and adopted readings (import-usage, the setup-token status
        line) carry their own fetch time. No new requests: only entries this
        tick already collected. Capacity uses the decision values ranking
        uses. Dry-run writes nothing. ``now``: the tick's collection time
        (no extra clock read)."""
        cap_map: dict[str, AccountCapacity] = {}
        inputs: dict = {}
        learned: dict[str, tuple[str, str, str, wcap.Reading]] = {}
        flips: list[tuple[str, str, AccountCapacity]] = []
        changed = False
        for num in self._capacity_accounts(quarantined):
            ident = self.switcher.account_identity(num)
            email, org = ident["email"], ident["organizationUuid"] or ""
            key = policy_key(email, org)
            st, was = wcap.load_entry(state, key)
            if self.dry_run:
                was = self._risk_memory.get(key, was)
            entry = entries.get(num)
            reading = (
                wcap.reading_from(entry.last_good, entry.fetched_at)
                if entry is not None and entry.sentinel is None
                else None
            )
            st2 = wcap.learn(st, reading) if reading is not None else st
            if st2 is not st:
                learned[num] = (key, email, org, reading)
                changed = True
            entry_policy = policy.get(email, org)
            prior = self._plan_ratio(num, email)
            ac = wcap.account_capacity(
                entry_policy,
                usage.get(num),
                thresholds[num],
                self._models,
                now,
                settings.weekly_threshold,
                st2,
                was,
                prior,
            )
            inputs[num] = (entry_policy, st2, prior)
            cap_map[num] = ac
            if ac.at_risk != bool(was) and (was is not None or ac.at_risk):
                flips.append((num, key, ac))
                changed = True
        self._capacity_inputs = inputs
        if changed and not self.dry_run:
            idents = {
                num: (key, email, org)
                for num, (key, email, org, _) in learned.items()
            }
            for num, key, _ac in flips:
                if num not in idents:
                    ident = self.switcher.account_identity(num)
                    idents[num] = (
                        key, ident["email"], ident["organizationUuid"] or ""
                    )

            def persist(s: dict) -> None:
                # Re-learn from what is stored NOW: a concurrent loop or a
                # cron --once may have counted this reading already, and
                # learn() ignores a reading no newer than the stored one.
                for num, (key, email, org) in idents.items():
                    stored, _ = wcap.load_entry(s, key)
                    if num in learned:
                        stored = wcap.learn(stored, learned[num][3])
                    wcap.store_entry(
                        s, key, email, org, stored, cap_map[num].at_risk, now
                    )
                wcap.prune(s, now)

            self._mutate_state(persist)
        for num, key, ac in flips:
            self._risk_memory[key] = ac.at_risk
            c = ac.capacity
            self._emit(
                CapacityRiskEvent(
                    number=num,
                    name=self._account_label(num),
                    at_risk=ac.at_risk,
                    remaining7=c.remaining7 if c else 0.0,
                    usable7=c.usable7 if c else 0.0,
                    expiring7=c.expiring7 if c else 0.0,
                    slack=c.slack if c else 0.0,
                    resets_at7=c.resets_at7 if c else 0.0,
                    hours_to_reset=(
                        max(0.0, (c.resets_at7 - now) / 3600.0) if c else 0.0
                    ),
                )
            )
        return cap_map

    def _plan_ratio(self, num: str, email: str) -> float:
        """The account's starting ratio from its saved oauthAccount (plan
        fields only; never credentials)."""
        return plan_ratio(self.switcher, num, email)

    def _capacity_snapshot(
        self,
        usage: dict[str, dict | str | None],
        thresholds: Mapping[str, float],
        settings: AutoSwitchSettings,
        flags: Mapping[str, bool],
        now: float,
    ) -> dict[str, AccountCapacity]:
        """Capacity on a fresh usage snapshot (the consume-first phase-2
        refetch): the ratios and flags this tick already holds, no learning,
        no state, no events."""
        return {
            num: wcap.account_capacity(
                entry_policy,
                usage.get(num),
                thresholds[num],
                self._models,
                now,
                settings.weekly_threshold,
                st,
                flags.get(num),
                prior,
            )
            for num, (entry_policy, st, prior) in self._capacity_inputs.items()
        }

    def _account_label(self, num: str) -> str:
        """``#N``, plus the alias when one is set and is not itself an email:
        human event lines end up in the journal, which must not carry
        emails."""
        try:
            alias = next(
                (a for n, a, _ in self.switcher.list_aliases() if n == num), ""
            )
        except Exception:  # display only; never fail a tick over a label
            alias = ""
        return f"#{num} ({alias})" if alias and "@" not in alias else f"#{num}"

    def _policy_hold(self, trigger: str) -> TickOutcome:
        """A voluntary policy move found no target: staying is correct."""
        if trigger == "schedule":
            self._emit(
                NoSwitchEvent(
                    reason="scheduled-account-unavailable",
                    detail="an account's time window is open but it cannot be "
                    "switched to this tick",
                )
            )
        else:
            self._emit(
                NoSwitchEvent(
                    reason="reserve-hold",
                    detail="on a reserve account; no normal account "
                    "qualifies yet",
                )
            )
        return TickOutcome.NO_ACTION

    def _scheduled_account_ready(
        self,
        policy: PolicyTable,
        current: str,
        quarantined: set[str],
        usage: dict[str, dict | str | None],
        thresholds: Mapping[str, float] | float,
    ) -> bool:
        """Is some other account inside its own time window and usable now?"""
        return any(
            st.known and not st.blocked
            for st in self._scheduled_statuses(
                policy, current, quarantined, usage, thresholds
            )
        )

    def _scheduled_statuses(
        self,
        policy: PolicyTable,
        current: str,
        quarantined: set[str],
        usage: dict[str, dict | str | None],
        thresholds: Mapping[str, float] | float,
    ) -> list[AccountPolicyStatus]:
        """The other accounts inside their own time window, reserves aside."""
        others = [
            n
            for n in self.switcher.switchable_account_numbers()
            if n != current
            and n not in quarantined
            and self.switcher.account_kind_for(n) != "api_key"
        ]
        return [
            st
            for st in self._policy_statuses(policy, others, usage, thresholds).values()
            if st.scheduled_now and not st.reserve
        ]

    def _note_schedule(
        self,
        policy: PolicyTable | None,
        active: AccountPolicyStatus | None,
        current: str,
        quarantined: set[str],
        usage: dict[str, dict | str | None],
        real_usage: dict[str, dict | str | None],
        thresholds: ThresholdMap,
    ) -> None:
        """Set ``_schedule_due`` (a schedule asks for a move now) and
        ``_schedule_open``. The second is judged on the real readings, and an
        account in its time window that cannot be read still counts: neither
        a failed read nor a moving burn rate ends the wait of a schedule."""
        self._schedule_due = self._schedule_open = False
        if not policy:
            return
        if active is not None and active.off_schedule:
            self._schedule_due = self._schedule_open = True
        elif active is None or not active.scheduled_now:
            self._schedule_due = self._scheduled_account_ready(
                policy, current, quarantined, usage, thresholds
            )
            self._schedule_open = self._schedule_due or any(
                not st.blocked
                for st in self._scheduled_statuses(
                    policy, current, quarantined, real_usage, thresholds
                )
            )

    # -- tick -----------------------------------------------------------------

    def tick(self) -> TickOutcome:
        """Evaluate once: poll usage, maybe switch. Never raises.

        A real (non dry-run) engine then records the outcome in
        ``autoswitch_status.json``; inside ``run_loop`` that write waits for
        the next delay so the file carries the real next tick time."""
        self._tick_record = {}
        self._idle_terms = None
        self._idle_waited = False
        self._schedule_due = False
        self._schedule_open = None
        outcome = self._tick_guarded()
        self._end_idle_wait(outcome)
        self._last_tick_at = self.clock()
        if not self.dry_run:
            self._check_config_split()
        if not self._in_loop:
            self._write_status(outcome, next_tick_at=None)
        return outcome

    def _tick_guarded(self) -> TickOutcome:
        try:
            outcome = self._tick_inner()
            terms = self._idle_terms
            if self._idle_waited and terms is not None and terms.entry is not None:
                now = self.clock()
                self._bring_poll_forward(terms.account, terms.entry, now)
                self._save_burn_state(now)
            self._persist_health_counters(self._health_account)
            return outcome
        except ClaudeSwitchError as e:
            self._emit(ErrorEvent(message=str(e), transient=True))
            return TickOutcome.ERROR
        except Exception as e:  # pragma: no cover - safety net
            self._emit(
                ErrorEvent(message=f"{type(e).__name__}: {e}", transient=True)
            )
            return TickOutcome.ERROR

    def _resolve_thresholds(
        self, settings: AutoSwitchSettings | None = None
    ) -> ThresholdMap:
        """The effective threshold for every account, resolved once per tick.

        Resolution is ``policy(n).threshold if set else settings.threshold``.
        The result is passed DOWN as a parameter rather than looked up where
        it is needed: ``_rank_candidates`` is documented pure and runs twice
        per tick under the consume-first two-phase commit, so a store read
        inside it could decide phase 1 and phase 2 on different lines.

        The ``settings`` argument exists so a tick resolves against the same
        snapshot it gates with, even if ``apply_threshold()`` lands mid-tick.
        """
        effective = settings or self.settings
        return ThresholdMap(
            {
                num: policy.threshold
                for num, policy in self.switcher.account_policies().items()
                if policy.threshold is not None
            },
            effective.threshold,
        )

    def _min_effective_threshold(
        self, thresholds: ThresholdMap | None = None
    ) -> float:
        """The lowest effective threshold across switchable accounts.

        Used only for poll cadence (``set_poll_policy_inputs``), never for a
        switch decision — cadence is fleet-wide, so it has to be tight enough
        for whichever account crosses its own line first. With no overrides
        this is exactly ``settings.threshold``.

        ``thresholds`` lets a tick reuse the map it already resolved, so the
        cadence it pins and the lines it gates on come from one store read of
        one snapshot. Callers outside a tick (construction, ``apply_threshold``)
        omit it and resolve their own.
        """
        thresholds = thresholds if thresholds is not None else self._resolve_thresholds()
        values = [
            thresholds[num]
            for num in self.switcher.switchable_account_numbers()
        ]
        return min(values) if values else self.settings.threshold

    def _personal_lines(
        self,
        policy: PolicyTable | None,
        num: str,
        thresholds: ThresholdMap,
        weekly_threshold: float | None,
    ) -> tuple[float, float | None]:
        """The (5h line, weekly line) pair that collection and poll cadence
        should watch for one account: its switch lines, replaced by its
        personal limits (account_limits.json) where it has a policy.

        Used only for WHEN to poll, never for a switch decision. A policy
        account departs at its personal limit (``policy-limit``), which can
        sit far below the switch line, so cadence pinned to the switch line
        alone would go urgent only at ``line - 15`` and let a 30% limit
        overshoot for a whole active poll interval. A policy account always
        gets an explicit weekly line, even while ``weeklyThreshold`` is unset:
        folding max5h and max7d into one number would hold the 7d window to a
        low 5h-only limit (max5h 5 / max7d 98 would escalate collection and
        go urgent on every tick while 7d sits far below 98).
        """
        line = thresholds[num]
        entry = None
        if policy:
            ident = self.switcher.account_identity(num)
            entry = policy.get(ident["email"], ident["organizationUuid"])
        if entry is None:
            return line, weekly_threshold
        weekly = line if weekly_threshold is None else weekly_threshold
        five = entry.max_5h if entry.max_5h is not None else line
        seven = entry.max_7d if entry.max_7d is not None else weekly
        paced = paced_7d_limit(
            entry, self._seven_day_resets.get(num), self.clock()
        )
        if paced is not None:
            seven = paced[0]
        # Per-model windows never take max_7d: they keep the weekly line.
        week_lines = [seven, weekly] if self._models else [seven]
        return five, min(week_lines)

    # -- burn-rate line and spread rounds (burn_line.py) -------------------

    def _window_limits(
        self,
        num: str,
        policy: PolicyTable | None,
        thresholds: Mapping[str, float],
        settings: AutoSwitchSettings,
    ) -> tuple[float, float]:
        """An account's max lines: (5h, 7d) — its own max5h/max7d where it
        has them, else its switch line and the weekly line."""
        line = thresholds[num]
        five = line
        seven = settings.weekly_threshold if settings.weekly_threshold is not None else line
        if policy:
            ident = self.switcher.account_identity(num)
            entry = policy.get(ident["email"], ident["organizationUuid"])
            if entry is not None:
                if entry.max_5h is not None:
                    five = entry.max_5h
                if entry.max_7d is not None:
                    seven = entry.max_7d
        return five, seven

    def _read_burn_file(self) -> tuple[object, bl.BurnState | None]:
        """The burn file's document and state; (None, None) when unreadable."""
        try:
            doc = json.loads(
                (self.switcher.backup_dir / BURN_STATE_FILENAME).read_text(encoding="utf-8")
            )
            return doc, bl.state_from_json(doc)
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            return None, None

    def _load_burn_state(self, now: float) -> None:
        """Pick up the readings an earlier process kept (restart, ``--once``)."""
        self._burn_loaded = True
        _, state = self._read_burn_file()
        if state is None:
            return
        state = bl.drop_future(state, now)
        # What this process learned first (none on a normal start) wins.
        self._burn_tracks = {**state.tracks, **self._burn_tracks}
        if self._burn_active is None:
            self._burn_active = state.active
            self._burn_carry = state.carry
        self._burn_urgent_at = state.urgent_at

    def _save_burn_state(self, now: float) -> None:
        """Numbers only: slot numbers, times, percentages. Written on change.

        Merged with the file under a lock: a loop engine and a cron ``--once``
        can run side by side, and the hourly urgent-poll cap is about the
        token, so each must count the other's stamps."""
        if self.dry_run:
            return
        mine = bl.BurnState(
            self._burn_tracks, self._burn_active, self._burn_carry,
            self._burn_urgent_at,
        )
        try:
            with FileLock(self.switcher.backup_dir / ".autoswitch_burn.lock"):
                raw, disk = self._read_burn_file()
                merged = bl.merge_states(mine, disk, now)
                self._burn_tracks = merged.tracks
                self._burn_carry = merged.carry
                self._burn_urgent_at = merged.urgent_at
                doc = bl.state_to_json(merged)
                if doc != raw:
                    atomic_write_json(
                        self.switcher.backup_dir / BURN_STATE_FILENAME, doc
                    )
        except (OSError, LockError) as exc:
            _logger.debug("burn state not saved: %s", exc)

    def _apply_dynamic_lines(
        self,
        current: str,
        entries: Mapping,
        usage: dict[str, dict | str | None],
        policy: PolicyTable | None,
        thresholds: Mapping[str, float],
        settings: AutoSwitchSettings,
        risk_flags: Mapping[str, bool],
        quarantined: set[str],
        *,
        expiring: Mapping[str, bool] | None = None,
        learn: bool = True,
        now: float | None = None,
    ) -> dict[str, dict | str | None]:
        """Usage as the switch gates should judge it: each window raised by
        the points its line is lowered (burn rate on the active account,
        spread step on every non-exempt account). Never mutates ``usage``.

        Also records ``self._line_info`` (status, journal, events: numbers
        only) and ``self._burn_escape`` (the active account is projected to
        reach 100% before a newer reading: leaving may skip the cooldown).

        ``expiring``: accounts whose weekly quota is about to expire. The
        active one keeps its max line (burn_line.EXPIRING_FLOOR_PCT) and is
        read more often instead, until the wall comes before a later tick
        could get a switch through. Candidates carry the margin regardless:
        this is about staying, not about coming back.
        """
        # This tick's collection time: no extra clock read per tick.
        now = self._collected_at if now is None else now
        self._burn_escape = False
        self._own_burn_escape = False
        self._burn_last_chance = False
        self._line_crossed = False
        self._line_crossed_note = None
        if not self._burn_loaded:
            self._load_burn_state(now)
        if learn and current != self._burn_active:
            # The workload moves with the switch: carry its rates over. A hop
            # too quick for a rate of its own keeps what was carried here.
            prev = self._burn_active
            if prev is not None:
                carry_at, carried = self._burn_carry
                self._burn_carry = (
                    now,
                    {
                        **(carried if now - carry_at <= bl.CARRY_S else {}),
                        **{
                            key[1]: r
                            for key, track in self._burn_tracks.items()
                            if key[0] == prev
                            and (r := track.rate(now, carry_at)) is not None
                        },
                    },
                )
            self._burn_active = current
            self._own_rates = {}
            # A margin latched in an earlier stint here is not this workload's:
            # it would hold the line down past RELEASE_S on arrival.
            for key in ("five_hour", "seven_day"):
                track = self._burn_tracks.get((current, key))
                if track is not None:
                    track.margin, track.pending = 0.0, None

        def window(value: object, key: str) -> tuple[float, float | None] | None:
            w = value.get(key) if isinstance(value, dict) else None
            if not isinstance(w, dict) or not isinstance(w.get("pct"), (int, float)):
                return None
            return float(w["pct"]), _parse_reset_ts(w.get("resets_at"))

        entry = entries.get(current) if hasattr(entries, "get") else None
        fetched_at = getattr(entry, "fetched_at", None)
        rates: dict[str, float | None] = {}
        expiring = expiring or {}
        keeps = bool(expiring.get(current))
        age = max(0.0, now - (fetched_at if fetched_at is not None else now))
        # What the active account's lines are lowered by, and the margin of
        # the workload itself, which is what a candidate carries. They differ
        # only while the active account's weekly quota is about to expire.
        margins: dict[str, float] = {}
        work_margins: dict[str, float] = {}
        # The margins on the account's own rate only: what a manual hold
        # yields to. A rate carried from the account just left says nothing
        # yet about the one the user picked.
        own_margins: dict[str, float] = {}
        if learn and (keeps or isinstance(usage.get(current), dict)):
            # Outlives the weekly reset until the first reading after it.
            self._kept_expiring = current if keeps else None
        five_line, seven_line = self._window_limits(current, policy, thresholds, settings)
        limits = {"five_hour": five_line, "seven_day": seven_line}
        # How long until a newer reading: the planned poll interval, or the
        # spacing of recent readings when they come faster (status line).
        gap = poll_policy.MIN_INTERVAL_S
        planned = getattr(entry, "poll_interval_s", None)
        if isinstance(planned, (int, float)) and planned > 0:
            # Not capped at the normal active cadence: after a 429 the next
            # poll really is this far away, and the floor still bounds the line.
            gap = max(planned, poll_policy.URGENT_INTERVAL_S)
        backoff_until = getattr(entry, "backoff_until", None)
        if isinstance(backoff_until, (int, float)):
            gap = max(gap, backoff_until - now)

        def landing_lead(num: str) -> float:
            # The lead a candidate gets on its first tick as the active
            # account: the switch re-plans its next poll at the active floor
            # (_replan_new_active), a backoff still widens it, and it has no
            # spaced readings of its own yet.
            land_gap = poll_policy.MIN_INTERVAL_S
            until = getattr(entries.get(num), "backoff_until", None)
            if isinstance(until, (int, float)):
                land_gap = max(land_gap, until - now)
            return bl.lead_seconds(land_gap, settings.interval_seconds)

        five_track = self._burn_tracks.get((current, "five_hour"))
        if five_track is not None and len(five_track.samples) >= 2:
            a, b = five_track.samples[-2], five_track.samples[-1]
            if now - b.t <= poll_policy.MIN_INTERVAL_S:
                gap = min(gap, max(b.t - a.t, settings.interval_seconds))
        lead = bl.lead_seconds(gap, settings.interval_seconds)
        carry_at, carried = self._burn_carry
        # Whether the wall comes before a later tick could get a switch
        # through (the reading's age included): this tick is the last chance.
        # And how much room is left by then.
        last_chance = False
        room_then = 100.0
        for key in ("five_hour", "seven_day"):
            track = self._burn_tracks.setdefault((current, key), bl.WindowTrack())
            reading = window(usage.get(current), key)
            new_reading = False
            if learn and reading is not None and fetched_at is not None:
                new_reading = track.add(fetched_at, reading[0], reading[1])
            # Only readings since the account became active: on one used an
            # hour ago the idle time would read as a slow workload.
            rate = own_rate = track_rate = track.rate(now, carry_at)
            if rate is None and now - carry_at <= bl.CARRY_S:
                rate = carried.get(key)
            rates[key] = rate
            self._used_rates[key] = rate
            if track_rate is not None and (
                new_reading or own_rate > self._own_rates.get(key, 0.0)
            ):
                # Between readings the samples only age out of the rate.
                self._own_rates[key] = own_rate
            if own_rate is None and keeps and self._own_rates.get(key):
                # Measured here, aged out since (no reading after a 429): the
                # last one measured beats assuming the burn stopped.
                rate = own_rate = self._own_rates[key]
            # Own readings only: a carried rate may be over already, and hops
            # on it could chain with nothing to correct them.
            ahead = bl.lead_seconds(age, settings.interval_seconds)
            if reading is not None and own_rate is not None:
                burn = rate * ahead / 60.0
                room_then = min(room_then, 100.0 - reading[0] - burn)
                last_chance = last_chance or reading[0] + burn * bl.SAFETY >= 100.0
            # An expiring account at 100% before a later tick's switch lands.
            # A carried rate counts: it lowers any other account's line too.
            wall_next = (
                keeps and reading is not None and bool(rate)
                and reading[0] + rate * ahead / 60.0 >= 100.0
            )
            if not settings.burn_rate_line or reading is None:
                margins[key] = work_margins[key] = 0.0
                continue
            raw = bl.raw_margin(rate, lead)
            latched = bl.latch(track, raw, now) if learn else max(raw, track.margin)
            line = work_line = bl.burn_line(limits[key], latched)
            work_margins[key] = limits[key] - work_line
            if keeps and not wall_next and age <= bl.EXPIRING_BLIND_S:
                line = bl.burn_line(limits[key], latched, bl.EXPIRING_FLOOR_PCT)
            elif wall_next:
                # Down to the reading, below the floor too: overdue for longer
                # than its planned gap, the margin alone may fall short of it.
                line = min(work_line, reading[0])
            margins[key] = limits[key] - line
            if own_rate is not None:
                own_margins[key] = margins[key]
            # Staying on purpose (expiring, below its line) is no escape.
            staying = keeps and reading[0] < line
            if reading[0] < 100.0 and not staying and (
                wall_next or reading[0] + raw >= 100.0
            ):
                self._burn_escape = True
                self._own_burn_escape = (
                    self._own_burn_escape or own_rate is not None
                )
            if learn and staying and reading[0] >= work_line:
                # Any other account would leave now; this one is read again
                # as soon as the limits allow.
                self._bring_poll_forward(current, entry, now)
            elif learn and key == "five_hour":
                # Against the line any other account would have, also while
                # this one stays: that is when its readings start to matter.
                # Paused with pauseAtLimit only the limits matter: its own
                # (at its max line), then 100%.
                due = min(line, work_line)
                if self._paused_until is not None:
                    due = limits[key] if reading[0] < limits[key] else 100.0
                self._maybe_poll_urgently(
                    current, entry, reading[0], due, rate, now
                )

        # Spread: the round over every eligible account's 5h usage.
        steps: tuple[float, ...] = ()
        if settings.spread_steps:
            try:
                steps = parse_spread_steps(settings.spread_steps)
            except ValueError:
                steps = ()
        step: float | None = None
        spread_margin: dict[str, float] = {}
        if steps:
            pcts = []
            nums = [
                n for n in self.switcher.switchable_account_numbers()
                if n not in quarantined and not risk_flags.get(n)
                and (settings.include_api_key_accounts
                     or self.switcher.account_kind_for(n) != "api_key")
            ]
            for n in nums:
                if policy:
                    ident = self.switcher.account_identity(n)
                    pe = policy.get(ident["email"], ident["organizationUuid"])
                    if pe is not None and pe.reserve:
                        continue
                reading = window(usage.get(n), "five_hour")
                if reading is None:
                    continue
                five, seven = self._window_limits(n, policy, thresholds, settings)
                if reading[0] >= five:
                    continue
                # An account that could not take the switch must not hold the
                # round: every other account would carry the step's margin
                # with nowhere to go. So the ranking's landing test on what is
                # left once its 5h is at the step (spread_round keeps that
                # hysteresis away): every other window, per-model ones too,
                # with the weekly burn and the hysteresis still to spare.
                add7 = work_margins.get("seven_day", 0.0)
                room_needed = add7 + settings.hysteresis_pct
                week = window(usage.get(n), "seven_day")
                if week is not None and seven - week[0] < room_needed:
                    continue
                value = usage[n]
                rest = self._binding(
                    {k: v for k, v in value.items() if k != "five_hour"},
                    settings,
                    thresholds[n],
                )
                # Headroom counts from 100: an active at its line still has
                # the 100 - threshold above it.
                if rest is not None and (
                    rest.over
                    or rest.line_headroom - (100.0 - settings.threshold)
                    < room_needed
                ):
                    continue
                # Over a daily pace or off its schedule: no target this round.
                if policy and self._policy_statuses(
                    policy, [n], usage, thresholds
                )[n].blocked:
                    continue
                pcts.append(reading[0])
            max_line = settings.threshold
            step = bl.spread_round(steps, max_line, pcts, settings.hysteresis_pct)
            if step < max_line:
                for n in usage:
                    if risk_flags.get(n) or (n == current and keeps):
                        continue  # 快过期的照样用满
                    five, _ = self._window_limits(n, policy, thresholds, settings)
                    if five > step:
                        spread_margin[n] = five - step
            # A round only brings a switch forward, it never cancels one: an
            # active account really over its line, or about to hit the wall,
            # leaves for any account with real room.
            active_binding = self._binding(
                usage.get(current), settings, thresholds[current]
            )
            if self._burn_escape or (
                active_binding is not None and active_binding.over
            ):
                spread_margin = {
                    n: m for n, m in spread_margin.items() if n == current
                }

        burn5 = margins.get("five_hour", 0.0)
        spread5 = spread_margin.get(current, 0.0)
        if spread5 > 0 and spread5 >= burn5:
            reason = "spread"
        elif burn5 > 0 or margins.get("seven_day", 0.0) > 0:
            reason = "burn-rate"
        else:
            reason = "max"

        def r2(v: float | None) -> float | None:
            return None if v is None else round(v, 2)

        self._line_info = {
            "account": str(current),
            "line": round(five_line - max(burn5, spread5), 2),
            "maxLine": five_line,
            "reason": reason,
            "burnRate5hPerMin": r2(rates.get("five_hour")),
            "burnRate7dPerMin": r2(rates.get("seven_day")),
            "weeklyLine": round(seven_line - margins.get("seven_day", 0.0), 2),
            "leadS": round(lead),
            "spreadStep": step,
            "spreadSteps": list(steps),
            # Its weekly quota is about to expire: kept at its max line.
            "expiring": keeps and settings.burn_rate_line,
        }

        def raised(value: dict, add5: float, add7: float) -> dict:
            new = dict(value)
            for key, add in (("five_hour", add5), ("seven_day", add7)):
                w = value.get(key)
                if add > 0 and isinstance(w, dict) and isinstance(w.get("pct"), (int, float)):
                    pct = float(w["pct"])
                    if pct < 100.0:
                        # Short of 100: a projection is not a real limit, so
                        # the trigger stays a departure, never "at-limit".
                        new[key] = dict(w, pct=min(pct + add, 99.99))
            return new

        projected = dict(usage)
        active_value = usage.get(current)
        active_room = oauth.account_headroom(
            active_value if isinstance(active_value, dict) else None, self._models
        )
        self._burn_last_chance = last_chance and self._burn_escape
        if active_room is not None and self._burn_last_chance:
            active_room = max(0.0, min(active_room, room_then))
        for n, value in usage.items():
            # The burn belongs to the workload, not the account: a candidate
            # is judged by what it would burn too, so an account just left is
            # not pulled straight back and left again (each move rebuilds the
            # prompt cache everywhere).
            own_lines = margins if n == current else work_margins
            add5 = max(spread_margin.get(n, 0.0), own_lines.get("five_hour", 0.0))
            add7 = own_lines.get("seven_day", 0.0)
            if n != current and settings.burn_rate_line:
                # And by the line it would have one tick after the switch:
                # a target picked under a 69% line must not sit over the 53%
                # its own reading gap gives it next tick (a hop straight on).
                lead_n = landing_lead(n)
                for key, limit in zip(
                    ("five_hour", "seven_day"),
                    self._window_limits(n, policy, thresholds, settings),
                ):
                    if not work_margins.get(key):
                        continue  # no reading, slow use, or the line is off
                    own = limit - bl.burn_line(
                        limit, bl.raw_margin(rates.get(key), lead_n)
                    )
                    if key == "five_hour":
                        add5 = max(add5, own)
                    else:
                        add7 = max(add7, own)
            # Except when the active account is about to hit the wall: then an
            # account with clearly more real room is a target. Requiring the
            # gain keeps these moves monotone, so they cannot flap. At the last
            # chance the room to beat is what is left by the next one: this is
            # the at-limit escape, a tick before the wall instead of one after.
            if self._burn_escape and n != current and active_room is not None:
                room = oauth.account_headroom(
                    value if isinstance(value, dict) else None, self._models
                )
                if room is not None and room >= active_room + settings.hysteresis_pct:
                    add5, add7 = spread_margin.get(n, 0.0), 0.0
            if not isinstance(value, dict) or (add5 <= 0 and add7 <= 0):
                continue
            projected[n] = raised(value, add5, add7)
        # The active account on its own lines only, on its own rate: a
        # spread round evens the accounts out and a carried rate is the last
        # account's, so a manual hold keeps it (see _hold_blocks).
        active_value = usage.get(current)
        self._line_margins = {
            oauth.FIVE_HOUR_LABEL: own_margins.get("five_hour", 0.0),
            "7d": own_margins.get("seven_day", 0.0),
        }
        self._line_value = (
            raised(
                active_value,
                self._line_margins[oauth.FIVE_HOUR_LABEL],
                self._line_margins["7d"],
            )
            if isinstance(active_value, dict)
            else active_value
        )
        if learn:
            self._save_burn_state(now)
        return projected

    def _stays_unread(
        self,
        current: str,
        entry: object,
        settings: AutoSwitchSettings,
        *,
        at_wall: bool = False,
    ) -> bool:
        """Unreadable usage is no limit reached: under a pause of any kind
        it moves nothing (``--at-limit`` promises a move at the limit only),
        and a setup-token, whose usage nothing can poll, stays through the
        hold after the user's own switch to it. Says so, clears the failover
        count and returns True; False when the count goes on. Not when the
        account is known to be at the wall (``at_wall``, from
        ``_kept_at_wall``). The count itself says nothing about that: it
        stays full after failovers that found no target, and is stored."""
        if at_wall:
            return False
        if self._paused_until is not None:
            self._unhealthy_ticks = 0
            self._emit(
                NoSwitchEvent(
                    reason="paused",
                    detail=(
                        _pause_detail(self._paused_until)
                        + "; usage unknown, which is no limit"
                    ),
                )
            )
            return True
        if getattr(entry, "setup_token", False) and self._manual_hold_until(
            current
        ):
            self._unhealthy_ticks = 0
            self._emit_manual_hold(current)
            return True
        return False

    def _kept_at_wall(
        self, current: str, entry: object, held: dict, settings: AutoSwitchSettings
    ) -> bool:
        """Its week has reset, no reading came since, and the 5h window that
        did not reset would be at 100% before a later tick's switch lands: the
        account was kept late for that week, so nothing else left it in time.
        On its own measured rate; past ``EXPIRING_BLIND_S`` with the safety
        factor. Never for an account that was not kept."""
        if self._kept_expiring != current or not settings.burn_rate_line:
            return False
        w = held.get("five_hour")
        pct = w.get("pct") if isinstance(w, dict) else None
        rate = self._own_rates.get("five_hour")
        at = getattr(entry, "fetched_at", None)
        if not isinstance(pct, (int, float)) or not rate or at is None:
            return False
        if not settings.manual_hold_respects_line and self._manual_hold_until(current):
            return False
        age = max(0.0, self._collected_at - at)
        burn = rate * bl.lead_seconds(age, settings.interval_seconds) / 60.0
        return pct + burn * (bl.SAFETY if age > bl.EXPIRING_BLIND_S else 1.0) >= 100.0

    def _maybe_poll_urgently(
        self,
        num: str,
        entry: object,
        pct: float,
        line: float,
        rate: float | None,
        now: float,
    ) -> None:
        """Bring the active account's next poll forward to the urgent cadence
        when, at its burn rate, it reaches its line before that poll.
        Within poll_policy's limits: never sooner than URGENT_INTERVAL_S after
        the last reading, never during a 429 floor, backoff or adopted hold,
        at most BURN_URGENT_MAX_PER_HOUR times an hour. Only when the reading
        can still change what happens: not at or over the line (the engine
        already knows), not under a full pause, not on a manual hold."""
        if pct >= line or pct >= 100.0:
            return
        eta = bl.seconds_to_line(pct, line, rate)
        next_poll = getattr(entry, "next_poll_at", None)
        if eta is None or next_poll is None or now + eta >= next_poll:
            return
        self._bring_poll_forward(num, entry, now)

    def _urgent_poll_at(self, num: str, entry: object, now: float) -> float | None:
        """When the active account's next poll could come at the urgent
        cadence, within the limits ``_maybe_poll_urgently`` lists; None when
        it cannot come any sooner than planned."""
        next_poll = getattr(entry, "next_poll_at", None)
        paused = self._paused_until is not None and not self._pause_at_limit
        if self.dry_run or next_poll is None or paused:
            return None
        if entry.recent_429(now) or entry.in_backoff(now) or entry.held(now):
            return None
        target = max(now, (entry.fetched_at or now) + poll_policy.URGENT_INTERVAL_S)
        if target >= next_poll:
            return None
        if self._poll_moved is not None:
            moved_num, moved_reading, moved_to = self._poll_moved
            if (moved_num, moved_reading) == (num, entry.fetched_at):
                return moved_to  # done already, by this reading's own tick
        recent = [t for t in self._burn_urgent_at if now - t < 3600.0]
        if len(recent) >= poll_policy.BURN_URGENT_MAX_PER_HOUR:
            return None
        # Under a manual hold the reading only matters when the hold yields
        # to the line (manualHoldRespectsLine).
        if not self.settings.manual_hold_respects_line and self._manual_hold_until(num):
            return None
        return target

    def _bring_poll_forward(self, num: str, entry: object, now: float) -> None:
        """The active account's next poll at the urgent cadence, within the
        limits ``_maybe_poll_urgently`` lists; once per reading."""
        target = self._urgent_poll_at(num, entry, now)
        if target is None or (
            self._poll_moved is not None
            and self._poll_moved[:2] == (num, entry.fetched_at)
        ):
            return
        self._burn_urgent_at = [
            *(t for t in self._burn_urgent_at if now - t < 3600.0), now
        ]
        ident = self.switcher.account_identity(num)
        try:
            self.switcher._usage_store.set_poll_plan(
                {num: (target, poll_policy.URGENT_INTERVAL_S)},
                {num: (ident["email"], ident["organizationUuid"] or "")},
            )
            self._poll_moved = (num, entry.fetched_at, target)
        except (OSError, ValueError):
            pass

    def _refresh_poll_policy_inputs(
        self, thresholds: ThresholdMap, policy: PolicyTable | None = None
    ) -> None:
        """Re-pin poll cadence from this tick's threshold map.

        ``set_poll_policy_inputs`` used to be called in exactly two places,
        ``__init__`` and ``apply_threshold()``. Neither is on the path a
        *persisted* policy write takes: ``cswap threshold 1 50`` runs in a
        separate process from ``cswap auto``, so a running engine re-read the
        new line for its DECISION every tick (``_resolve_thresholds``) while
        its CADENCE stayed pinned to the minimum as it stood at boot.

        That defeats the reason the cadence is pinned to the fleet minimum at
        all. The minimum is chosen because ``poll_policy``'s urgent mode
        fires at ``new_pct >= threshold - 15``, so the fleet minimum can only
        make collection *earlier* — never lazier, and no crossing is missed.
        A stale 90 against a live 50 goes urgent at 75% instead of 35%, which
        is lazier in exactly the direction that reason rules out, on every
        tick until the process restarts.

        Called before ``_collect_scheduled_usage`` so the tick that discovers
        the change also plans on it. The pin itself is a bare attribute write
        (``ClaudeAccountSwitcher.set_poll_policy_inputs``); the only added
        per-tick cost is one ``switchable_account_numbers()`` read, which
        ``_tick_inner`` already performs for candidate construction.
        """
        if not policy:
            self.switcher.set_poll_policy_inputs(
                self._min_effective_threshold(thresholds),
                self.settings.weekly_threshold,
                self._models,
            )
            return
        # Personal limits (account_limits.json) tighten the fleet minimum the
        # same way a lower per-account line does — see `_personal_lines`.
        weekly = self.settings.weekly_threshold
        pairs = [
            self._personal_lines(policy, num, thresholds, weekly)
            for num in self.switcher.switchable_account_numbers()
        ]
        if not pairs:
            pairs = [(self.settings.threshold, weekly)]
        # A pair without a weekly line (no policy, no weeklyThreshold) holds
        # its weekly windows to its 5h line, as window_line() does.
        weeklies = [five if w is None else w for five, w in pairs]
        any_weekly = weekly is not None or any(w is not None for _, w in pairs)
        self.switcher.set_poll_policy_inputs(
            min(five for five, _ in pairs),
            min(weeklies) if any_weekly else None,
            self._models,
        )

    def _load_health_counters(self, state: dict, current: str) -> None:
        """Seed the unreadable-active counters from the state file.

        They are persisted so a fresh engine per tick (``auto --once``) keeps
        counting toward failover instead of restarting at zero. Counters left
        by another account, or by a tick longer ago than twice the idle-hold cap,
        are dropped. Until the managed active account changes the in-memory values
        are authoritative, so dry-run (which never persists) and long gaps
        between loop ticks keep their progress.
        """
        ticks = state.get("unhealthyTicks")
        since = state.get("idleHoldSince")
        at = state.get("healthTickAt")
        fresh = (
            state.get("healthAccount") == current
            and isinstance(at, (int, float))
            and not isinstance(at, bool)
            and 0 <= self.clock() - at <= 2 * IDLE_HOLD_MAX_S
        )
        self._unhealthy_ticks = (
            ticks
            if fresh
            and isinstance(ticks, int)
            and not isinstance(ticks, bool)
            and ticks > 0
            else 0
        )
        self._idle_hold_since = (
            float(since)
            if fresh
            and isinstance(since, (int, float))
            and not isinstance(since, bool)
            else None
        )

    def _persist_health_counters(self, current: str | None) -> None:
        if self.dry_run:
            return
        ticks, since = self._unhealthy_ticks, self._idle_hold_since
        now = self.clock()

        def store(state: dict) -> None:
            if current is not None and (ticks or since is not None):
                state["unhealthyTicks"] = ticks
                state["idleHoldSince"] = since
                state["healthAccount"] = current
                state["healthTickAt"] = now
            else:
                for key in (
                    "unhealthyTicks", "idleHoldSince", "healthAccount",
                    "healthTickAt",
                ):
                    state.pop(key, None)

        stored = self._read_state()
        if not (ticks or since is not None) and "healthAccount" not in stored:
            return
        self._mutate_state(store)

    def _tick_inner(self) -> TickOutcome:
        self._sleep_until_ts = None
        self._blocked_wait_long = False
        self._idle_hold_slow = False
        self._maybe_reload_settings()
        settings = self.settings
        self._paused_until = self._current_pause()
        state = self._read_state()
        self._account_check_off_since()
        if not self.dry_run:
            # Dry-run must not write anything, so recovered quarantines are
            # only released (state mutation) on real ticks.
            state = self._release_recovered_quarantines(state)
        quarantined = set(
            state.get("quarantine", {})
            if isinstance(state.get("quarantine"), dict)
            else {}
        )

        current = self.switcher.current_account_number()
        self._tick_current = current
        # A tick with no managed active account keeps the current context;
        # a different account reseeds from the state file so its counts are
        # never inherited from the previous one.
        if current is not None and current != self._health_account:
            self._load_health_counters(state, current)
            self._health_account = current
        if current is None:
            self._emit(
                PollEvent(
                    active=None,
                    headroom={},
                    threshold=settings.threshold,
                    weekly_threshold=settings.weekly_threshold,
                )
            )
            if self.switcher.has_live_login():
                # Live login exists but cswap doesn't manage it: never act —
                # a switch would overwrite it without a backup.
                self._emit(
                    NoSwitchEvent(
                        reason="unmanaged-active-account",
                        detail="run 'cswap --add-account' to include it in rotation",
                    )
                )
            else:
                self._emit(
                    NoSwitchEvent(
                        reason="no-active-account",
                        detail="log in and run 'cswap --add-account' first",
                    )
                )
            return TickOutcome.NO_ACTION

        current_email = self.switcher.account_email(current)
        active_ref = _ref(current, current_email) if current_email else {
            "number": int(current),
            "email": "",
        }

        # One resolution per tick, threaded down as a parameter from here on.
        # Every gate below reads `thresholds[...]`; the map is total, so an
        # account absent from it (never sequenced, just removed) reads the
        # global rather than raising mid-tick.
        thresholds = self._resolve_thresholds(settings)
        # Personal per-account policy (account_limits.json), re-read every
        # tick. An empty table (no file, or no entries) leaves every decision
        # below exactly as it was without the feature.
        policy = self._load_policy()
        # Cadence follows the same snapshot, and does so BEFORE collection is
        # planned below — see `_refresh_poll_policy_inputs`.
        self._refresh_poll_policy_inputs(thresholds, policy)
        # Escalate on the active account's personal limits too: a 30% limit
        # must not wait for the switch line's escalation band.
        collect_line, collect_weekly = self._personal_lines(
            policy, current, thresholds, settings.weekly_threshold
        )
        entries, usage, headroom = self._collect_scheduled_usage(
            current,
            quarantined,
            threshold=collect_line,
            weekly_threshold=collect_weekly,
        )
        # From here on the reserve flags are the effective ones: under
        # reserveMode latest-reset, the account whose 7d window resets last.
        policy = self._apply_reserve_mode(
            settings, policy, entries, quarantined, state
        )
        # Window capacity: learned and flagged on every tick, paused or not
        # and whatever the strategy (the status views show it); ranking reads
        # it only under consume-first with autoswitch.windowCapacity on.
        cap_map = self._update_window_capacity(
            entries, usage, policy, thresholds, settings, state, quarantined,
            self._collected_at,
        )
        risk_flags = {num: ac.at_risk for num, ac in cap_map.items()}
        capacity_rule = (
            settings.strategy == "consume-first" and settings.window_capacity
        )
        expiring = (
            {num: ac.expiring for num, ac in cap_map.items()} if capacity_rule else {}
        )
        # ``active_status``: the active account's policy entry, whatever it
        # sets (reserve, schedule and priority read it). ``active_policy``:
        # only when that entry is a personal limit — its own max5h/max7d, or
        # a schedule it is outside of right now. Only then is the account
        # judged on its own lines and departs via ``policy-limit`` (no
        # cooldown, no hysteresis); an entry that merely sets priority,
        # reserve or a schedule departs through the normal threshold path.
        # Burn-rate line and spread rounds: learn from the real readings, then
        # judge every gate below on the projected usage (pct + the points the
        # line is lowered by). The poll event still logs the real numbers.
        real_usage = usage
        real_headroom = headroom
        projected = self._apply_dynamic_lines(
            current, entries, usage, policy, thresholds, settings,
            risk_flags, quarantined, expiring=expiring,
        )
        active_status: AccountPolicyStatus | None = None
        active_policy: AccountPolicyStatus | None = None
        if policy:
            # Real numbers: a lowered line is a departure (cooldown, manual
            # hold), never a personal limit reached.
            status = self._policy_statuses(
                policy, [current], real_usage, thresholds
            )[current]
            active_lowered_blocked = self._policy_statuses(
                policy, [current], projected, thresholds
            )[current].blocked
            if status.configured:
                active_status = status
                if status.has_own_limit or status.off_schedule:
                    active_policy = status
        self._emit(
            PollEvent(
                active=active_ref,
                headroom=headroom,
                # The active account's own line: the number the CLI and TUI
                # render as "the threshold" must be the one the departure
                # gate below actually used, or the UI contradicts the engine.
                threshold=thresholds[current],
                weekly_threshold=settings.weekly_threshold,
                personal_limits=(
                    {"5h": active_policy.max_5h, "7d": active_policy.max_7d}
                    if active_policy is not None and active_policy.has_own_limit
                    else {}
                ),
                label=self._account_label(current),
                line_info=dict(self._line_info),
                fetch_errors={
                    num: cause
                    for num, entry in entries.items()
                    if usage.get(num) is None
                    and (cause := entry.last_error or _unknown_cause(entry))
                },
                windows={
                    num: pcts
                    for num, value in usage.items()
                    if (pcts := _window_pcts(
                        value if isinstance(value, dict) else None, self._models
                    ))
                },
            )
        )

        if not self._model_check_done:
            self._check_model_names(quarantined, usage)
        usage = projected
        headroom = _headroom_by_account(usage, self._models)

        if self._paused_until is not None and (
            not self._pause_at_limit
            # no limit to reach: only its unreadable usage would move it
            or self.switcher.account_kind_for(current) == "api_key"
        ):
            # Paused: the poll above keeps every view live, but nothing
            # below may switch — not even a limit escape.
            self._emit(
                NoSwitchEvent(
                    reason="paused", detail=_pause_detail(self._paused_until)
                )
            )
            return TickOutcome.NO_ACTION

        if (
            self.switcher.account_kind_for(current) == "api_key"
            and not settings.include_api_key_accounts
        ):
            self._emit(
                NoSwitchEvent(
                    reason="active-api-key",
                    detail="API-key accounts have no quota to watch",
                )
            )
            return TickOutcome.NO_ACTION

        if self._paused_until is None:
            self._note_schedule(
                policy, active_status, current, quarantined, usage, real_usage,
                thresholds,
            )
        else:  # paused, limits only: no schedule asks for anything
            self._schedule_due = self._schedule_open = False
        active_headroom = headroom.get(current)
        active_binding: BindingWindow | None = None
        if active_headroom is not None:
            self._unhealthy_ticks = 0
            self._idle_hold_since = None
            # Each window against its OWN line, the closest one decides (see
            # lines.py). A readable headroom means a readable window, so the
            # account-wide fallback is unreachable; kept as the exact old test.
            active_binding = self._binding(
                usage.get(current), settings, thresholds[current]
            )
            real_value = real_usage.get(current)
            active_readings = _window_pcts(
                real_value if isinstance(real_value, dict) else None,
                self._models,
            )
            # An account with a personal limit (its own max5h/max7d in
            # account_limits.json) is judged on its own 5h/7d limits — each
            # window separately, as a hard cap — instead of the switch line.
            if active_policy is not None:
                below = not active_lowered_blocked
            else:
                below = (
                    not active_binding.over
                    if active_binding is not None
                    else (100.0 - active_headroom) < thresholds[current]
                )
            if below:
                if active_status is not None and active_status.reserve:
                    # On a reserve account: hand back to a normal account as
                    # soon as one qualifies (ranking only offers normal tiers
                    # to this trigger), otherwise hold.
                    trigger = "reserve-return"
                elif self._schedule_due:
                    # Another account's time window is open and it still has
                    # room: that window is when it is meant to be used.
                    trigger = "schedule"
                elif settings.strategy != "consume-first":
                    if active_policy is not None:
                        self._emit(
                            NoSwitchEvent(
                                reason="below-personal-limit",
                                detail=f"personal policy: {active_policy.summary()}",
                            )
                        )
                        return TickOutcome.NO_ACTION
                    self._emit(
                        NoSwitchEvent(
                            reason="below-threshold",
                            # Both sides through pct_label: .0f utilization could
                            # display an impossible "100% < 99.9%".
                            detail=_below_line_detail(
                                active_binding,
                                active_headroom,
                                thresholds[current],
                                active_readings,
                            ),
                        )
                    )
                    return TickOutcome.NO_ACTION
                else:
                    # consume-first: below the threshold we still proactively
                    # move to whichever account's weekly window resets soonest,
                    # to burn the most-perishable quota first. Candidate
                    # selection decides whether a sooner-resetting account with
                    # room actually exists.
                    trigger = "consume-first"
            elif active_headroom <= 0:
                trigger = "at-limit"
            elif self._paused_until is not None and not (
                active_policy is not None
                and any(w.own and w.blocked for w in active_policy.windows)
            ):
                # Paused with pauseAtLimit: a window over a mere switch line
                # and a closed schedule are no limits; the pause holds.
                trigger = "proactive"
            elif active_policy is not None and active_policy.blocked:
                # Personal hard limit: an escape like at-limit (no hysteresis,
                # no cooldown), but NOT an Anthropic rate limit — say so.
                trigger = "policy-limit"
                limit_event = PolicyLimitEvent(
                    number=current,
                    name=self._account_label(current),
                    reason=active_policy.reason(),
                )
                if active_policy.blocking_window() is None and (
                    self._idle_wait_record(
                        "waitingIdle", current, trigger, state
                    )
                    is not None
                ):
                    # Off its schedule and waiting for idle chats since an
                    # earlier tick: said once, not every tick of the wait.
                    self._note_event(limit_event)
                else:
                    self._emit(limit_event)
            else:
                trigger = "proactive"
        else:
            at_wall = False
            if usage.get(current) == USAGE_TOKEN_EXPIRED:
                # Expired and the refresh could not complete this pass (lock
                # contention, unattributable lineage, failed persist, or the
                # row's failure backoff gating the fetch). The locked-refresh
                # path retries on later passes — no quota burn, nothing to
                # switch for yet; crawl slowly instead of burning failover
                # ticks (Finding 2 of the usage-lapse investigation).
                now = self.clock()
                if self._idle_hold_since is None:
                    self._idle_hold_since = now
                if now - self._idle_hold_since <= IDLE_HOLD_MAX_S:
                    self._unhealthy_ticks = 0
                    self._idle_hold_slow = True
                    self._emit(
                        NoSwitchEvent(
                            reason="active-idle",
                            detail=(
                                "token expired while Claude Code is idle; "
                                "resumes on next use"
                            ),
                        )
                    )
                    return TickOutcome.NO_ACTION
                # Held far longer than any idle nap should need — likely a
                # dead refresh token with an *active* user. Fall through to
                # normal unhealthy counting so failover can still happen.
                _logger.warning(
                    "Active token expired and owned for over %.0f minutes; "
                    "resuming unhealthy counting (dead refresh token?)",
                    IDLE_HOLD_MAX_S / 60,
                )
            else:
                self._idle_hold_since = None
                entry = entries.get(current)
                held = (
                    entry.unrolled
                    if entry is not None and usage.get(current) is None
                    else None
                )
                held_binding = (
                    self._binding(held, settings, thresholds[current])
                    if held is not None
                    else None
                )
                at_wall = held is not None and self._kept_at_wall(
                    current, entry, held, settings
                )
                if held is not None and not at_wall and not (
                    held_binding is not None and held_binding.over
                ):
                    # A window reset since the last reading and the poll
                    # after the reset has not succeeded yet. A reset only
                    # frees room, and the windows that did not reset are
                    # still below the line: hold, without counting toward
                    # failover, until a reading comes in (or the reading
                    # ages past its trust ceiling and counting resumes).
                    self._emit(
                        NoSwitchEvent(
                            reason="below-threshold",
                            detail="a window reset since the last reading",
                        )
                    )
                    return TickOutcome.NO_ACTION
                if at_wall:
                    # Known to burn, not just unreadable: no ticks to count.
                    self._unhealthy_ticks = settings.unhealthy_ticks
            if self._stays_unread(
                current, entries.get(current), settings, at_wall=at_wall
            ):
                return TickOutcome.NO_ACTION
            self._unhealthy_ticks += 1
            if self._unhealthy_ticks < settings.unhealthy_ticks:
                self._emit(
                    NoSwitchEvent(
                        reason="active-usage-unknown",
                        detail=(
                            f"{self._unhealthy_ticks}/{settings.unhealthy_ticks} "
                            "before failover"
                        ),
                    )
                )
                return TickOutcome.NO_ACTION
            trigger = "failover"
            self._failover_at_wall = at_wall

        # An escape is judged on real numbers from here on: the active account
        # is really out, so what a target would burn must not hide real room.
        escaping = trigger in _ESCAPE_TRIGGERS
        if self._paused_until is not None and not escaping:
            # Paused with autoswitch.pauseAtLimit: only an account that is out
            # moves.
            self._emit(NoSwitchEvent(reason="paused"))
            return TickOutcome.NO_ACTION
        if escaping:
            usage = real_usage
            headroom = real_headroom
            active_headroom = headroom.get(current)

        # A departure the burn rate says reaches 100% before a newer reading
        # can arrive skips the cooldown (the wall costs more than the cache
        # rebuild).
        burn_escape = trigger == "proactive" and self._burn_escape
        if (
            trigger in _COOLDOWN_TRIGGERS
            and not burn_escape
            and self._in_cooldown(state)
        ):
            self._emit(NoSwitchEvent(reason="cooldown"))
            return TickOutcome.NO_ACTION
        if trigger == "proactive":
            self._note_line_crossed(
                current, real_usage.get(current),
                policy if active_policy is not None else None,
                thresholds, settings,
            )
        if self._hold_blocks(trigger, settings) and self._manual_hold_until(current):
            self._emit_manual_hold(current)
            return TickOutcome.NO_ACTION

        # -- candidate selection ------------------------------------------
        candidates = [
            num
            for num in self.switcher.switchable_account_numbers()
            if num != current and num not in quarantined
        ]
        oauth_candidates = [
            n for n in candidates if self.switcher.account_kind_for(n) != "api_key"
        ]
        # The no-return bar itself lives in `_rank` below: it is a statement
        # about the CHOICE, so it belongs where the choice is made rather than
        # in this census of what exists. See `_no_return_account` for the
        # incident, the scoping, and the release.
        api_key_candidates = (
            [n for n in candidates if self.switcher.account_kind_for(n) == "api_key"]
            # Not during a pause (pauseAtLimit): nothing would leave a key
            # again before its end, and a key is paid by use.
            if settings.include_api_key_accounts and self._paused_until is None
            else []
        )
        if trigger in _VOLUNTARY_POLICY_TRIGGERS and not oauth_candidates:
            return self._policy_hold(trigger)
        if (
            trigger == "consume-first"
            and not oauth_candidates
            and active_headroom is not None
        ):
            # Healthy below-threshold account with no OAuth peer to compare
            # against — the same state `best` reports as below-threshold
            # NO_ACTION before ever reaching candidate selection. API-key
            # candidates don't change the outcome: they have no weekly window
            # to consume, so a consume-first nudge never targets them. Keep
            # the exit-code contract identical across strategies: cron
            # wrappers keying on BLOCKED must not see false "blocked" from
            # the flag alone.
            self._emit(
                NoSwitchEvent(
                    reason="below-threshold",
                    detail=_below_line_detail(
                        active_binding, active_headroom, thresholds[current],
                        active_readings,
                    ),
                )
            )
            return TickOutcome.NO_ACTION
        if not oauth_candidates and not api_key_candidates:
            # Won't change until the user adds/recovers an account — no point
            # re-polling at full cadence.
            self._blocked_wait_long = self._paused_until is None
            self._emit(NoSwitchEvent(reason="no-candidates"))
            return TickOutcome.BLOCKED

        consume_first = settings.strategy == "consume-first"

        def _rank(**kw):
            """Rank with the no-return bar, and WITHOUT it if that empties AND
            the barred account is a different proposition from the one we left.

            Emptiness alone cannot be the release. On two accounts there is
            exactly one candidate, so barring it ALWAYS empties the list —
            measured, sweeping active x barred headroom x both reset shapes,
            `n=2 barred-rank EMPTY=320 NONEMPTY=0`. An emptiness-only release
            therefore fires every tick and the bar is inert at the fleet size
            the flap was reported on: pcts 92/92, resets 500h/400h, 60 ticks
            gave `[1, 2, 1, 2]` with the bar on and the identical `[1, 2, 1, 2]`
            with `lastSwitchFrom` popped every tick.

            "BARRING LEAVES NOTHING" AND "WE ARE FLAPPING" ARE DIFFERENT
            STATES, and at n=2 they are always the same state — which is how
            one swallowed the other. The ranking cannot separate them: it sees
            only the present, and both look like an empty list. What separates
            them is WHY the ranking flipped. Traced at each leg of that walk:

                t8   1->2   left 1 holding 4.0 pts, 500h out
                t20  2->1   account 1 still 4.0 pts, still 500h out
                t22  1->2   account 2 still 2.0 pts, still 400h out

            Every return won because the ACTIVE burned down, never because the
            target recovered. So the release asks the one question the ranking
            cannot: is the account we left better than when we left it?

            ON BOTH AXES THE RANKING USES, and with the margins it already
            uses — ``SPENT_HEADROOM_PCT`` of headroom (below that an edge is
            under two poll intervals of work) or ``RECOVERY_HYSTERESIS_S``
            sooner. An account's headroom rises only when a window rolls over
            and its binding reset only moves nearer when a nearer window
            starts binding, so both are real events rather than the boundary
            crossings burn manufactures for free.

            Emptiness still decides whether to ASK. Where the bar leaves a
            real alternative it simply applies, so a fleet with somewhere else
            to go is untouched by any of this.

            Cheap: the retry runs only when the barred list came back empty,
            which is the tick that was about to do nothing anyway.
            """
            # Recomputed per snapshot, never once per tick: the consume-first
            # two-phase commit replaces `headroom` and `active_headroom` and
            # re-ranks, and the ratio release consumes exactly those two
            # values. Computed once, the bar answered from a snapshot the
            # ranking had already thrown away — `left=20 active=30` bars,
            # `left=90 active=10` releases, and phase 2 is where that flips.
            # Real numbers on both sides: the departure snapshot is real, and
            # an active projected to 99.99 would be beaten by anything, which
            # is the flap this bar is here for.
            real = kw["real_usage"]
            real_room = _headroom_by_account(real, self._models)
            recovered = self._left_account_recovered(
                state,
                real,
                real_room,
                real_room.get(kw["current"]),
                kw["settings"],
                kw["now"],
                kw["current"],
                thresholds=kw["thresholds"],
            )
            no_return = self._no_return_account(
                trigger,
                state,
                real_room,
                real_room.get(kw["current"]),
                recovered,
                kw["settings"],
                kw["current"],
                thresholds=kw["thresholds"],
                usage=real,
            )
            # Window capacity: we left an at-risk account because its 5h
            # window was spent. Once that window has rolled over (it
            # `recovered`), going back is a new window, not a flip; barred,
            # a third account with a sooner reset would win first and cost
            # an extra switch.
            capacity = kw.get("capacity")
            if (
                no_return is not None
                and capacity is not None
                and recovered
                and wcap.pulls(capacity.get(no_return))
            ):
                no_return = None
            # Nor at the last chance before the wall: at-limit, which skips the
            # bar by design, would take this same move one tick later.
            if self._burn_last_chance:
                no_return = None
            ranked = self._rank_candidates(no_return=no_return, **kw)
            if no_return is not None and not ranked[0] and recovered:
                unbarred = self._rank_candidates(no_return=None, **kw)
                if unbarred[0]:
                    return unbarred
            return ranked

        # Personal policy tiers: policy-blocked accounts dropped, then normal
        # priority groups (ascending), then reserve groups. The existing
        # ranking — gates, anti-flap bar and strategy key — runs unchanged on
        # each group, and the first group that yields a target wins. Without a
        # policy there is exactly one group, all OAuth candidates.
        if active_status is not None:
            active_priority = active_status.priority
        elif policy:
            active_priority = self._policy_statuses(
                policy, [current], usage, thresholds
            )[current].priority
        else:
            active_priority = None

        def _rank_tiered(**kw):
            if not policy:
                return _rank(oauth_candidates=oauth_candidates, **kw)
            statuses = self._policy_statuses(
                policy, oauth_candidates, kw["usage"], thresholds
            )
            # Voluntary moves never go DOWN the priority order or onto a
            # reserve account; escapes (policy-limit, at-limit, failover,
            # proactive over the global threshold) may use every tier.
            voluntary = trigger in ("consume-first", *_VOLUNTARY_POLICY_TRIGGERS)
            tiers = candidate_tiers(
                oauth_candidates,
                statuses,
                include_reserve=not voluntary,
                only_scheduled=trigger == "schedule",
                max_priority=(
                    active_priority if trigger == "consume-first" else None
                ),
            )
            any_known = any(
                kw["headroom"].get(n) is not None for n in oauth_candidates
            )
            active_reset_ts = (
                _seven_day_reset_ts(kw["usage"].get(current), kw["now"])
                if consume_first
                else None
            )
            for tier in tiers:
                ordered, _known, active_reset_ts = _rank(
                    oauth_candidates=tier, **kw
                )
                if ordered:
                    return ordered, any_known, active_reset_ts
            return [], any_known, active_reset_ts

        decided_now = self.clock()
        ordered, any_known, active_reset_ts = _rank_tiered(
            trigger=trigger,
            consume_first=consume_first,
            usage=usage,
            headroom=headroom,
            current=current,
            active_headroom=active_headroom,
            settings=settings,
            now=decided_now,
            thresholds=thresholds,
            capacity=cap_map if capacity_rule else None,
            real_usage=real_usage,
        )

        if (
            (
                trigger
                in ("consume-first", "policy-limit", *_VOLUNTARY_POLICY_TRIGGERS)
                or (trigger == "proactive" and not self._collect_escalated)
            )
            and ordered
        ):
            # A busy chat holds the move back: before the refetch below, which
            # is only worth its requests when a switch is about to happen.
            self._idle_terms = self._idle_terms_for(
                trigger, current, entries.get(current), quarantined, usage,
                real_usage, policy, active_policy, thresholds, settings,
            )
            if self._wait_for_idle():
                return TickOutcome.NO_ACTION
            # The personal-policy triggers take the same two-phase commit:
            # personal limits sit far below the global escalation band, so
            # their provisional pick can ride equally stale candidate rows.
            # So does a proactive departure on a burn or spread line far below
            # the band (inside it, the collector just fetched every row). Unlike
            # consume-first it has no per-target freshness gate below: a burn
            # escape must not hold on a stale row.
            # Two-phase commit: the provisional pick may have ridden a
            # snapshot up to CANDIDATE_MAX_INTERVAL_S stale — consume-first
            # decides below the threshold, where the collector only escalates
            # inside the ESCALATION_MARGIN_PCT band (flat-traffic invariant).
            # A switch is imminent, so spend the fetches now and re-decide on
            # fresh data.
            # reserve() serves just-fetched accounts from the store, so this
            # is cheap in-tick and plan-bounded across ticks. The trigger is
            # deliberately NOT re-classified if the fresh active crossed the
            # threshold: a still-qualifying sooner target switches anyway,
            # and otherwise the next tick escalates normally and escapes.
            entries = self.switcher.usage_entries_by_account(
                fetch={current, *candidates}
            )
            usage = {num: entry.decision_value() for num, entry in entries.items()}
            real_usage = usage
            real_headroom = _headroom_by_account(usage, self._models)
            headroom = real_headroom
            active_headroom = headroom.get(current)
            decided_now = self.clock()
            if capacity_rule:
                cap_map = self._capacity_snapshot(
                    usage, thresholds, settings, risk_flags, decided_now
                )
            if (
                trigger == "proactive"
                and active_headroom is not None
                and active_headroom <= 0
            ):
                # Already at the wall on the fresh reading: that is the escape,
                # and the next tick is a minute too late for it.
                trigger = "at-limit"
                escaping = True
            # The same lowered lines on the fresh numbers (no new learning).
            if not escaping:
                usage = self._apply_dynamic_lines(
                    current, entries, usage, policy, thresholds, settings,
                    risk_flags, quarantined, expiring=expiring,
                    learn=False, now=decided_now,
                )
            headroom = _headroom_by_account(usage, self._models)
            active_headroom = headroom.get(current)
            if trigger == "proactive":
                # _perform asks again whether a manual hold yields.
                self._note_line_crossed(
                    current,
                    real_usage.get(current),
                    policy if active_policy is not None else None,
                    thresholds, settings,
                )
            if trigger == "proactive" and active_headroom is not None:
                # The fresh numbers can raise the line (a spread round moves on
                # when the account holding it turns out to be spent), and then
                # there is nothing to leave for: a better target alone must
                # not move the whole session.
                if active_policy is not None:
                    still_over = self._policy_statuses(
                        policy, [current], usage, thresholds
                    )[current].blocked
                    below_detail = f"personal policy: {active_policy.summary()}"
                else:
                    binding = self._binding(
                        usage.get(current), settings, thresholds[current]
                    )
                    still_over = binding is None or binding.over
                    fresh = real_usage.get(current)
                    below_detail = _below_line_detail(
                        binding, active_headroom, thresholds[current],
                        _window_pcts(
                            fresh if isinstance(fresh, dict) else None,
                            self._models,
                        ),
                    )
                if not still_over:
                    self._emit(
                        NoSwitchEvent(
                            reason=(
                                "below-personal-limit"
                                if active_policy is not None
                                else "below-threshold"
                            ),
                            detail=below_detail,
                        )
                    )
                    return TickOutcome.NO_ACTION
            ordered, any_known, active_reset_ts = _rank_tiered(
                trigger=trigger,
                consume_first=consume_first,
                usage=usage,
                headroom=headroom,
                current=current,
                active_headroom=active_headroom,
                settings=settings,
                now=decided_now,
                thresholds=thresholds,
                capacity=cap_map if capacity_rule else None,
                real_usage=real_usage,
            )

        if (
            not ordered
            and api_key_candidates
            and trigger not in ("consume-first", *_VOLUNTARY_POLICY_TRIGGERS)
        ):
            # Last resort when we must move: metered API-key accounts
            # (unmeasurable headroom). Never for a below-threshold consume-first
            # nudge — those API-key accounts have no weekly window to consume.
            ordered = api_key_candidates

        if not ordered and trigger in _VOLUNTARY_POLICY_TRIGGERS:
            return self._policy_hold(trigger)
        if (
            not ordered
            and policy
            and trigger != "consume-first"
            and all_policy_blocked(
                oauth_candidates,
                self._policy_statuses(
                    policy, oauth_candidates, usage, thresholds
                ),
            )
        ):
            # Every candidate is at its personal limit. Hold at the normal
            # cadence — never overrun a personal limit, never loop — and let
            # the next poll notice a window reset (blocks are recomputed from
            # usage every tick, nothing is persisted).
            report_statuses = self._policy_statuses(
                policy, [current, *oauth_candidates], usage, thresholds
            )
            report: dict[str, str] = {}
            names: dict[str, str] = {}
            for num, st in report_statuses.items():
                if st.blocked:
                    why = (
                        f"policy limit reached ({st.reason()})"
                        if st.has_own_limit or st.off_schedule
                        else f"over threshold ({st.reason()})"
                    )
                elif num == current and not st.known:
                    why = "usage unknown"
                elif num == current:
                    why = "active"
                else:
                    continue
                report[num] = f"reserve, {why}" if st.reserve else why
                names[num] = self._account_label(num)
            self._emit(PolicyExhaustedEvent(accounts=report, names=names))
            return TickOutcome.BLOCKED
        if not ordered:
            if not any_known:
                # No candidate readable this tick — true for every strategy,
                # and must not be dressed up as a consume-first hold.
                self._emit(
                    NoSwitchEvent(
                        reason="no-comparison",
                        detail="no candidate has readable usage",
                    )
                )
                return TickOutcome.BLOCKED
            if trigger == "consume-first":
                # Below the threshold and healthy: staying put is a correct
                # outcome, never a block. Distinguish *why* nothing qualified
                # so an opted-in user can see the strategy working (or inert).
                held = cap_map.get(current) if capacity_rule else None
                if wcap.holds(held):
                    c = held.capacity
                    hours = max(0.0, (c.resets_at7 - decided_now) / 3600.0)
                    self._emit(
                        NoSwitchEvent(
                            reason="consuming-at-risk",
                            detail=(
                                f"#{current} weekly quota at risk: about "
                                f"{c.usable7:.0f}% usable before its 7d reset "
                                f"in {hours:.1f}h, about {c.expiring7:.0f}% "
                                "will expire"
                            ),
                        )
                    )
                    return TickOutcome.NO_ACTION
                if active_reset_ts is None:
                    # The strictly-sooner filter skips every candidate when the
                    # active account's weekly reset is unknown — without this
                    # reason the strategy would look enabled while doing
                    # nothing, with no way to tell.
                    self._emit(
                        NoSwitchEvent(
                            reason="reset-unknown",
                            detail=(
                                "active account's weekly reset time is "
                                "unknown; consume-first is idle until it "
                                "is reported"
                            ),
                        )
                    )
                    return TickOutcome.NO_ACTION
                # Covers both "everyone resets later" and "sooner ones have no
                # room" — don't claim the active account resets first when the
                # real story may be exhausted candidates.
                self._emit(
                    NoSwitchEvent(
                        reason="already-consuming-soonest",
                        detail=(
                            "no sooner-resetting or at-risk account with room "
                            "to spare"
                            if capacity_rule
                            else "no sooner-resetting account with room to spare"
                        ),
                    )
                )
                return TickOutcome.NO_ACTION
            # "All exhausted" (and its bounded reset-aware sleep) only when it's
            # literally true: every candidate's usage is known and at its
            # limit. A candidate that merely failed the proactive hysteresis
            # gate, or one whose usage is unreadable this tick, can become
            # viable at any moment — and the active account can hit 100% and
            # need the at-limit escape — so those keep the normal cadence.
            candidate_headrooms = [headroom.get(n) for n in oauth_candidates]
            truly_exhausted = all(
                h is not None and h <= 0 for h in candidate_headrooms
            )
            if not truly_exhausted:
                if trigger == "proactive" and self._burn_escape:
                    # Staying with the wall in reach: a newer reading is what
                    # can open a target (the gain is judged on the active's
                    # room) or reach the real line, so do not wait for the plan.
                    self._bring_poll_forward(
                        current, entries.get(current), decided_now
                    )
                    self._save_burn_state(decided_now)
                self._emit(
                    NoSwitchEvent(
                        reason="no-qualifying-candidate",
                        detail=(
                            "no candidate is below its switch lines and better "
                            "than the active account by the hysteresis "
                            "margin, or usage is unreadable this tick"
                        ),
                    )
                )
                return TickOutcome.BLOCKED
            self._blocked_wait_long = True
            earliest = self._earliest_recovery(usage)
            if earliest is not None:
                self._sleep_until_ts = earliest.timestamp() + RESET_SLACK_S
            self._emit(
                AllExhaustedEvent(
                    earliest_reset_at=(
                        earliest.isoformat().replace("+00:00", "Z")
                        if earliest
                        else None
                    )
                )
            )
            return TickOutcome.BLOCKED

        self._idle_terms = self._idle_terms_for(
            trigger, current, entries.get(current), quarantined, usage,
            real_usage, policy, active_policy, thresholds, settings,
        )
        if self._wait_for_idle():
            return TickOutcome.NO_ACTION

        # -- freshen + switch ----------------------------------------------
        # The departure snapshot of the account we are leaving, taken from the
        # SAME `usage`/`headroom` the ranking just decided on — for
        # consume-first that is the phase-2 refetch, not the stale one.
        left_snapshot = (
            # Real numbers: this is stored and later compared with real ones.
            real_headroom.get(current),
            _binding_recovery_ts(
                real_usage.get(current),
                self._models,
                decided_now,
                threshold=thresholds[current],
                weekly_threshold=settings.weekly_threshold,
                scale=settings.threshold,
            ),
        )
        def capacity_note(num: str) -> dict | None:
            # The rule chose this target: its weekly quota is at risk.
            ac = cap_map.get(num) if capacity_rule else None
            return _capacity_note(ac.capacity) if wcap.pulls(ac) else None

        transient_failure = False
        systemic = ""
        for num in ordered:
            email = self.switcher.account_email(num)
            if trigger in ("consume-first", *_VOLUNTARY_POLICY_TRIGGERS):
                # The phase-2 refetch is best-effort: the collector refuses
                # accounts in failure backoff or claimed by a concurrent
                # poller, which then serve their stored entries. Consume-first
                # is opportunistic, not an escape — never act on stale data
                # or slide to a worse-ranked target; hold and retry next tick.
                entry = entries.get(num)
                if entry is None or not entry.fresh(self.clock()):
                    self._emit(
                        NoSwitchEvent(
                            reason="stale-usage",
                            detail=(
                                f"account {num} usage could not be refreshed "
                                "this tick (backoff or a concurrent poller); "
                                "retrying"
                            ),
                        )
                    )
                    return TickOutcome.NO_ACTION
            if self.dry_run:
                # Dry-run stops at the decision: no token refresh, no
                # quarantine writes — freshening is a mutation.
                return self._perform_noting_reserve(
                    num, email, trigger, left_snapshot, policy, usage,
                    capacity_note=capacity_note(num),
                )
            status = self._freshen_target(num, email)
            if status == "identity-conflict":
                # The slot's credential is alive but belongs to a different
                # account — switching onto it would silently run the wrong
                # account. Quarantine (auto-released once a re-add replaces
                # the credential).
                self._quarantine(num, email, "identity-conflict")
                continue
            if status == "invalid_grant":
                self._quarantine(num, email, "invalid_grant")
                continue
            if status == "transient":
                transient_failure = True
                continue
            if status in _SYSTEMIC_STATUSES:
                # ONE cause is reported, so it must be the one worth acting
                # on. Assigning unconditionally made it the LAST candidate's,
                # and `consume-busy` clears itself on the next pass while the
                # other two need a human — unset an env var, chase a rejected
                # client_id. So a busy slot sorting after an unmirrored one
                # named the harmless cause and hid the real one: exactly the
                # "reads as intermittent, nothing names it" trap these kinds
                # were split out of "transient" to escape.
                if not systemic or _SYSTEMIC_STATUSES.index(
                    status
                ) < _SYSTEMIC_STATUSES.index(systemic):
                    systemic = status
                continue
            if status in ("skip-live-session", "skip-live-login"):
                continue
            return self._perform_noting_reserve(
                num, email, trigger, left_snapshot, policy, usage,
                capacity_note=capacity_note(num),
            )

        if systemic or transient_failure:
            self._emit(
                ErrorEvent(
                    message="could not freshen: " + _SYSTEMIC_MESSAGES[systemic]
                    if systemic
                    else "could not freshen any candidate (network?)",
                    transient=True,
                )
            )
            return TickOutcome.ERROR
        self._emit(NoSwitchEvent(reason="no-viable-target"))
        return TickOutcome.BLOCKED

    def _perform_noting_reserve(
        self,
        number: str,
        email: str,
        trigger: str,
        left: tuple[float | None, float],
        policy: PolicyTable,
        usage: dict[str, dict | str | None],
        *,
        capacity_note: dict | None = None,
    ) -> TickOutcome:
        """``_perform``, plus a notice when the target is a reserve account."""
        outcome = self._perform(
            number, email, trigger, left, capacity_note=capacity_note
        )
        if outcome is TickOutcome.SWITCHED and policy:
            # Only the reserve flag is read here, so the lines do not matter.
            target = self._policy_statuses(
                policy, [number], usage, self.settings.threshold
            )[number]
            if target.reserve:
                self._emit(
                    ReserveInUseEvent(
                        number=number, name=self._account_label(number)
                    )
                )
        return outcome

    def _no_return_account(
        self,
        trigger: str,
        state: dict,
        headroom: dict[str, float | None],
        active_headroom: float | None,
        recovered: bool,
        settings: AutoSwitchSettings,
        current: str | None = None,
        *,
        usage: dict[str, dict | str | None],
        # Optional so a caller with no per-account context (and every
        # pre-existing test that exercises this helper directly) keeps
        # today's exact semantics: one global line for every account. The
        # engine's own tick always passes the resolved map explicitly.
        thresholds: Mapping[str, float] | None = None,
    ) -> str | None:
        """The account this engine most recently left, while it is still barred.

        NEVER UNDO THE PREVIOUS MOVE. Each anti-flap gate is one-way on its own
        axis, but the axis is a property of the pair's STATE and burn changes
        that state: the ratio gate is relative (`h >= active x 2`) and the
        spent gate absolute (`active <= 3.0`), so a burning pair crosses the
        boundary repeatedly and each crossing re-opens a move. Measured, both
        resets past the horizon, only the active burning: `[1, 2, 1, 2]` where
        base makes one move.

        SCOPED like every sibling gate — `at-limit` and `failover` skip the
        anti-flap gates by design. Unscoped this stranded a 2-account fleet on
        an exhausted active with the peer at 0%.

        AND SCOPED TO THE ENGINE'S OWN LANDING (`lastSwitchTo == current`).
        The bar refuses to undo THIS ENGINE'S last move; once the user
        switches by hand the engine is no longer sitting where it put itself
        and that move is already undone, so the bar protects nothing and
        merely withholds the fleet's best account. Reproduced: engine 1 -> 2,
        user 2 -> 3 by hand, account 1 on 4 pts still barred against an
        active on 2, every reset far out, no release leg reachable — the
        `not recovered` return below fires before the ratio leg is read, and
        `recovered` is False because account 1 was 4 pts at departure too.
        The engine then holds the worse account until the at-limit escape.
        Both sides are `str`-normalised: `lastSwitchTo` is a `str` from
        `_perform` and `lastSwitchFrom` an `int` from `account_ref`. A state
        record written before `lastSwitchTo` existed has no such key and
        cannot prove the engine moved away, so it KEEPS the bar — the same
        conservative reading this module gives every other missing field, and
        the only one that does not silently drop the anti-flap bound for an
        upgrade cycle.

        RELEASED when the account we left now beats us by the same ratio the
        anti-flap margin uses: that is not the flip this bars, it is a move the
        outbound leg would have made on its own merits — BUT ONLY IF IT HAS
        ACTUALLY RECOVERED. The ratio compares against the ACTIVE, and the
        active burns, so ungated it comes true on a target that has done
        nothing. Measured on the cited walk, the barred account held 4.0 pts at
        departure and 4.0 pts at every return; the ratio fired purely because
        the active fell to 2.0, which is the flap arriving through the release
        instead of through the ranking. `recovered` is that gate, computed once
        per snapshot by `_left_account_recovered` and shared with the
        leaves-nothing retry in `_rank` so the two cannot disagree.

        THE LEAVES-NOTHING RELEASE IS NOT HERE. It used to be, and it was
        rewritten twice for the same reason both times: this function cannot
        see the gates that decide. `lastSwitchFrom` is rewritten only by a
        successful switch — the one thing the bar prevents — so a bar that
        empties the ranking is permanent, and each attempt to predict emptiness
        landed one gate short of the ranking loop:

            all(n == barred ...)              "does another account EXIST"
            (headroom.get(n) or 0.0) > 0.0    "is another account not at its limit"

        The loop also applies the threshold, `h >= active x HORIZON_HEADROOM_
        RATIO`, the spent fallback's `h >= active` plus a sooner reset, and the
        recovery hysteresis. A third account on ONE point clears both
        predicates above and none of those, so the n=2 stall came back at n>=3
        and then again one point up. Measured: barred peer 3.5 pts / back in
        10h, active 2 pts / 500h out, third 1 pt — 30 ticks all BLOCKED, and
        the same fleet with `lastSwitchFrom` popped switches on the first.

        `_rank` now ASKS the ranking instead: it ranks with the bar, and
        re-ranks without it when the result is empty. That is exact by
        construction, covers the recovery axis this predicate never could, and
        cannot be one gate behind because it is not a separate copy of the
        gates.

        EMPTINESS ALONE IS NOT THE RELEASE, though — see `_rank`. At n=2 the
        barred ranking is always empty, so an emptiness-only retry is a no-op
        at exactly the fleet size the flap was reported on. Both the retry and
        the ratio above are gated on `recovered`, which is the one question the
        ranking cannot answer: is this a different account from the one we
        left, or only a different active?
        """
        if thresholds is None:
            thresholds = ThresholdMap({}, settings.threshold)
        came_from = state.get("lastSwitchFrom")
        if trigger not in ("proactive", "consume-first") or came_from is None:
            return None
        # Only while we are still standing where that switch put us. A manual
        # switch away already undid the move, so there is nothing left to
        # refuse to undo. `str` on both sides: `lastSwitchTo` is written from
        # `_perform`'s `number: str`, `lastSwitchFrom` from `account_ref`'s
        # `number: int`, and an int/str mismatch here would disarm the bar
        # everywhere rather than only after a hand switch.
        landed_on = state.get("lastSwitchTo")
        if landed_on is not None and current is not None:
            if str(landed_on) != str(current):
                return None
        # No membership check on `oauth_candidates`: the loop compares
        # `num == no_return` while iterating that same list, so naming an
        # account that is not in it bars nothing. The check was a no-op and
        # nothing killed it under mutation.
        barred = str(came_from)
        if not recovered:
            return barred        # the ratio below burns true on its own; see above
        left_headroom = headroom.get(barred)
        if left_headroom is not None:
            if active_headroom is not None:
                if left_headroom >= active_headroom * HORIZON_HEADROOM_RATIO:
                    return None               # beats us outright; not a flip
            elif settings is not None:
                # An unreadable active must not be silently scored as "the
                # peer does not beat it" -- same landing-eligible fallback
                # `_left_account_recovered` uses when it, too, has no active
                # to compare against: would the ranking accept the peer as a
                # landing spot, i.e. is it under every one of its own lines?
                left = self._binding(usage.get(barred), settings, thresholds[barred])
                if left is not None and not left.over:
                    return None
        return barred

    def _left_account_recovered(
        self,
        state: dict,
        usage: dict[str, dict | str | None],
        headroom: dict[str, float | None],
        active_headroom: float | None,
        settings: AutoSwitchSettings,
        now: float,
        current: str | None = None,
        *,
        # Optional so a caller with no per-account context (and every
        # pre-existing test that exercises this helper directly) keeps
        # today's exact semantics: one global line for every account. The
        # engine's own tick always passes the resolved map explicitly.
        thresholds: Mapping[str, float] | None = None,
    ) -> bool:
        """Is the account we left a better proposition than when we left it?

        This is the release the bar needs and the ranking cannot supply. A bar
        that leaves nothing is a stall, but "leaves nothing" is also what every
        flap looks like on two accounts, so lifting on emptiness alone lifts
        always. The distinction is not in the present state — it is between the
        present and the moment of departure, which is why `_perform` records
        that moment (`leftHeadroom` / `leftRecoveryAt`) alongside
        `lastSwitchFrom`.

        Measured on the walk this guard exists for, the barred account was
        IDENTICAL at every return — same headroom, same reset — and only the
        active had changed. That is the flap: the ranking flipped underneath a
        target that did nothing.

        FAILOVER FIRST, before any leg reads the active — checked ahead of
        dominance, because dominance-first starves this branch:
        `test_a_failover_departure_does_not_disarm_the_bar` broke on its
        FIRST tick the instant the active fell far enough for `4.0 > active
        x 2` to go true (measured at active=1.8, one fifth of a point past
        the boundary this branch's own sibling test already sits on).
        A `(None, None)` snapshot means severity was genuinely unmeasured at
        departure — there is no `leftHeadroom` to diff against and never was
        — so the two signals that do not depend on the active's LIVE state
        are (1) whether the peer, right now, would itself be a healthy place
        to land: under every one of its own switch lines (`not
        binding.over`), the same "would the ranking accept this as a landing
        spot" test the landing gate in `_rank_candidates` already runs on
        every candidate, reused rather than inventing a fresh
        constant; and (2), when the landing floor cannot answer, whether the
        peer's own binding reset is meaningfully sooner than the active's.
        The landing floor is the exact complement of
        `_every_account_above_threshold`, so it is UNSATISFIABLE whenever
        the
        fleet is all-spent — the recovery leg is what keeps the hold from
        becoming unconditional in exactly that regime. Neither leg can tell
        "genuinely recovered" from "was already this good" — there is
        nothing recorded to tell them apart. Measured which side the landing
        floor should land on: sweeping mutations of this same leg for the
        ordinary path showed an absolute floor is silently reintroducible
        with a green suite, so this is not free of that risk either — the
        difference is this constant is the user's own switch lines (the
        peer's effective threshold — its per-account override, else
        `settings.threshold` — and `settings.weekly_threshold`), not a
        hardcoded number, so a
        user's OWN policy decides how conservative the hold is, and it moves
        when they change it (pinned directly, below). Deliberately MORE
        conservative than the ordinary path below: a peer sitting at 4 points
        held through the whole walk that broke a bare dominance leg, with no
        upper bound short of the peer crossing the threshold itself OR its
        binding reset pulling meaningfully ahead of the active's. Bounded,
        not permanent — at-limit still escapes untouched
        (`_no_return_account` scopes this trigger out entirely), and the
        recovery leg means the bound is no longer just "the active reaches
        its own hard limit": a peer that resets first releases the hold on
        its own schedule, without the active ever needing to burn down to it.

        THE ORDINARY PATH HAS A REAL BASELINE (`leftHeadroom` is a number,
        not null), so it gets three legs, checked in this order, each with
        the margin its axis already uses. Burn cannot manufacture any of
        them: headroom rises only when a window rolls over, the ratio needs
        the active to lose more than half its remaining headroom AND clear
        an extra `SPENT_HEADROOM_PCT` on top, and the binding reset moves
        nearer only when a nearer window starts binding.

          dominance   `> active x HORIZON_HEADROOM_RATIO + SPENT_HEADROOM_PCT`
                      against the ACTIVE. A peer moved AWAY from for a reason
                      other than headroom (e.g. consume-first's reset
                      ordering) can dominate the active from the moment it
                      was left, and self-improvement against its own
                      departure baseline never fires for an account that had
                      nothing to improve on. The `+SPENT_HEADROOM_PCT` on top
                      of the bare ratio is what the bare ratio misses:
                      measured on this branch's own flap fleet (peer frozen
                      4.0 pts, active burning 98.0% -> 98.4%), it flips
                      true at active=1.8 pts purely because the active kept
                      burning; the same walk with the margin added stays
                      false through active=1.6 and only opens once the active
                      is down to a genuine sliver (`x < 0.5`), which is the
                      at-limit escape's territory, not a return worth calling
                      anti-flap. `test_a_burn_walk_never_returns_to_what_it_
                      left` still settles with the margin in place — it makes
                      the boundary harder to cross, not impossible.
          headroom    `+SPENT_HEADROOM_PCT` against the DEPARTURE baseline
                      — below that an edge is under two poll intervals, the
                      same reason the spent band exists.
          recovery    `-RECOVERY_HYSTERESIS_S` against the DEPARTURE
                      baseline — the same margin the recovery axis ranks by
                      one gate later.

        NO SNAPSHOT MEANS RELEASE. State written before this field existed, or
        by a switch that never recorded one, carries no evidence either way —
        and of the two failure modes the permanent proactive lockout is the
        worse one, because it is persisted and survives a restart and a week of
        wall clock. Absence of evidence releases. This only gates the
        proactive/consume-first return; `_no_return_account` scopes at-limit
        and failover out of the bar by design, so either trigger still
        escapes the account untouched, and the next successful switch
        overwrites the snapshot outright.
        """
        if thresholds is None:
            thresholds = ThresholdMap({}, settings.threshold)
        came_from = state.get("lastSwitchFrom")
        if came_from is None:
            # Unreachable through `_no_return_account`, the only caller: it
            # returns `None` at its own `came_from is None` check before
            # `recovered` is ever read. Kept `True` (not load-bearing) so a
            # future direct caller gets "no evidence, release" rather than a
            # silent hold.
            return True
        barred = str(came_from)
        if "leftHeadroom" not in state:
            return True          # pre-upgrade record: genuinely no evidence
        h = headroom.get(barred)
        left_headroom = state.get("leftHeadroom")
        left_recovery = state.get("leftRecoveryAt")
        # A `consume-first` departure can ALSO write (None, None) -- the
        # same shape a real failover writes -- whenever the phase-2 refetch's
        # active row is unmeasurable for headroom but still has a known
        # weekly reset (the split shape `oauth.
        # build_usage_result` emits for `utilization: null` plus a
        # `resets_at`). Inferring "failover" from the two nulls then ran the
        # more permissive failover legs (landing floor + recovery-only) on
        # what was really an ordinary departure -- reachable on 32%+ of
        # swept fleets, both directions. `leftTrigger` records the actual
        # trigger so this never has to guess again; a record written before
        # this field existed has no such key, so fall back to the old
        # two-null inference for it (unchanged behaviour for pre-upgrade
        # state).
        left_trigger = state.get("leftTrigger")
        is_failover_snapshot = (
            left_trigger == "failover"
            if left_trigger is not None
            else (left_headroom is None and left_recovery is None)
        )
        if is_failover_snapshot:
            # Failover: real departure, severity unmeasured at the time --
            # not absence of evidence, and there is no baseline to diff
            # against (that is exactly what "unmeasured" means), so this
            # cannot use the active's HEADROOM at all -- see docstring for
            # why reading the active's headroom here is wrong, and the walk
            # that proved it. Two legs, both read-only against CURRENT state
            # (no departure baseline exists to diff against):
            #
            #   landing   `not peer.over` -- under every one of its own
            #             lines: would the ranking accept this peer as a
            #             landing spot right now (the landing gate in
            #             `_rank_candidates`)?
            #   recovery  the peer's binding reset is meaningfully sooner
            #             than the ACTIVE's binding reset -- the same axis
            #             `_recovery_is_useful` switches to once headroom
            #             stops being informative. Needed because `landing`
            #             is the exact complement of `_every_account_above_
            #             threshold`: whenever the fleet is all-spent,
            #             `landing` is unsatisfiable by construction, no
            #             matter how soon the peer's own
            #             window resets, and that regime is precisely where
            #             the recovery axis is the one the engine trusts.
            #
            # Burn cannot fake the recovery leg: a reset moves nearer only
            # when a nearer window starts binding, never as a side effect
            # of the active spending down -- the failure mode a bare
            # dominance leg has, guarded directly in the mutation table.
            peer = self._binding(usage.get(barred), settings, thresholds[barred])
            if peer is not None and not peer.over:
                return True
            peer_recovery_ts = _binding_recovery_ts(
                usage.get(barred),
                self._models,
                now,
                threshold=thresholds[barred],
                weekly_threshold=settings.weekly_threshold,
                scale=settings.threshold,
            )
            active_recovery_ts = _binding_recovery_ts(
                usage.get(current),
                self._models,
                now,
                threshold=thresholds[current],
                weekly_threshold=settings.weekly_threshold,
                scale=settings.threshold,
            )
            # The active's recovery must be a REAL measurement, not merely
            # "larger" -- `_binding_recovery_ts` returns `inf` for both
            # "never resets" and "we do not know" (no windows, no
            # `resets_at`, or a stale/past `resets_at`). Reading `inf` as
            # "never" here made `peer < inf - HYST` true for ANY finite
            # peer reset, releasing onto a peer arbitrarily far out on no
            # evidence. `math.isfinite` requires the active to have a
            # genuine, known reset before the comparison even runs --
            # unknown holds, exactly like unreadable already does on the
            # headroom axis.
            #
            # But two of the five `inf` states are ordinary shapes for an
            # active that is plainly alive and burning -- a `pct` reported
            # with no `resets_at`, or a `resets_at` already elapsed -- not
            # unknowns. Reading all five as "unknown, hold" pins the engine
            # on a near-spent active for up to a full window even when the
            # peer is back within `RECOVERY_HORIZON_S`, the
            # same constant this PR already uses for "near enough to
            # matter" (`_recovery_is_useful`). Requiring EITHER a known
            # active reset OR a peer inside that horizon keeps `isfinite`'s
            # intended release (a known active vs. an arbitrarily-far peer
            # still needs `isfinite`) while letting a near peer through
            # regardless of why the active's own reset reads `inf`.
            return (
                (
                    math.isfinite(active_recovery_ts)
                    or peer_recovery_ts - now <= RECOVERY_HORIZON_S
                )
                and peer_recovery_ts < active_recovery_ts - RECOVERY_HYSTERESIS_S
            )
        # Dominance over the ACTIVE, only reached once a real baseline is
        # confirmed to exist above -- a peer that was already miles ahead of
        # the active at departure (moved for a DIFFERENT reason -- e.g.
        # consume-first's reset ordering, not headroom) never "improves" on
        # its own baseline and would stall on self-improvement alone despite
        # dominating throughout.
        #
        # `active_headroom is None` means "we could not read the active this
        # tick" -- reachable through the consume-first two-phase commit,
        # which reassigns `active_headroom` from a fresh
        # refetch without re-classifying the trigger. That is a DIFFERENT
        # state from "readable, but does not dominate" and must not answer
        # the same way: fall back to the landing-eligible test the failover
        # branch above uses when IT has no baseline to compare against
        # either, rather than silently treating "unreadable" as "no
        # dominance".
        #
        # DEFENSIVE, not currently outcome-changing: measured exhaustively,
        # `active_headroom=None` on this path closes
        # BOTH of `_rank_candidates`'s gates before this leg is ever asked
        # (`_every_account_above_threshold` is False on a None active, and
        # the consume-first `active_reset_ts` gate is None too), so no
        # fleet shape has been found where this branch changes a `tick()`
        # outcome. Kept because the call IS reachable (confirmed via the
        # phase-2 refetch) and a future change to those gates could make it
        # live without anyone revisiting this function -- silently reading
        # None as "no dominance" would then be exactly the bug the
        # unreadable-active fallback was added for.
        if h is not None:
            if active_headroom is not None:
                if h > active_headroom * HORIZON_HEADROOM_RATIO + SPENT_HEADROOM_PCT:
                    return True
            else:
                peer = self._binding(
                    usage.get(barred), settings, thresholds[barred]
                )
                if peer is not None and not peer.over:
                    return True
        if (
            isinstance(left_headroom, (int, float))
            and h is not None
            and h >= min(left_headroom + SPENT_HEADROOM_PCT, 100.0)
        ):
            return True
        # `None` is the JSON-safe spelling of "unknown or already past", which
        # `_binding_recovery_ts` returns as `inf`: an account nobody can
        # schedule around. Moving off it onto a real reset IS the improvement.
        was = left_recovery if isinstance(left_recovery, (int, float)) else float("inf")
        return (
            _binding_recovery_ts(
                usage.get(barred),
                self._models,
                now,
                threshold=thresholds[barred],
                weekly_threshold=settings.weekly_threshold,
                scale=settings.threshold,
            )
            < was - RECOVERY_HYSTERESIS_S
        )

    def _rank_candidates(
        self,
        *,
        trigger: str,
        consume_first: bool,
        oauth_candidates: list[str],
        no_return: str | None,
        usage: dict[str, dict | str | None],
        headroom: dict[str, float | None],
        current: str,
        active_headroom: float | None,
        settings: AutoSwitchSettings,
        now: float,
        # See `_no_return_account`: optional, defaulting to the global line
        # for every account, so a caller without per-account context behaves
        # exactly as this function did before per-account thresholds existed.
        thresholds: Mapping[str, float] | None = None,
        # consume-first window capacity per account (window_capacity.py);
        # None = soonest weekly reset only, exactly as before the rule.
        capacity: Mapping[str, AccountCapacity] | None = None,
        # The readings before any line lowering. Whether the whole fleet is
        # above its lines, and the regime that follows, is about real room.
        real_usage: dict[str, dict | str | None] | None = None,
    ) -> tuple[list[str], bool, float | None]:
        """Filter and rank OAuth candidates for this tick's trigger.

        Returns ``(ordered, any_known, active_reset_ts)``. Pure — no emits,
        no state writes — so the consume-first two-phase commit can run it
        twice per tick: on the stored snapshot to decide provisionally, then
        on the escalated refetch to re-verify before switching.

        With ``capacity`` (consume-first, autoswitch.windowCapacity on), an
        account whose weekly quota would expire unused qualifies for a
        below-threshold move and sorts first
        (``window_capacity.consume_first_qualifies`` /
        ``capacity_sort_key``); the all-above regime ignores it.
        """
        if thresholds is None:
            thresholds = ThresholdMap({}, settings.threshold)
        # consume-first ranks by soonest weekly reset; a proactive (below-
        # threshold) target must reset strictly sooner than where we are.
        active_reset_ts = (
            _seven_day_reset_ts(usage.get(current), now) if consume_first else None
        )
        # When NOTHING is below the threshold — the active account and every
        # candidate all in the 90s — "land somewhere healthy" has no answer,
        # and holding out for one costs the user the session. Sitting still
        # means burning the active account to 100% and taking a hard limit,
        # with the peer that resets in 8 minutes never tried. So in that state
        # the goal changes from "most headroom" to "soonest back": move to
        # whichever account recovers first and keep working through its reset.
        #
        # Deliberately narrow. It engages only when every measured OAuth
        # account is at/over the threshold, so a single healthy peer still
        # wins the normal way, and RECOVERY_HYSTERESIS_S below replaces the
        # percentage-point margin so two accounts in the 90s cannot ping-pong.
        # One binding window per account under THIS snapshot's lines — the
        # consume-first phase-2 refetch hands in fresh `usage`, so nothing the
        # trigger computed is reused here.
        bindings = {
            num: self._binding(usage.get(num), settings, thresholds[num])
            for num in (*oauth_candidates, current)
        }
        active_binding = bindings[current]
        # Policy headroom against the active's own lines, for the hysteresis
        # gate and the sort keys below; raw when it reports no window.
        active_lh = (
            active_binding.line_headroom
            if active_binding is not None
            else active_headroom
        )
        all_above = _every_account_above_threshold(
            oauth_candidates,
            {num: (b.over if b is not None else None) for num, b in bindings.items()},
            active_binding.over if active_binding is not None else None,
        )
        if all_above and real_usage is not None and real_usage is not usage:
            real_bindings = {
                num: self._binding(real_usage.get(num), settings, thresholds[num])
                for num in (*oauth_candidates, current)
            }
            real_active = real_bindings[current]
            all_above = _every_account_above_threshold(
                oauth_candidates,
                {n: (b.over if b is not None else None) for n, b in real_bindings.items()},
                real_active.over if real_active is not None else None,
            )
            if all_above:
                # Truly nothing below a line: choose on the real numbers.
                usage = real_usage
                headroom = _headroom_by_account(usage, self._models)
                active_headroom = headroom.get(current)
                bindings = real_bindings
                active_binding = real_active
                active_lh = (
                    active_binding.line_headroom
                    if active_binding is not None
                    else active_headroom
                )
        # "Is anything worth having?" — the most headroom any candidate with a
        # READABLE row offers. Two exclusions and no others:
        #
        # Unknown headrooms are skipped rather than counted as zero. A row we
        # cannot read is not evidence of an empty account — measured, one
        # sentinel row (expired token, locked keychain) made `all(...)` False
        # forever and parked the engine on the account resetting LAST.
        #
        # Nothing else is filtered, INCLUDING the no-return bar. An earlier
        # version of this comment claimed it was "scoped to choosable
        # candidates"; the code below has never done that and the two
        # paragraphs contradicted each other. Leaving the barred account in is
        # deliberate: this answers whether the FLEET has quota, and the bar is
        # about which account to move to, not about what exists. A peer just
        # above SPENT_HEADROOM_PCT can therefore turn the spent check off while
        # being unchoosable itself — the band is (SPENT_HEADROOM_PCT, active x
        # RATIO], up to 3 points wide at the defaults, and the one-way fallback
        # below is what stops that band parking the engine. A ratio floor used
        # to sit here too and inverted monotonicity; removing it is what let
        # the fallback do the job.
        best_candidate_headroom = max(
            (h for h in map(headroom.get, oauth_candidates) if h is not None),
            default=0.0,
        )
        active_recovery_ts = (
            _binding_recovery_ts(
                usage.get(current),
                self._models,
                now,
                threshold=thresholds[current],
                weekly_threshold=settings.weekly_threshold,
                scale=settings.threshold,
            )
            if all_above
            else 0.0  # unread unless all_above; never a live sentinel
        )

        qualifying: list[tuple[tuple, str]] = []
        fallback: list[tuple[tuple, str]] = []
        any_known = False
        for num in oauth_candidates:
            h = headroom.get(num)
            if h is None:
                continue
            any_known = True          # it EXISTS and is readable either way
            if h <= 0:
                continue  # itself at its limit — never a target
            if num == no_return:
                continue  # the account we just left; see _no_return_account
            binding = bindings[num]
            # Policy headroom against the candidate's own lines, and whether
            # any of them is reached; raw `h` / the single line when it
            # reports no window (a readable headroom rules that out).
            lh = binding.line_headroom if binding is not None else h
            over = (
                binding.over
                if binding is not None
                else (100.0 - h) >= thresholds[num]
            )
            reset_ts = (
                _seven_day_reset_ts(usage.get(num), now) if consume_first else None
            )
            recovery_ts = (
                _binding_recovery_ts(
                    usage.get(num),
                    self._models,
                    now,
                    threshold=thresholds[num],
                    weekly_threshold=settings.weekly_threshold,
                    scale=settings.threshold,
                )
                if all_above
                else 0.0
            )
            if trigger in ("proactive", "consume-first"):
                # Landing must be healthy: an account at/over any of its own
                # lines would re-trigger on the very next tick. At-limit and
                # failover are escapes that skip this whole block — any account
                # with real headroom beats a blocked or dead one.
                if over and not all_above:
                    continue
                if all_above:
                    # Checked before the strategies, because with nothing below
                    # the threshold the strategy question is moot: consume-first
                    # exists to spend perishable WEEKLY quota, and every account
                    # here is blocked on a window that returns in minutes. Both
                    # strategies want the same thing — the account that can work
                    # again first — so both take this gate and the matching key
                    # below. (Ordering matters: `if consume_first` catching
                    # first filtered on weekly ordering while the key sorted on
                    # binding recovery, two different axes, and left
                    # consume-first users with no anti-flap guard at all.)
                    #
                    # WHICH AXIS is decided per candidate, in one place — see
                    # _recovery_is_useful for the four holes that came from
                    # deciding it once, globally, from four scattered gates.
                    # Set and read under the same `all_above and trigger`
                    # condition, so it is always assigned before the key below.
                    by_recovery = _recovery_is_useful(
                        recovery_ts,
                        active_recovery_ts,
                        active_headroom or 0.0,
                        best_candidate_headroom,
                        now,
                    )
                    if by_recovery:
                        # Hysteresis on the axis we actually rank by. It bounds
                        # the flap RATE rather than making a reverse move
                        # impossible: the target must come back meaningfully
                        # sooner than where we are.
                        if recovery_ts >= active_recovery_ts - RECOVERY_HYSTERESIS_S:
                            continue
                    else:
                        # Headroom axis, with a RATIO margin. Also a rate bound,
                        # not impossibility — headroom moves, so a target that
                        # burns down to a quarter of what it beat can qualify
                        # in reverse. That takes a 4x relative burn instead of
                        # the one point a strictly-greater test would need.
                        if h < (active_headroom or 0.0) * HORIZON_HEADROOM_RATIO:
                            if (
                                (active_headroom or 0.0) <= SPENT_HEADROOM_PCT
                                and h >= (active_headroom or 0.0)
                                and recovery_ts
                                < active_recovery_ts - RECOVERY_HYSTERESIS_S
                            ):
                                fallback.append(((0, recovery_ts, -h), num))
                            continue
                elif consume_first:
                    # Purely proactive on reset ordering: below the threshold,
                    # only move to accounts whose weekly window resets sooner
                    # than the active one (above the threshold we must move, so
                    # any healthy account qualifies and the sort picks soonest).
                    if trigger == "consume-first":
                        if capacity is not None:
                            # Window capacity: an at-risk account goes
                            # first, an at-risk active with room holds.
                            if not wcap.consume_first_qualifies(
                                capacity.get(num),
                                capacity.get(current),
                                reset_ts,
                                active_reset_ts,
                            ):
                                continue
                        elif (
                            reset_ts is None
                            or active_reset_ts is None
                            or reset_ts >= active_reset_ts
                        ):
                            continue
                elif active_headroom is not None:
                    # best: the candidate must beat the active account by the
                    # full hysteresis margin (a one-way move like 99%→89%
                    # qualifies; near-line pairs can't flap back). Measured in
                    # policy headroom, so a 7d 93% candidate under a 97 line
                    # beats a 5h 95% active under 85 — raw headroom (7 vs 5)
                    # would park on the account about to hit its limit.
                    if lh - active_lh < settings.hysteresis_pct:
                        continue
            if all_above and trigger in ("proactive", "consume-first"):
                # Ranked on the axis its own gate decided, and TIERED so the two
                # stay comparable: a candidate returning inside the horizon
                # beats one that does not, whatever its headroom. Untiered, the
                # two key shapes were compared elementwise — a raw headroom
                # against an epoch timestamp — and headroom won on magnitude
                # alone. Falling through to the weekly key instead split the
                # filter and the sort across two axes, picking the candidate
                # with LESS headroom whenever its weekly reset was sooner.
                #
                # Scoped to the SAME triggers as the gate above: at-limit and
                # failover skip that gate deliberately, because there we are
                # escaping a dead account rather than optimising a return time.
                # `recovery_ts` in BOTH tiers. Tier 1 hard-coded 0.0 there,
                # which threw away a fact already in hand: two peers with equal
                # headroom past the horizon then tied, and the tie fell through
                # to sequence order. Measured — active 4 pts/300h, two peers
                # 8 pts each, one returning in 5h and one in 500h: base picks
                # the 5h account whichever slot it occupies, this branch picked
                # whichever came first in the list. Headroom still decides
                # first within the tier; the reset only breaks its ties, where
                # sooner is plainly better than lower slot number.
                key: tuple = (
                    (0, recovery_ts, -h) if by_recovery else (1, -h, recovery_ts)
                )
            elif consume_first and capacity is not None:
                # At-risk accounts with room first (soonest expiring 5h
                # window, then soonest 7d reset); then the key below.
                key = wcap.capacity_sort_key(capacity.get(num), reset_ts, lh)
            elif consume_first:
                # Soonest weekly reset first (unknown resets sort last), most
                # policy headroom breaks ties, then sequence order.
                key = (reset_ts if reset_ts is not None else float("inf"), -lh)
            else:
                key = (-lh,)
            if trigger in _ESCAPE_TRIGGERS:
                key = (escape_room_tier(h), *key)
            qualifying.append((key, num))
        # Ascending by the strategy's key; list order (sequence order) breaks ties.
        qualifying = qualifying or fallback
        qualifying.sort(key=lambda t: t[0])
        return [num for _, num in qualifying], any_known, active_reset_ts

    # -- adaptive usage scheduling ---------------------------------------------

    def _collect_scheduled_usage(
        self,
        current: str,
        quarantined: set[str] = frozenset(),
        *,
        threshold: float | None = None,
        weekly_threshold: float | None = None,
    ) -> tuple[dict, dict[str, dict | str | None], dict[str, float | None]]:
        """Two-phase usage collection with an O(1) baseline.

        Phase A fetches the active account (when its persisted poll plan says
        it is due — poll_policy's urgent mode is what tightens that cadence
        near the band) plus ONE due candidate (the one with the stalest data
        — never-fetched first, then oldest fetch); everyone else is served
        from the usage store. Phase B refetches ALL candidates and recomputes
        before any switch decision when a switch could be near: one of the
        active account's windows within ``ESCALATION_MARGIN_PCT`` of its own
        switch line, or active usage unknown (failover must not run on stale
        candidate data).
        At-limit and ordinary unknown-usage failover selection never runs on
        the pre-escalation snapshot — those triggers imply the escalation
        condition (the deliberate exception: an owned-and-expired active is
        excluded above, so a post-idle-hold failover can run without
        escalating). The consume-first trigger can fire outside the
        escalation band, and so can proactive on a lowered burn or spread
        line, so they instead decide *provisionally* on the stored
        snapshot and, only when a switch would fire, re-runs an escalated
        collection and re-verifies the choice in ``_tick_inner`` (two-phase
        commit), plus a per-target ``UsageEntry.fresh`` gate before
        performing.

        Stalest-first needs no rotation cursor: it reads the persisted store,
        so the loop and cron-driven ``--once`` runs schedule identically.
        Backoff (``backoffUntil``) is enforced by the collector even for the
        active account — a Retry-After must never be defeated — and during an
        idle-hold no candidate is polled at all (slow crawl for everything).
        Adapted cadences are persisted by the collector itself after each
        fetch (shared with every other surface), not by the engine.

        Returns ``(entries, usage, headroom)`` where ``usage`` carries
        decision values and ``headroom`` the derived headroom per account.
        """
        now = self.clock()
        # The tick's collection time: window capacity is computed against it
        # (one clock read per tick decision, see `_update_window_capacity`).
        self._collected_at = now
        # Quarantined accounts can never be switch targets, so spending the
        # single alternate poll slot (or an escalation fetch) on one is wasted.
        candidates = [
            n
            for n in self.switcher.switchable_account_numbers()
            if n != current and n not in quarantined
        ]

        pre = self.switcher.usage_entries_by_account(fetch=set())
        plan: set[str] = set()
        active_pre = pre.get(current)
        # The active account is nominated when never fetched, poll-due per its
        # persisted plan, or (no plan yet) past the normal cadence floor. The
        # collector's reserve() honors due-ness even inside the serve TTL, so
        # an urgent plan (60s while burning near the band) actually fetches.
        # A candidate-style plan (slower than any active plan can be) left
        # over from a role change the switcher never saw (e.g. a manual
        # login) is overridden past the active age cap. Exhausted accounts
        # carry their own bounded plan and become due normally.
        stale_candidate_plan = (
            active_pre is not None
            and active_pre.age_s is not None
            and active_pre.age_s >= poll_policy.ACTIVE_MAX_INTERVAL_S
            and (active_pre.poll_interval_s or 0.0)
            > poll_policy.ACTIVE_MAX_INTERVAL_S
            and (binding_pct(active_pre.last_good, self._models) or 0.0) < 100.0
        )
        overslept_plan = (
            active_pre is not None
            and plan_oversleeps_interval(active_pre, now)
        )
        if (
            active_pre is None
            or active_pre.age_s is None
            or stale_candidate_plan
            or overslept_plan
            or (
                active_pre.next_poll_at is not None
                and now >= active_pre.next_poll_at
            )
            or (
                active_pre.next_poll_at is None
                and active_pre.age_s >= poll_policy.MIN_INTERVAL_S
            )
        ):
            plan.add(current)
        if self._idle_hold_since is None:
            pick = due_candidate(candidates, pre, now)
            if pick is not None:
                plan.add(pick)
        entries = self.switcher.usage_entries_by_account(
            fetch=plan,
            # A candidate-style plan on the active slot is deliberately
            # overridden after the active age cap; every other baseline
            # nomination preserves a valid future plan under the store lock.
            scheduled=not stale_candidate_plan,
        )
        usage = {num: entry.decision_value() for num, entry in entries.items()}

        active_value = usage.get(current)
        active_headroom = oauth.account_headroom(
            active_value if isinstance(active_value, dict) else None, self._models
        )
        # Unknown only because a window reset since the reading (see
        # UsageEntry.unrolled): the tick holds on the windows that did not
        # reset, so only their nearness to a line calls for escalation.
        active_entry = entries.get(current)
        held = (
            active_entry.unrolled
            if active_value is None and active_entry is not None
            else None
        )
        line_value = active_value if isinstance(active_value, dict) else held
        # The caller's tick-snapshotted lines, so one tick fetches and decides
        # on the same values even if apply_threshold() lands mid-tick. No
        # threshold means "the engine's own" for BOTH lines: None is a legal
        # weekly value, so it cannot mean "not passed".
        if threshold is None:
            threshold = self.settings.threshold
            weekly_threshold = self.settings.weekly_threshold
        # Any window of the active within the margin of ITS OWN line: a 5h
        # window closing on its line under a flat, higher weekly window is a
        # switch that is near, whatever the binding max says. With one line
        # this is exactly "binding utilization within the margin".
        near_a_line = any(
            pct >= window_line(label, threshold, weekly_threshold) - ESCALATION_MARGIN_PCT
            for label, pct, _ in oauth.relevant_windows(line_value, self._models)
        )
        escalate = bool(candidates) and (
            (
                active_headroom is None
                and active_value != USAGE_TOKEN_EXPIRED
                and held is None
            )
            or near_a_line
        )
        self._collect_escalated = escalate
        if escalate:
            escalation_fetch = {current, *candidates}
            # Escalation may beat ordinary candidate plans to obtain a fresh
            # switch decision, but a decision-trusted exhausted row cannot be
            # a target. Preserve any wider post-429 plan instead of refetching
            # that token at the bounded all-exhausted wake cadence.
            for num in tuple(escalation_fetch):
                entry = entries.get(num)
                value = usage.get(num)
                planned_headroom = oauth.account_headroom(
                    value if isinstance(value, dict) else None, self._models
                )
                if (
                    entry is not None
                    and entry.next_poll_at is not None
                    and now < entry.next_poll_at
                    and (entry.poll_interval_s or 0.0)
                    > poll_policy.EXHAUSTED_INTERVAL_S
                    and planned_headroom is not None
                    and planned_headroom <= 0
                ):
                    escalation_fetch.remove(num)
            entries = self.switcher.usage_entries_by_account(
                fetch=escalation_fetch
            )
            usage = {num: entry.decision_value() for num, entry in entries.items()}

        headroom = _headroom_by_account(usage, self._models)
        return entries, usage, headroom

    def _perform(
        self,
        number: str,
        email: str,
        trigger: str,
        left: tuple[float | None, float],
        *,
        capacity_note: dict | None = None,
    ) -> TickOutcome:
        if self.dry_run:
            current = self.switcher.current_account_number()
            current_email = self.switcher.account_email(current) if current else ""
            self._emit(
                SwitchEvent(
                    trigger=trigger,
                    from_ref=_ref(current, current_email) if current else None,
                    to_ref=_ref(number, email),
                    dry_run=True,
                    to_label=self._account_label(number),
                    capacity=capacity_note,
                )
            )
            return TickOutcome.SWITCHED

        # Hold the state lock across the whole recheck -> switch -> record
        # sequence so two concurrent engines (loop + cron --once) make one
        # serialized decision: the loser re-reads the winner's lastSwitchAt
        # and backs off instead of double-switching. No deadlock cycle: the
        # switch path (cswap FileLock + Claude Code locks) never takes the
        # state lock.
        with self._state_lock():
            state = self._read_state()
            if (
                trigger in _COOLDOWN_TRIGGERS
                and not (trigger == "proactive" and self._burn_escape)
                and self._in_cooldown(state)
            ):
                self._emit(NoSwitchEvent(reason="cooldown"))
                return TickOutcome.NO_ACTION
            # The user may have switched by hand since this tick decided:
            # its choice was made for another account, so drop it (any
            # trigger; the next tick decides again).
            held = self.switcher.current_account_number()
            if self._tick_current is not _UNSET and held != self._tick_current:
                self._emit_active_changed(
                    f"active account changed to #{held} during this tick"
                )
                return TickOutcome.NO_ACTION
            # A pause set since the tick read it (`cswap auto --pause` while
            # this tick ranked and freshened) stops what it would have.
            if self._pause_blocks(trigger, held):
                self._emit(
                    NoSwitchEvent(
                        reason="paused", detail=_pause_detail(self._paused_until)
                    )
                )
                return TickOutcome.NO_ACTION
            if (
                self._hold_blocks(trigger, self.settings)
                and held
                and self._manual_hold_until(held)
            ):
                self._emit_manual_hold(held)
                return TickOutcome.NO_ACTION
            # A chat may have started a turn while the target was freshened.
            if self._wait_for_idle(state):
                return TickOutcome.NO_ACTION

            # The switcher's switch path records the history line and starts
            # onSwitchCommand (once) with this trigger and this tick's
            # command — the engine never runs the hook itself.
            # expected_from: a manual switch landing while switch_to reads
            # the target is checked again under the account lock, so this
            # switch does not undo it (the switcher skips, "active-changed").
            result = self.switcher.switch_to(
                number,
                json_output=True,
                trigger=trigger,
                on_switch_command=self.settings.on_switch_command,
                expected_from=str(held) if held else None,
            )
            if result and result.get("reason") == "active-changed":
                # The user's own switch is the newest now: its hold applies
                # from the next tick.
                self._emit_active_changed(result.get("message", ""))
                return TickOutcome.NO_ACTION
            if not result or not result.get("switched"):
                self._emit(
                    NoSwitchEvent(
                        reason="already-active",
                        detail=(result or {}).get("reason", ""),
                    )
                )
                return TickOutcome.NO_ACTION

            state["schemaVersion"] = STATE_SCHEMA_VERSION
            state["lastSwitchAt"] = self.clock()
            state["lastSwitchTo"] = number
            # WHERE we came from, so the next tick can refuse to undo this,
            # and WHAT IT LOOKED LIKE, so that refusal has a release that burn
            # cannot fake. See `_left_account_recovered` for why the present
            # state alone cannot supply one. `inf` is stored as null: it is not
            # portable JSON, and every other reader of this file would have to
            # learn about it.
            state["lastSwitchFrom"] = (result.get("from") or {}).get("number")
            state["leftHeadroom"], recovery = left
            state["leftRecoveryAt"] = None if recovery == float("inf") else recovery
            # A `consume-first` phase-2 refetch can write the SAME (None,
            # None) shape a `failover` departure writes, whenever the
            # refetched active row has a `pct` but is otherwise unmeasurable
            # in the same tick its weekly reset is known --
            # `account_headroom` needs a numeric `pct`, `_seven_day_reset_ts`
            # needs only `resets_at`. Inferring the trigger from the two
            # nulls then runs the wrong legs. Record it directly so the
            # reader never has to guess.
            state["leftTrigger"] = trigger
            for key in _WAIT_KEYS:
                state.pop(key, None)
            self._idle_waits = {}
            atomic_write_json(self.state_path, state)

        self._emit(
            SwitchEvent(
                trigger=trigger,
                from_ref=result.get("from"),
                to_ref=result.get("to"),
                warnings=result.get("warnings", []),
                to_label=self._account_label(number),
                capacity=capacity_note,
            )
        )
        return TickOutcome.SWITCHED

    # -- helpers --------------------------------------------------------------

    def _emit_active_changed(self, detail: str) -> None:
        self._emit(NoSwitchEvent(reason="active-changed", detail=detail))

    def _pause_blocks(self, trigger: str, current: str | None) -> bool:
        """The pause as in force now (settings.json read again), and whether
        it stops ``trigger``: a full pause stops everything; one that still
        switches at the limit lets through only a limit escape, not a
        failover for usage that is merely unreadable, and nothing off an API
        key (it has no limit to reach)."""
        self._paused_until = self._current_pause()
        if self._paused_until is None:
            return False
        if not self._pause_at_limit or trigger not in _ESCAPE_TRIGGERS:
            return True
        if trigger == "failover" and not self._failover_at_wall:
            return True
        return bool(current) and (
            self.switcher.account_kind_for(current) == "api_key"
        )

    def _binding(
        self, value: dict | str | None, settings: AutoSwitchSettings, line: float
    ) -> BindingWindow | None:
        """The window binding this account under the tick's lines (see
        ``lines.binding_window``), or None when it reports no window. ``line``
        is the account's effective threshold from the tick's map. Reads
        only ``self._models`` and the ``settings`` it is handed, never
        ``self.settings``: a tick snapshots its settings once, and the ranking
        helpers are exercised directly on bare engines."""
        return binding_window(
            oauth.relevant_windows(
                value if isinstance(value, dict) else None, self._models
            ),
            line,
            settings.weekly_threshold,
            scale=settings.threshold,
        )

    def _in_cooldown(self, state: dict) -> bool:
        last = state.get("lastSwitchAt")
        if not isinstance(last, (int, float)):
            return False
        return (self.clock() - last) < self.settings.cooldown_seconds

    def _manual_hold_until(self, current) -> float | None:
        """When the newest switch was the user's own onto ``current``, the
        end of its hold (``manual_hold_seconds``) while that is still ahead;
        else None. A later automatic switch is newer, so it ends the hold,
        and so does ``cswap auto --release-hold``."""
        hold = self.settings.manual_hold_seconds
        if not hold or hold <= 0:
            return None
        history = read_history(self.switcher.backup_dir, limit=HOLD_HISTORY_LINES)
        if not history:
            return None
        return manual_hold_end(
            history, current, hold, self.clock(),
            released_at=self._read_state().get("holdReleasedAt"),
        )

    def _hold_blocks(self, trigger: str, settings: AutoSwitchSettings) -> bool:
        """Whether a manual hold keeps ``trigger`` from moving. The voluntary
        moves wait (consume-first, reserve-return, schedule, a spread round);
        a departure over the account's own line (max, weekly or burn-rate)
        goes unless ``manualHoldRespectsLine`` is off. Escapes never wait."""
        if trigger not in _COOLDOWN_TRIGGERS:
            return False
        return not (
            trigger == "proactive"
            and self._line_crossed
            and settings.manual_hold_respects_line
        )

    def _note_line_crossed(
        self,
        current: str,
        real_value: dict | str | None,
        policy: PolicyTable | None,
        thresholds: ThresholdMap,
        settings: AutoSwitchSettings,
    ) -> None:
        """Set ``_line_crossed`` (the active account is over its own line on
        its own rate: max, weekly or burn-rate, spread rounds and carried
        rates aside) and ``_line_crossed_note`` (then, the real reading
        against that line, for a hold that keeps it anyway). ``policy`` only
        for an account with its own limits: its max5h/max7d are its lines."""
        self._line_crossed = False
        self._line_crossed_note = None
        value = self._line_value
        over: tuple[str, float] | None = None
        if policy is not None:
            crossed = self._policy_statuses(
                policy, [current], {current: value}, thresholds
            )[current].blocked
            five, seven = self._window_limits(current, policy, thresholds, settings)
            for key, label, limit in (
                ("five_hour", oauth.FIVE_HOUR_LABEL, five), ("seven_day", "7d", seven)
            ):
                w = value.get(key) if isinstance(value, dict) else None
                pct = w.get("pct") if isinstance(w, dict) else None
                if isinstance(pct, (int, float)) and pct >= limit:
                    over = (label, limit)
                    break
        else:
            own = self._binding(value, settings, thresholds[current])
            crossed = own is not None and own.over
            if crossed:
                over = (own.label, own.line)
        self._line_crossed = crossed or self._own_burn_escape
        if not self._line_crossed or over is None:
            return
        label, limit = over
        real = next(
            (
                pct
                for name, pct, _ in oauth.relevant_windows(
                    real_value if isinstance(real_value, dict) else None,
                    self._models,
                )
                if name == label
            ),
            None,
        )
        if real is None:
            return
        line = limit - self._line_margins.get(label, 0.0)
        self._line_crossed_note = {
            "window": label,
            "pct": round(real, 2),
            "line": round(line, 2),
        }

    def _emit_manual_hold(self, current) -> None:
        end = self._manual_hold_until(current)
        stamp = time.strftime("%H:%M", time.localtime(end)) if end else "?"
        detail = f"switched by hand; staying on #{current} until {stamp}"
        note = self._line_crossed_note
        if note is not None:
            detail += (
                f"; line crossed: {note['window']} {pct_label(note['pct'])}%"
                f" ≥ {pct_label(note['line'])}%"
            )
        self._emit(
            NoSwitchEvent(reason="manual-hold", detail=detail, line_crossed=note)
        )

    # -- waiting for idle chats (autoswitch.waitForIdle) -----------------------

    def _idle_terms_for(
        self,
        trigger: str,
        current: str,
        entry: object,
        quarantined: set[str],
        usage: dict[str, dict | str | None],
        real_usage: dict[str, dict | str | None],
        policy: PolicyTable | None,
        active_policy: AccountPolicyStatus | None,
        thresholds: ThresholdMap,
        settings: AutoSwitchSettings,
    ) -> _IdleTerms | None:
        """What this move waits for, or None when it goes at once: the account
        cannot serve (at-limit, failover, quarantined, disabled), its REAL
        reading is at a max line (its own limit, the threshold or the weekly
        line; no burn or spread margin) or would be by the next reading at
        its own burn rate, or that rate reaches 100% before the next check.
        So a departure waits between the lowered line and the max line only;
        the voluntary moves wait for as long as it takes, and any move while
        a schedule asks for one at most SCHEDULE_WAIT_MAX_S."""
        if not settings.wait_for_idle or trigger in ("at-limit", "failover"):
            return None
        if current in quarantined or self.switcher.is_account_disabled(current):
            return None
        if self._own_burn_escape or self._burn_last_chance:
            return None
        force_at = None
        limits = self._window_limits(current, policy, thresholds, settings)
        if active_policy is not None:
            # max_7d is today's limit under --per-day; the windows carry it.
            real, lowered = (
                self._policy_statuses(policy, [current], values, thresholds)[current]
                for values in (real_usage, usage)
            )
            if real.blocking_window() is not None:
                return None
            limits = (real.max_5h, real.max_7d)
            window = lowered.blocking_window()
            if window is not None:
                force_at = {"window": window.label, "pct": window.limit}
        else:
            binding = self._binding(
                real_usage.get(current), settings, thresholds[current]
            )
            if binding is not None and binding.over:
                return None
            binding = self._binding(
                usage.get(current), settings, thresholds[current]
            )
            if binding is not None and binding.over:
                force_at = {"window": binding.label, "pct": binding.line}
        now = self.clock()
        planned = self._next_reading_at(entry, now)
        sooner = self._urgent_poll_at(current, entry, now)
        possible = planned if sooner is None else min(planned, sooner)
        value = real_usage.get(current)
        own = self._own_rates
        longest = poll_policy.ACTIVE_MAX_INTERVAL_S * (1.0 + poll_policy.JITTER_FRAC)
        if not own and entry is not None and (
            entry.recent_429(now) or possible - (entry.fetched_at or now) > longest
        ):
            own = {"five_hour": UNKNOWN_BURN_PER_MIN}
        if self._reaches_line(value, entry, possible, limits, own, now):
            return None
        return _IdleTerms(
            account=current,
            trigger=trigger,
            force_at=force_at if trigger == "proactive" else None,
            timed=self._schedule_due,
            entry=(
                entry
                if sooner is not None
                and self._reaches_line(
                    value, entry, planned, limits, {**self._used_rates, **own}, now
                )
                else None
            ),
        )

    def _next_reading_at(self, entry: object, now: float) -> float:
        """When the active account's next reading is due as things are planned:
        what the collector may do (``usage_store._row_eligible``) and when the
        scheduler asks for it (``_collect_scheduled_usage``)."""
        fetched = getattr(entry, "fetched_at", None)
        if fetched is None:
            fetched = now
        due = getattr(entry, "next_poll_at", None)
        if due is None:
            due = fetched + poll_policy.MIN_INTERVAL_S
        elif (getattr(entry, "poll_interval_s", None) or 0.0) > (
            poll_policy.ACTIVE_MAX_INTERVAL_S
        ):
            due = min(due, fetched + poll_policy.ACTIVE_MAX_INTERVAL_S)
        backoff = getattr(entry, "backoff_until", None)
        if backoff is not None:
            due = max(due, backoff)
        held = getattr(entry, "held_until", None)
        if held is not None and held > now:
            # Readings are handed over instead (the status line, another
            # machine): the next one after the longest gap there was lately,
            # or, when that has passed, only once the hold ends.
            track = self._burn_tracks.get((self._burn_active, "five_hour"))
            times = [s.t for s in track.samples] if track is not None else []
            gaps = [b - a for a, b in zip(times, times[1:])]
            handed = fetched + max(gaps) if gaps else held
            due = handed if now < handed < held else held
        return max(due, now)

    def _reaches_line(
        self,
        value: dict | str | None,
        entry: object,
        due: float,
        limits: tuple[float, float],
        rates: Mapping[str, float | None],
        now: float,
    ) -> bool:
        """Whether a window is at its max line by the time a reading due at
        ``due`` is taken and acted on, at its burn rate since the last one."""
        fetched = getattr(entry, "fetched_at", None)
        ahead = bl.lead_seconds(
            due - (now if fetched is None else fetched),
            self.settings.interval_seconds,
        )
        for key, limit in zip(("five_hour", "seven_day"), limits):
            window = value.get(key) if isinstance(value, dict) else None
            pct = window.get("pct") if isinstance(window, dict) else None
            rate = rates.get(key)
            if (
                isinstance(pct, (int, float))
                and rate
                and pct + rate * ahead / 60.0 >= limit
            ):
                return True
        return False

    def _account_check_off_since(self, state: dict | None = None) -> float | None:
        """Since when Claude Code's account check is off as far as this engine
        knows, or None while it is on: chats started since go on after a
        switch, so nothing waits for them.

        Read from the settings file each time. The first look of a process
        takes over the state file's time (``accountCheckOffSince``) only when
        the settings file was not written since the engine last looked
        (``accountCheckFile``, its marker): otherwise the check may have been
        on in between, and the time starts now. ``state``: as in
        ``_wait_for_idle``. Dry-run keeps it in memory; a failed write does
        too and is logged, never raised."""
        off, marker = read_account_check(get_claude_settings_path())
        stored = self._read_state() if state is None else state
        since = self._check_off_since
        if not off:
            since = None
        elif since is None:
            now = self.clock()
            since = now
            saved = stored.get("accountCheckOffSince")
            if (
                not self._check_looked
                and stored.get("accountCheckFile") == marker
                and isinstance(saved, (int, float))
                and not isinstance(saved, bool)
                and saved <= now
            ):
                since = saved
        self._check_off_since = since
        self._check_looked = True
        new = (
            {}
            if since is None
            else {"accountCheckOffSince": since, "accountCheckFile": marker}
        )
        if self.dry_run or new == {
            key: stored[key] for key in _CHECK_KEYS if key in stored
        }:
            return since

        def store(target: dict) -> None:
            for key in _CHECK_KEYS:
                target.pop(key, None)
            target.update(new)

        try:
            if state is None:
                self._mutate_state(store)
            else:
                store(state)
                state["schemaVersion"] = STATE_SCHEMA_VERSION
                atomic_write_json(self.state_path, state)
        except (OSError, LockError) as exc:
            _logger.debug("account check state not saved: %s", exc)
        return since

    def _wait_for_idle(self, state: dict | None = None) -> bool:
        """Whether this tick's move waits because a chat is mid-turn; says so
        when it does. ``state``: the state file's content when the caller
        holds its lock (``_perform``)."""
        terms = self._idle_terms
        if terms is None:
            return False
        busy = busy_chats(check_off_since=self._account_check_off_since(state))
        if not busy:
            return False
        self._idle_waited = True
        now = self.clock()
        since, schedule_since = self._note_idle_wait(terms, now, state)
        force_time = (
            None if schedule_since is None else schedule_since + SCHEDULE_WAIT_MAX_S
        )
        if force_time is not None and now >= force_time:
            return False
        stamp = (
            None
            if force_time is None
            else time.strftime("%H:%M", time.localtime(force_time))
        )
        if terms.force_at is not None:
            until = (
                f"switching anyway at {terms.force_at['window']} "
                f"{pct_label(terms.force_at['pct'])}%, or sooner if the next "
                "reading may be past it"
            )
            if stamp is not None:
                until += f"; at {stamp} at the latest"
        elif stamp is not None:
            until = f"switching anyway at {stamp}"
        else:
            until = "not about a limit, so no forced switch"
        self._emit(
            NoSwitchEvent(
                reason="waiting-idle",
                detail=f"{busy} chat{'' if busy == 1 else 's'} busy; {until}",
                waiting_idle={
                    "busy": busy,
                    "since": since,
                    "forceAt": terms.force_at,
                    "forceAtTime": force_time,
                },
            )
        )
        return True

    def _idle_wait_record(
        self, key: str, account: str, trigger: str, state: Mapping
    ) -> dict | None:
        """The wait going on since an earlier tick (this process's, or the
        state file's after a restart or beside another engine: the older
        one), else None. ``key``: one of ``_WAIT_KEYS``."""
        now = self.clock()
        found = []
        for rec in (self._idle_waits.get(key), state.get(key)):
            if not isinstance(rec, dict):
                continue
            since, seen = rec.get("since"), rec.get("seen")
            if any(
                isinstance(t, bool) or not isinstance(t, (int, float))
                for t in (since, seen)
            ):
                continue
            if (
                rec.get("account") == account
                and rec.get("trigger") == trigger
                and since <= seen <= now
                and now - seen <= WAIT_GAP_MAX_S
            ):
                found.append(rec)
        return min(found, key=lambda r: r["since"], default=None)

    def _note_idle_wait(
        self, terms: _IdleTerms, now: float, state: dict | None
    ) -> tuple[float, float | None]:
        """Record the wait; returns when it started, and when the schedule
        asking for a move started to wait (None: none does). Dry-run keeps
        it in memory; a failed write does too and is logged, never raised."""
        stored = self._read_state() if state is None else state
        new = {}
        # Its own record: a tick with another trigger does not restart it.
        kinds = {"waitingIdle": terms.trigger}
        if terms.timed:
            kinds["waitingSchedule"] = "schedule"
        for key, trigger in kinds.items():
            rec = self._idle_wait_record(key, terms.account, trigger, stored)
            new[key] = {
                "account": terms.account,
                "trigger": trigger,
                "since": now if rec is None else rec["since"],
                "seen": now,
            }
        self._idle_waits.update(new)
        since = new["waitingIdle"]["since"]
        schedule_since = None
        if terms.timed:
            schedule_since = new["waitingSchedule"]["since"]
            if terms.trigger in ("schedule", "policy-limit"):
                since = schedule_since
        if self.dry_run:
            return since, schedule_since
        try:
            if state is None:
                self._mutate_state(lambda s: s.update(new))
            else:
                state["schemaVersion"] = STATE_SCHEMA_VERSION
                state.update(new)
                atomic_write_json(self.state_path, state)
        except (OSError, LockError) as exc:
            _logger.debug("idle wait not saved: %s", exc)
        return since, schedule_since

    def _end_idle_wait(self, outcome: TickOutcome) -> None:
        """Forget the waits that are over. A tick that could not judge the
        move (an error, no usable reading) keeps both; a schedule's lasts
        until the schedule no longer asks for a move or the user keeps the
        account."""
        reason = self._tick_record.get("reason")
        if outcome is TickOutcome.ERROR:
            return
        over = []
        if not self._idle_waited and reason not in _WAIT_KEEPING_REASONS:
            over.append("waitingIdle")
        if self._schedule_open is False or reason in _SCHEDULE_ENDING_REASONS:
            over.append("waitingSchedule")
        for key in over:
            self._idle_waits.pop(key, None)
        if self.dry_run or not over:
            return
        stored = self._read_state()
        if not any(key in stored for key in over):
            return

        def drop(state: dict) -> None:
            for key in over:
                state.pop(key, None)

        try:
            self._mutate_state(drop)
        except (OSError, LockError) as exc:
            _logger.debug("idle wait not cleared: %s", exc)

    def _check_model_names(
        self, quarantined: set[str], usage: dict[str, dict | str | None]
    ) -> None:
        """One-shot ``autoswitch.model`` typo guard.

        A configured name that no account reports means the filter looks
        active while gating nothing. That's only provable once every
        relevant oauth account has readable usage this tick — adaptive
        polling legitimately leaves gaps before that — and never worth a
        forced refresh of its own.
        """
        wanted = {m.lower(): m for m in self._models if m.lower() != "all"}
        if not wanted:
            self._model_check_done = True  # bare "all" needs no name match
            return
        relevant = [
            n
            for n in self.switcher.switchable_account_numbers()
            if n not in quarantined
            and self.switcher.account_kind_for(n) != "api_key"
        ]
        values = [usage.get(n) for n in relevant]
        readable = [v for v in values if isinstance(v, dict)]
        if not readable or len(readable) != len(values):
            return  # not every account observed yet — re-check next tick
        seen = {
            s["name"].lower()
            for v in readable
            for s in (v.get("scoped") or [])
            if isinstance(s, dict) and isinstance(s.get("name"), str)
        }
        self._model_check_done = True
        missing = [name for low, name in wanted.items() if low not in seen]
        if missing:
            self._emit(
                ConfigWarningEvent(
                    message=(
                        f"autoswitch.model: {', '.join(missing)} matches no "
                        "account's usage windows — only the 5h/7d limits are "
                        "being watched for it (typo?)"
                    )
                )
            )

    def _earliest_recovery(
        self, usage: dict[str, dict | str | None]
    ) -> datetime | None:
        """Earliest moment any account becomes usable again (UTC), or None
        when that moment can't be proven.

        Per account that's the *latest* reset among its ≥100% relevant
        windows — an account blocked on both 5h and a scoped weekly limit
        isn't usable when the 5h rolls over — then the minimum across
        accounts, the active one included (its recovery also ends the
        blocked state). A blocked account whose exhausted windows carry no
        reset time at all could recover at any moment, so it makes the whole
        answer unprovable: return None and let the bounded blocked-cadence
        fallback re-check, rather than sleeping toward another account's
        later known reset."""
        earliest: float | None = None
        now = self.clock()
        for value in usage.values():
            if not isinstance(value, dict):
                continue
            blocked = [
                resets_at
                for _, pct, resets_at in oauth.relevant_windows(value, self._models)
                if pct >= 100.0
            ]
            if not blocked:
                continue  # not exhausted — doesn't gate the blocked state
            usable_at = _limiting_reset_ts(value, self._models)
            if usable_at is None or usable_at <= now:
                return None  # blocked with unprovable recovery — don't oversleep
            if earliest is None or usable_at < earliest:
                earliest = usable_at
        if earliest is None:
            return None
        return datetime.fromtimestamp(earliest, tz=timezone.utc)

    def _emit(self, event: AutoSwitchEvent) -> None:
        if (
            self._paused_until is not None
            and self._pause_at_limit
            and isinstance(event, NoSwitchEvent)
            and event.reason in ("below-threshold", "below-personal-limit", "paused")
            # (a "paused" that has its text already: on an API key)
            and not (event.reason == "paused" and event.detail)
        ):
            # Paused with autoswitch.pauseAtLimit: an account under its line
            # stays for the pause too; say so, and that the limit still moves.
            event = replace(
                event,
                reason="paused",
                detail=_pause_detail(self._paused_until) + _PAUSE_AT_LIMIT_NOTE,
            )
        self._note_event(event)
        self.on_event(event)

    def _note_event(self, event: AutoSwitchEvent) -> None:
        """Remember what this tick decided, for autoswitch_status.json.
        The last decision event of a tick wins; details carry no emails."""
        rec = self._tick_record
        if isinstance(event, PollEvent):
            if event.active:
                rec["active"] = str(event.active.get("number"))
        elif isinstance(event, SwitchEvent):
            rec["trigger"] = event.trigger
            rec["reason"] = "switched"
            src = (
                f"#{event.from_ref.get('number')}" if event.from_ref else "(none)"
            )
            dst = f"#{event.to_ref.get('number')}" if event.to_ref else "?"
            rec["detail"] = f"{src} -> {dst}" + (
                " (weekly quota at risk)" if event.capacity is not None else ""
            )
            if event.to_ref:
                rec["active"] = str(event.to_ref.get("number"))
        elif isinstance(event, NoSwitchEvent):
            rec["reason"] = event.reason
            rec["detail"] = redact_emails(event.detail)
            rec["lineCrossed"] = event.line_crossed
            rec["waitingIdle"] = event.waiting_idle
        elif isinstance(event, PolicyLimitEvent):
            rec["trigger"] = "policy-limit"
        elif isinstance(event, (PolicyExhaustedEvent, AllExhaustedEvent)):
            rec["reason"] = event.kind
            rec["detail"] = redact_emails(event.human())
        elif isinstance(event, ErrorEvent):
            rec["reason"] = "error"
            rec["detail"] = redact_emails(event.message)

    def _current_pause(self) -> float | str | None:
        """autoswitch.pausedUntil as in force now, read from settings.json
        every tick (so `cswap auto --pause/--resume` reach a running loop
        even without a settings loader). None = not paused."""
        try:
            if self._settings_file_ok():
                loaded = load_settings(self.switcher.backup_dir)
                value = loaded.paused_until
                self._pause_at_limit = loaded.pause_at_limit
            else:
                # Unreadable file: keep the pause last seen, never resume
                # (or pause) on a half-written settings.json.
                value = self._paused_until
        except Exception:
            value = self._paused_until
        if value is None:
            return None  # the common case reads no clock
        return value if pause_active(value, self.clock()) else None

    def _status_payload(
        self, outcome: TickOutcome, next_tick_at: float | None
    ) -> dict:
        s = self.settings
        rec = self._tick_record
        payload = {
            "schemaVersion": STATUS_SCHEMA_VERSION,
            "pid": os.getpid(),
            "startedAt": self._started_at,
            "lastTickAt": self._last_tick_at,
            "nextTickAt": next_tick_at,
            "outcome": outcome.name.lower().replace("_", "-"),
            "trigger": rec.get("trigger"),
            "reason": rec.get("reason"),
            "detail": rec.get("detail", ""),
            "active": rec.get("active"),
            # A manual hold kept the active account over its line this tick:
            # {window, pct, line}; else null.
            "lineCrossed": rec.get("lineCrossed"),
            # Holding a switch back for busy chats this tick: {busy, since,
            # forceAt: {window, pct} | null, forceAtTime}; else null.
            "waitingIdle": rec.get("waitingIdle"),
            "paused": self._paused_until is not None,
            "pauseAtLimit": self._paused_until is not None and self._pause_at_limit,
            # The active account's effective line and why (numbers only).
            "effectiveLine": dict(self._line_info) or None,
            "settings": {
                "threshold": s.threshold,
                "weeklyThreshold": s.weekly_threshold,
                "intervalSeconds": s.interval_seconds,
                "cooldownSeconds": s.cooldown_seconds,
                "hysteresisPct": s.hysteresis_pct,
                "strategy": s.strategy,
                "reserveMode": s.reserve_mode,
                "windowCapacity": s.window_capacity,
                "burnRateLine": s.burn_rate_line,
                "spreadSteps": s.spread_steps,
                "waitForIdle": s.wait_for_idle,
                "includeApiKeyAccounts": s.include_api_key_accounts,
                "unhealthyTicks": s.unhealthy_ticks,
                "model": s.model,
                # Whether a hook is set, not the command line itself.
                "onSwitchCommand": bool(s.on_switch_command),
                "pausedUntil": self._paused_until,
                "pauseAtLimit": self._pause_at_limit,
            },
        }
        # The files this process reads, so `cswap policy list --json` in
        # another environment can tell when both share one credential but
        # not one account record. Realpaths; numbers, never emails.
        payload["liveStore"] = {
            "config": os.path.realpath(get_global_config_path()),
            "credentials": os.path.realpath(get_credentials_path()),
        }
        if self._config_split is not None:
            payload["configSplit"] = self._config_split
        return payload

    def _check_config_split(self) -> None:
        """Refresh ``_config_split``; log when a split appears or clears.

        A stale split (its other records unused since the last switch) is
        no warning: each unused record is named once per process at INFO.

        Read-only and never raises: a failed check reads as no split."""
        try:
            split = self.switcher._config_split()
        except Exception:
            split = None
        if not isinstance(split, dict):
            split = None

        def live(s: dict | None) -> bool:
            # A stale split names only records no process uses: no warning.
            return s is not None and not s.get("stale")

        if live(split) != live(self._config_split):
            if live(split):
                _logger.warning(
                    "%s", self.switcher._config_split_message(split)
                )
            elif split is None:
                _logger.warning(
                    "account records agree again over the shared credential file"
                )
            else:
                _logger.warning(
                    "the account record that disagreed is no longer in use"
                )
        if split is not None and split.get("stale"):
            for rec in split["records"]:
                if rec.get("inUse", True) or rec["config"] in self._stale_records_noted:
                    continue
                self._stale_records_noted.add(rec["config"])
                _logger.info("%s", self.switcher._stale_record_message(rec))
        self._config_split = split

    def _write_status(
        self, outcome: TickOutcome, next_tick_at: float | None
    ) -> None:
        """Atomically replace autoswitch_status.json. Dry-run writes
        nothing (a TUI preview must not overwrite the service's file); a
        failed write is logged, never raised."""
        if self.dry_run:
            return
        try:
            write_status(
                self.switcher.backup_dir,
                self._status_payload(outcome, next_tick_at),
            )
        except Exception as e:
            _logger.warning("could not write autoswitch status: %r", e)

    # -- loop -------------------------------------------------------------------

    def stop(self) -> None:
        """Ask ``run_loop`` to exit; wakes it from any sleep. Safe to call
        before the loop starts — the stop is never cleared, so the loop
        exits immediately (engines are single-use)."""
        self._stop.set()
        self._wake.set()

    def wake(self) -> None:
        """Cut the current inter-tick sleep short and tick now."""
        self._wake.set()

    def apply_threshold(self, threshold: float) -> None:
        """Session override from the TUI: retarget the trigger and poll
        cadence mid-run. Threshold only — the model axes (and their derived
        state) are fixed at construction. The frozen-settings swap is atomic
        and each tick snapshots ``self.settings`` once, so no locking."""
        self.settings = replace(self.settings, threshold=threshold)
        # Recomputed, not passed through: a per-account override may still be
        # lower than the new session global, and cadence follows the minimum.
        self.switcher.set_poll_policy_inputs(
            self._min_effective_threshold(),
            self.settings.weekly_threshold,
            self._models,
        )

    def _next_delay(self, outcome: TickOutcome) -> float:
        interval = self.settings.interval_seconds
        if outcome is TickOutcome.BLOCKED:
            if self._sleep_until_ts is not None:
                delay = self._sleep_until_ts - self.clock()
                return min(max(delay, interval), MAX_SLEEP_S)
            if self._blocked_wait_long:
                # Truly exhausted with no reset time known / no candidates.
                return max(interval, NO_RESET_FALLBACK_S)
            # Blocked on something that can resolve any tick (hysteresis,
            # unreadable usage) — keep the normal cadence so the at-limit
            # escape isn't missed.
        elif outcome is TickOutcome.NO_ACTION and self._idle_hold_slow:
            # Idle-hold: Claude is idle on an expired token — nothing changes
            # until the user comes back, so crawl. Worst case protection
            # resumes one slow tick after they do.
            return max(interval, NO_RESET_FALLBACK_S)
        # ±10% jitter so multiple machines don't synchronize their API hits.
        return self._respect_poll_plan(interval * (0.9 + 0.2 * random.random()))

    def _respect_poll_plan(self, delay: float) -> float:
        """Shorten a normal-cadence sleep to the store's own next-poll time.

        The planner tightens the active row to URGENT_INTERVAL_S while it
        burns toward the threshold, but the loop always slept
        ``interval_seconds`` — so the plan ran late. Measured mid-episode: the
        row was due 112s ago while the engine still had minutes of sleep left.

        Only ever shortens, never below the planner's floor: the 429 budget
        lives in the plan, and this makes the loop obey it rather than
        override it. Best-effort — the unshortened delay is always safe.
        """
        try:
            current = self.switcher.current_account_number()
            if current is None:
                return delay
            entry = self.switcher.usage_entries_by_account(fetch=set()).get(current)
            if entry is None or entry.next_poll_at is None:
                return delay
            due_in = entry.next_poll_at - self.clock()
            # Clamp the DEADLINE, not the result. max(min(delay, due_in), U)
            # raises a delay that was ALREADY below U: at the configurable
            # floor of 15s it turns a 13.5s jittered sleep into 60s, and at
            # the 60s default it flattens the entire lower jitter half.
            # Bounding due_in instead keeps "only ever shortens" true at every
            # configured interval, and still refuses to poll faster than the
            # planner's own floor when the row is overdue.
            return min(delay, max(due_in, poll_policy.URGENT_INTERVAL_S))
        except Exception:
            return delay

    def run_loop(self) -> int:
        """Tick forever (until :meth:`stop`); a failing tick never kills it."""
        self._in_loop = True
        while True:
            # Clear at the top, not after the wait: a wake() racing a wait
            # timeout is then never lost — the tick right after this clear
            # already sees whatever settings that wake announced.
            self._wake.clear()
            if self._stop.is_set():
                return 0
            try:
                outcome = self.tick()
            except Exception as e:  # pragma: no cover - tick() already guards
                self._emit(
                    ErrorEvent(message=f"{type(e).__name__}: {e}", transient=True)
                )
                outcome = TickOutcome.ERROR
            delay = self._next_delay(outcome)
            self._write_status(outcome, next_tick_at=self.clock() + delay)
            if delay > self.settings.interval_seconds * 1.5:
                until = datetime.now(timezone.utc) + timedelta(seconds=delay)
                self._emit(
                    SleepEvent(
                        seconds=delay,
                        until=until.isoformat(timespec="seconds").replace(
                            "+00:00", "Z"
                        ),
                    )
                )
            self._wake.wait(delay)

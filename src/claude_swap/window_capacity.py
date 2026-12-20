"""Window capacity: will an account's weekly quota expire unused?

The weekly (7d) window is the perishable budget, but it can only be spent
through 5-hour windows. Each full 5h window adds about ``k`` weekly points
per 5h point (``k`` differs per account and plan, so it is learned from the
readings cswap already takes). An account is *at risk* when its remaining
weekly quota cannot be used up before its 7d reset unless (nearly) every
remaining 5h window is used. The ``consume-first`` strategy then uses that
account first, even when another account's week resets sooner but has
slack.

Readings come from the account-wide usage endpoint, so they already include
the work of every computer on the account; capacity is counted in windows,
not in burn rate, which several computers do not change.

Pure: no engine import, no I/O. The engine and ``cswap policy list --json``
both call ``account_capacity`` so the two cannot drift.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from claude_swap.account_policy import (
    AccountPolicy,
    evaluate_account_policy,
    paced_final_limit,
)
from claude_swap.poll_policy import parse_reset_ts

# Weekly pct per 5h pct until an account's own ratio is learned (about 14% of
# the week per full 5h window).
DEFAULT_RATIO = 0.14
# Per plan, read from the account's saved oauthAccount (organizationType /
# organizationRateLimitTier, not credentials): a full 5h window on Max 5x is
# about 10% of its week. Plans not listed here start from DEFAULT_RATIO.
PLAN_RATIOS = {"max_5x": 0.10}
# The learned ratio is clamped to this range (a bad stretch of data must not
# make a window look free or worthless).
RATIO_MIN, RATIO_MAX = 0.05, 0.50
# Weight of DEFAULT_RATIO in 5h points (one full window), so the ratio moves
# smoothly from the default toward the learned value.
PRIOR_5H = 100.0
# ratioLearned once this many 5h points of evidence have been seen.
LEARNED_MIN_5H = 200.0
# Forgetting: past about 10 windows of evidence the sums are scaled down, so
# a plan change is picked up.
SUM_CAP_5H = 1000.0
# Two resets_at within this are the same window.
SAME_RESET_TOL_S = 600.0
# A pair may show the 7d pct rising up to 2 points more than the 5h pct
# (both are rounded to integers).
ROUNDING_SLACK_PCT = 2.0
WINDOW_S = 5 * 3600.0
# The 5h quota is a budget, not a rate: with parallel tasks a full window
# burns in well under an hour. A window that starts at least this long
# before the 7d reset counts fully; a shorter one counts t / 1h, so the
# estimate has no step at the boundary.
FULL_USE_S = 3600.0
# At risk below 1.0 window of slack; stays at risk until 1.5 or more.
AT_RISK_ENTER_W = 1.0
AT_RISK_EXIT_W = 1.5
# Weekly points a pull must be able to use now (and the least remaining
# quota worth flagging).
MIN_GAIN_PCT = 3.0
# An at-risk ACTIVE account keeps the slot while its 5h window has this many
# points of room left (staying costs no switch; leaving at MIN_GAIN_PCT
# would give up the last ~20 5h points of a window whose weekly quota is
# about to be wasted). Its own 5h line still ends the stay.
HOLD_MIN_ROOM5_PCT = 1.0
# At risk against at risk: the target's open window must expire this much
# sooner than the active's.
EXPIRY_MARGIN_S = 1800.0
# At risk against at risk with no open windows: the target's 7d reset must
# be this much sooner.
RESET_MARGIN_S = 3600.0
# autoswitch_state.json key, and how long an untouched entry is kept.
STATE_KEY = "windowCapacity"
STATE_MAX_IDLE_S = 30 * 86400.0
# `cswap policy list`: an older last reading gives capacity null (the age
# past which the engine trusts no reading, usage_store.TRUST_MAX_AGE_S).
READING_MAX_AGE_S = 3600.0


def _num(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


# ---------------------------------------------------------------------------
# Readings and the learned ratio
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reading:
    """One usage reading: when it was taken and both windows."""

    at: float
    pct5: float
    reset5: float | None  # None: no 5h window running
    pct7: float
    reset7: float


def reading_from(last_good: Any, fetched_at: Any) -> Reading | None:
    """The reading behind a store entry (``last_good`` and when it was
    fetched), or None when it lacks a time, a 5h pct, a 7d pct or a 7d
    reset."""
    at = _num(fetched_at)
    if at is None or not isinstance(last_good, dict):
        return None
    five = last_good.get("five_hour")
    seven = last_good.get("seven_day")
    if not isinstance(five, dict) or not isinstance(seven, dict):
        return None
    pct5, pct7 = _num(five.get("pct")), _num(seven.get("pct"))
    reset7 = parse_reset_ts(seven.get("resets_at"))
    if pct5 is None or pct7 is None or reset7 is None:
        return None
    return Reading(
        at=at,
        pct5=pct5,
        reset5=parse_reset_ts(five.get("resets_at")),
        pct7=pct7,
        reset7=reset7,
    )


def pair_delta(prev: Reading, cur: Reading) -> tuple[float, float] | None:
    """``(d5, d7)`` between two readings inside ONE 5h window and ONE 7d
    window, else None.

    A pair whose 5h window started between the two readings counts (the
    earlier one showed no window at 0%). Capped readings (>= 100) carry no
    information. Zero deltas and pairs like (0, 1) are valid: integer
    rounding only cancels when every pair of a segment is added."""
    if cur.at <= prev.at:
        return None
    if abs(cur.reset7 - prev.reset7) > SAME_RESET_TOL_S or prev.reset7 <= cur.at:
        return None
    if max(prev.pct5, cur.pct5, prev.pct7, cur.pct7) >= 100.0:
        return None
    if prev.reset5 is not None and cur.reset5 is not None:
        if abs(cur.reset5 - prev.reset5) > SAME_RESET_TOL_S:
            return None
    elif not (
        prev.reset5 is None
        and prev.pct5 == 0
        and cur.reset5 is not None
        and cur.reset5 - WINDOW_S >= prev.at - SAME_RESET_TOL_S
    ):
        return None
    d5 = cur.pct5 - prev.pct5
    d7 = cur.pct7 - prev.pct7
    if d5 < 0 or d7 < 0 or d7 > d5 + ROUNDING_SLACK_PCT:
        return None
    return d5, d7


@dataclass(frozen=True)
class RatioState:
    """Learned evidence: summed 5h and 7d increases, and the last reading."""

    sum5: float = 0.0
    sum7: float = 0.0
    last: Reading | None = None


def learn(st: RatioState, cur: Reading) -> RatioState:
    """``st`` with ``cur`` added. A reading no newer than the last one
    changes nothing (two engines, re-reads). An invalid pair adds nothing
    and starts a new segment at ``cur``."""
    if st.last is not None and cur.at <= st.last.at:
        return st
    sum5, sum7 = st.sum5, st.sum7
    d = pair_delta(st.last, cur) if st.last is not None else None
    if d is not None:
        sum5 += d[0]
        sum7 += d[1]
        if sum5 > SUM_CAP_5H:
            f = SUM_CAP_5H / sum5
            sum5 *= f
            sum7 *= f
    return RatioState(sum5=sum5, sum7=sum7, last=cur)


def plan_of(oauth_account: Any) -> str | None:
    """"pro", "max_5x", "max_20x" or "max" from a saved oauthAccount block,
    None when it says nothing usable."""
    if not isinstance(oauth_account, dict):
        return None
    tier = str(oauth_account.get("organizationRateLimitTier") or "").lower()
    kind = str(oauth_account.get("organizationType") or "").lower()
    for p in ("max_20x", "max_5x"):
        if p in tier:
            return p
    if "max" in kind or "max" in tier:
        return "max"
    if "pro" in kind:
        return "pro"
    return None


def default_ratio(oauth_account: Any) -> float:
    """The ratio an account starts from before its own is learned."""
    return PLAN_RATIOS.get(plan_of(oauth_account) or "", DEFAULT_RATIO)


def plan_ratio(switcher: Any, num: str, email: str) -> float:
    """default_ratio() from the slot's saved config backup. Any problem
    reading it falls back to DEFAULT_RATIO."""
    import json

    try:
        raw = switcher._read_account_config(str(num), email)
        data = json.loads(raw) if raw else {}
    except Exception:  # noqa: BLE001 - a hint only
        return DEFAULT_RATIO
    return default_ratio(data.get("oauthAccount") if isinstance(data, dict) else None)


def ratio(st: RatioState, prior: float = DEFAULT_RATIO) -> float:
    """Weekly pct per 5h pct: exactly ``prior`` (the plan's default) with no
    data, moving smoothly toward the learned value."""
    return _clamp(
        (st.sum7 + prior * PRIOR_5H) / (st.sum5 + PRIOR_5H),
        RATIO_MIN,
        RATIO_MAX,
    )


def ratio_learned(st: RatioState) -> bool:
    return st.sum5 >= LEARNED_MIN_5H


def _reading_from_json(d: Any) -> Reading | None:
    if not isinstance(d, dict):
        return None
    at, pct5, pct7, reset7 = (
        _num(d.get("at")), _num(d.get("pct5h")), _num(d.get("pct7d")),
        _num(d.get("resets7d")),
    )
    if at is None or pct5 is None or pct7 is None or reset7 is None:
        return None
    return Reading(at, pct5, _num(d.get("resets5h")), pct7, reset7)


def ratio_state_from_json(d: Any) -> RatioState:
    """Lenient: a bad or missing field gives the default state."""
    if not isinstance(d, dict):
        return RatioState()
    sum5, sum7 = _num(d.get("sum5h")), _num(d.get("sum7d"))
    if sum5 is None or sum7 is None or sum5 < 0 or sum7 < 0:
        return RatioState()
    return RatioState(
        sum5=min(sum5, SUM_CAP_5H), sum7=sum7, last=_reading_from_json(d.get("last"))
    )


def ratio_state_to_json(st: RatioState) -> dict:
    last = st.last
    return {
        "sum5h": st.sum5,
        "sum7d": st.sum7,
        "last": None if last is None else {
            "at": last.at,
            "pct5h": last.pct5,
            "resets5h": last.reset5,
            "pct7d": last.pct7,
            "resets7d": last.reset7,
        },
    }


# ---------------------------------------------------------------------------
# Capacity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Capacity:
    """What an account's weekly quota can still become before its 7d reset.

    ``usable7`` is an upper bound and ``expiring7`` a lower bound: both
    assume each 5h window starts as soon as the previous one ends and is
    used up to the 5h line."""

    ratio: float
    line5: float
    line7: float
    line7_now: float | None
    remaining7: float
    current_room7: float  # weekly pct the open (or a fresh) window can add
    current_open: bool
    current_resets_at: float | None
    resets_at7: float
    windows_left: float
    windows_needed: float
    usable7: float
    expiring7: float
    # 5h points left in the open (or a fresh) window, up to line5.
    room5: float = 0.0

    @property
    def slack(self) -> float:
        return self.windows_left - self.windows_needed


def _frac(t: float) -> float:
    return _clamp(t / FULL_USE_S, 0.0, 1.0)


def window_capacity(
    *,
    now: float,
    pct5: float | None,
    reset5: float | None,
    pct7: float | None,
    reset7: float | None,
    line5: float,
    line7: float,
    k: float,
    line7_now: float | None = None,
) -> Capacity | None:
    """Capacity from one reading, or None without a 7d pct or a future 7d
    reset. ``line7`` is the weekly line at the reset; ``line7_now`` (paced
    accounts only) caps what the current window may add today."""
    if pct7 is None or reset7 is None or reset7 <= now:
        return None
    per_window = k * line5
    remaining7 = max(0.0, line7 - pct7)
    if reset5 is not None and reset5 > now:
        current_open = True
        cur_end = reset5
        room5 = max(0.0, line5 - (pct5 or 0.0))
    else:
        current_open = False
        cur_end = now + WINDOW_S
        room5 = line5
    current_room7 = k * room5 * _frac(min(cur_end, reset7) - now)
    if line7_now is not None:
        current_room7 = min(current_room7, max(0.0, line7_now - pct7))
    cap7 = current_room7
    start = cur_end
    while start < reset7:
        cap7 += per_window * _frac(reset7 - start)
        start += WINDOW_S
    usable7 = min(remaining7, cap7)
    expiring7 = max(0.0, remaining7 - cap7)
    if per_window > 0:
        windows_left = cap7 / per_window
        windows_needed = remaining7 / per_window
    else:  # unreachable with validated lines; never divide by zero
        windows_left = windows_needed = 0.0
    return Capacity(
        ratio=k,
        line5=line5,
        line7=line7,
        line7_now=line7_now,
        remaining7=remaining7,
        current_room7=current_room7,
        current_open=current_open,
        current_resets_at=reset5 if current_open else None,
        resets_at7=reset7,
        windows_left=windows_left,
        windows_needed=windows_needed,
        usable7=usable7,
        expiring7=expiring7,
        room5=room5,
    )


def capacity_from_usage(
    usage: Any,
    now: float,
    *,
    line5: float,
    line7: float,
    k: float,
    line7_now: float | None = None,
) -> Capacity | None:
    """``window_capacity`` for a usage dict; a missing 5h window counts as
    not started."""
    if not isinstance(usage, dict):
        return None
    five = usage.get("five_hour")
    seven = usage.get("seven_day")
    if not isinstance(seven, dict):
        return None
    if isinstance(five, dict):
        pct5, reset5 = _num(five.get("pct")), parse_reset_ts(five.get("resets_at"))
    else:
        pct5, reset5 = 0.0, None
    return window_capacity(
        now=now,
        pct5=pct5,
        reset5=reset5,
        pct7=_num(seven.get("pct")),
        reset7=parse_reset_ts(seven.get("resets_at")),
        line5=line5,
        line7=line7,
        k=k,
        line7_now=line7_now,
    )


def gain_now(c: Capacity) -> float:
    """Weekly pct switching to this account can use now."""
    return min(c.current_room7, c.remaining7)


def expiry_ts(c: Capacity) -> float:
    """When the open window's quota expires (at the 7d reset when that comes
    before the window's own); inf with no open window or one with too little
    room to matter."""
    if c.current_open and c.current_resets_at is not None and gain_now(c) >= MIN_GAIN_PCT:
        return min(c.current_resets_at, c.resets_at7)
    return math.inf


def _stay_until(c: Capacity) -> float:
    """``expiry_ts`` for an active account that holds: little room left does
    not matter to it, staying costs no switch."""
    if c.current_open and c.current_resets_at is not None:
        return min(c.current_resets_at, c.resets_at7)
    return math.inf


def at_risk(c: Capacity | None, was: bool | None) -> bool:
    """The at-risk flag with hysteresis (``was``: the flag so far)."""
    return c is not None and c.remaining7 >= MIN_GAIN_PCT and expiring(c, was)


def expiring(c: Capacity | None, was: bool | None) -> bool:
    """``at_risk`` down to the last weekly point. The flag drops below
    MIN_GAIN_PCT (too little to switch TO the account for); the account in
    use still has nothing to save by leaving early. Down there ``was`` is
    False whatever came before, so the exit limit holds for everyone."""
    if c is None or c.remaining7 <= 0:
        return False
    staying = was or c.remaining7 < MIN_GAIN_PCT
    return c.slack < (AT_RISK_EXIT_W if staying else AT_RISK_ENTER_W)


# ---------------------------------------------------------------------------
# Lines and the per-account verdict
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AccountCapacity:
    capacity: Capacity | None
    at_risk: bool
    ratio_learned: bool
    ratio_samples5h: float
    default_ratio: float = DEFAULT_RATIO
    # at_risk without its least remaining quota: see expiring()
    expiring: bool = False


def account_capacity(
    entry: AccountPolicy | None,
    usage: Any,
    threshold: float,
    models,
    now: float,
    weekly_threshold: float | None,
    ratio_state: RatioState,
    was_at_risk: bool | None,
    prior: float = DEFAULT_RATIO,
) -> AccountCapacity:
    """One account's capacity under the lines the engine uses for it: its
    own max5h (else ``threshold``) per 5h window, and its own max7d /
    weeklyThreshold / threshold at the 7d reset (a per-day account: the
    day-7 limit, with today's line capping the current window).
    Per-model windows are ignored."""
    usage = usage if isinstance(usage, dict) else None
    st = evaluate_account_policy(
        entry, usage, threshold, models, now=now, weekly_threshold=weekly_threshold
    )
    final = paced_final_limit(entry)
    cap = capacity_from_usage(
        usage,
        now,
        line5=st.max_5h,
        line7=final if final is not None else st.max_7d,
        k=ratio(ratio_state, prior),
        line7_now=st.max_7d if final is not None else None,
    )
    return AccountCapacity(
        capacity=cap,
        at_risk=at_risk(cap, was_at_risk),
        ratio_learned=ratio_learned(ratio_state),
        ratio_samples5h=ratio_state.sum5,
        default_ratio=prior,
        expiring=expiring(cap, was_at_risk),
    )


# ---------------------------------------------------------------------------
# State (autoswitch_state.json["windowCapacity"], keyed by policy_key)
# ---------------------------------------------------------------------------


def _entries(state: Mapping) -> dict:
    entries = state.get(STATE_KEY)
    return entries if isinstance(entries, dict) else {}


def load_entry(state: Mapping, key: str) -> tuple[RatioState, bool | None]:
    """``(learned state, at-risk flag)``; the flag is None with no entry."""
    entry = _entries(state).get(key)
    if not isinstance(entry, dict):
        return RatioState(), None
    flag = entry.get("atRisk")
    return ratio_state_from_json(entry), flag if isinstance(flag, bool) else None


def store_entry(
    state: dict,
    key: str,
    email: str,
    org: str,
    st: RatioState,
    at_risk_flag: bool,
    now: float,
) -> None:
    entries = state.get(STATE_KEY)
    if not isinstance(entries, dict):
        entries = state[STATE_KEY] = {}
    old = entries.get(key) if isinstance(entries.get(key), dict) else {}
    since = _num(old.get("atRiskSince")) if old.get("atRisk") is True else None
    if at_risk_flag and since is None:
        since = now
    entries[key] = {
        "email": email,
        "organizationUuid": org,
        **ratio_state_to_json(st),
        "atRisk": at_risk_flag,
        "atRiskSince": since if at_risk_flag else None,
        "updatedAt": now,
    }


def prune(state: dict, now: float) -> None:
    """Drop entries untouched for more than STATE_MAX_IDLE_S."""
    entries = state.get(STATE_KEY)
    if not isinstance(entries, dict):
        state.pop(STATE_KEY, None)
        return
    for key in list(entries):
        entry = entries[key]
        updated = _num(entry.get("updatedAt")) if isinstance(entry, dict) else None
        if updated is None or now - updated > STATE_MAX_IDLE_S:
            del entries[key]


# ---------------------------------------------------------------------------
# Ranking (consume-first)
# ---------------------------------------------------------------------------


def pulls(ac: AccountCapacity | None) -> bool:
    """At risk and able to use at least MIN_GAIN_PCT now."""
    return (
        ac is not None
        and ac.at_risk
        and ac.capacity is not None
        and gain_now(ac.capacity) >= MIN_GAIN_PCT
    )


def holds(ac: AccountCapacity | None) -> bool:
    """An at-risk active account (down to the last weekly point) with at
    least HOLD_MIN_ROOM5_PCT left in its 5h window: no account that is not at
    risk pulls it away."""
    return (
        ac is not None
        and (ac.at_risk or ac.expiring)
        and ac.capacity is not None
        and ac.capacity.room5 >= HOLD_MIN_ROOM5_PCT
    )


def consume_first_qualifies(
    cand: AccountCapacity | None,
    act: AccountCapacity | None,
    cand_reset: float | None,
    act_reset: float | None,
) -> bool:
    """Does a below-threshold consume-first move to ``cand`` qualify?

    An at-risk candidate beats an active that is not at risk; between two
    at-risk accounts the target's open window must expire EXPIRY_MARGIN_S
    sooner (with no open window on either: its 7d reset RESET_MARGIN_S
    sooner). An at-risk active with room is never left for an account that
    is not at risk. Otherwise today's rule: a strictly sooner 7d reset."""
    act_holds = holds(act)
    if pulls(cand):
        if not act_holds:
            return True
        ce, ae = expiry_ts(cand.capacity), _stay_until(act.capacity)
        if math.isinf(ce) and math.isinf(ae):
            return cand.capacity.resets_at7 < act.capacity.resets_at7 - RESET_MARGIN_S
        return ce < ae - EXPIRY_MARGIN_S
    if act_holds:
        return False
    return cand_reset is not None and act_reset is not None and cand_reset < act_reset


def capacity_sort_key(
    cand: AccountCapacity | None, reset_ts: float | None, lh: float
) -> tuple:
    """At-risk accounts with room first (soonest expiring window, then
    soonest 7d reset); then today's key (soonest 7d reset, most headroom)."""
    if pulls(cand):
        c = cand.capacity
        return (0, expiry_ts(c), c.resets_at7, -lh)
    return (1, reset_ts if reset_ts is not None else math.inf, -lh)


# ---------------------------------------------------------------------------
# JSON (`cswap policy list --json` row["capacity"])
# ---------------------------------------------------------------------------


def capacity_json(ac: AccountCapacity, reading_age_s: float | None) -> dict | None:
    c = ac.capacity
    if c is None:
        return None
    return {
        "ratio": round(c.ratio, 3),
        "ratioLearned": ac.ratio_learned,
        "ratioSamples5h": round(ac.ratio_samples5h, 1),
        "defaultRatio": round(ac.default_ratio, 3),
        "line5h": float(c.line5),
        "line7d": float(c.line7),
        "remaining7d": round(c.remaining7, 1),
        "usable7d": round(c.usable7, 1),
        "expiring7d": round(c.expiring7, 1),
        "currentRoom7d": round(gain_now(c), 1),
        "currentWindowOpen": c.current_open,
        "currentWindowResetsAt": c.current_resets_at,
        "windowsLeft": round(c.windows_left, 2),
        "windowsNeeded": round(c.windows_needed, 2),
        "slackWindows": round(c.slack, 2),
        "atRisk": ac.at_risk,
        "resetsAt7d": c.resets_at7,
        "readingAgeSeconds": (
            round(reading_age_s, 1) if reading_age_s is not None else None
        ),
    }

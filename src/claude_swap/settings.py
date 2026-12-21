"""Tool settings persisted at ``<backup_root>/settings.json``.

One versioned JSON file for user-tunable claude-swap preferences, written
atomically with the backup dir's 0600/0700 modes. v1 carries the
``autoswitch``, ``claude``, ``ui`` and ``updates`` sections; other sections can be
added additively.
Unknown keys (future fields, other tools' experiments) survive a round trip.
One key reaches outside the backup root: ``claude.disableAccountDialog`` is
also carried into Claude Code's own settings file when the user sets it (see
``apply_disable_account_dialog``).

Reading is forgiving — a missing or corrupt file yields defaults with a logged
warning, never a crash — so a bad hand edit degrades to default behavior.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

from claude_swap.exceptions import ConfigError
from claude_swap.fsutil import atomic_write_text, publish_target

SETTINGS_SCHEMA_VERSION = 1
SETTINGS_FILENAME = "settings.json"
CLAUDE_DISABLE_ACCOUNT_DIALOG_ENV = "CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG"

_logger = logging.getLogger("claude-swap")


@dataclass(frozen=True)
class AutoSwitchSettings:
    """Policy knobs for the auto-switch engine (``cswap auto``).

    ``threshold`` is the switch line for the 5-hour window and, while
    ``weekly_threshold`` is unset, for every window: each of an account's
    usage windows (5h, 7d, and any per-model window named by ``model``) is
    judged against its own line, and the engine looks for a better account
    once any of them is at or over it. 90 rather than 95 leaves margin for the
    macOS ~30s Keychain pickup tail and for heavy subagent turns burning past
    the mark before a swap lands. ``weekly_threshold`` gives the 7-day window
    and the per-model windows (they all reset weekly) their own line: the
    weekly window is the budget, so it is worth running closer to its ceiling
    than the 5-hour window, which recycles in hours. A proactive candidate
    must itself sit below each of its lines (never land somewhere that
    re-triggers next tick) and beat the active account by at least
    ``hysteresis_pct`` points of headroom measured against those lines, so two
    accounts hovering at the line never ping-pong while a strictly better
    account is always taken.
    """

    threshold: float = 90.0
    # Switch line for the 7-day window and every per-model scoped window.
    # None = ``threshold`` governs every window (the default, today's policy).
    weekly_threshold: float | None = None
    interval_seconds: float = 60.0
    cooldown_seconds: float = 300.0
    # After the user switches by hand (cswap switch, the side bar, the phone),
    # the engine leaves that account alone this long, as in a cooldown: no
    # consume-first, reserve-return, schedule or spread move. Escapes
    # (at-limit, policy-limit, failover) still leave at once, and so does a
    # crossed line unless manual_hold_respects_line is off. 0 = off.
    manual_hold_seconds: float = 7200.0
    # The hold yields to the account's own line: over its max, weekly or
    # burn-rate line it leaves as without a hold. False = the hold keeps it
    # until a limit escape (the old behaviour). A spread round always waits.
    manual_hold_respects_line: bool = True
    hysteresis_pct: float = 10.0
    strategy: str = "best"  # "best" (most headroom) or "consume-first" (soonest weekly reset)
    # Which account is the reserve: "manual" (each account's own --reserve
    # flag in account_limits.json) or "latest-reset" (exactly one account,
    # the one whose 7d window resets last; the stored flags are ignored).
    reserve_mode: str = "manual"
    # consume-first: an account whose weekly quota cannot be used up before
    # its 7d reset unless every remaining 5h window is used goes first
    # (window_capacity.py); off = soonest weekly reset only.
    window_capacity: bool = True
    # Lower the active account's switch line by what it is expected to burn
    # before the next reading can arrive (burn_line.py), so fast parallel use
    # leaves before it hits the limit. The line never rises above
    # ``threshold`` (the max line, 最高额度).
    burn_rate_line: bool = True
    # Spread mode (平摊): comma-separated ascending pct steps (e.g. "50,70,80")
    # all accounts are filled to round by round, the last round being the max
    # line. None = off (the default).
    spread_steps: str | None = None
    # Claude Code stops every open chat when the account under it changes, and
    # a turn that is running is cut off. A switch that can wait is held back
    # while a chat is busy, until the account is at its max line or could pass
    # it unseen (busy_chats in process_detection.py;
    # AutoSwitchEngine._idle_terms_for).
    wait_for_idle: bool = True
    include_api_key_accounts: bool = False
    unhealthy_ticks: int = 3
    # Comma-separated model display name(s) (e.g. "Fable" or "Fable,Opus"),
    # or "all" for every scoped window an account reports. Each named model's
    # per-model weekly limit is folded into the binding window, so the engine
    # switches off an account whose model quota is exhausted even while its
    # 5h/7d windows still have headroom. None = account-wide 5h/7d only
    # (default).
    model: str | None = None
    # Shell command run in the background after every switch — automatic
    # and manual (CSWAP_TRIGGER=manual) — with CSWAP_FROM / CSWAP_TO /
    # CSWAP_TO_EMAIL / CSWAP_TRIGGER in its env (e.g. a script that
    # re-attaches `claude remote-control`). None = off.
    on_switch_command: str | None = None
    # Pause: while set and not expired, a running `cswap auto` keeps polling
    # but never switches. Epoch seconds, or "forever". None = not paused.
    paused_until: float | str | None = None
    # While paused, still leave an account that is out (at its limit, its
    # personal limit, or unreadable): only the switches before it wait.
    pause_at_limit: bool = False


@dataclass(frozen=True)
class UiSettings:
    """Appearance preferences (``ui`` section). ``theme`` selects the TUI/CLI
    color theme; ``auto`` follows terminal-background detection."""

    theme: str = "auto"


@dataclass(frozen=True)
class UpdateSettings:
    """Update notification (``updates`` section). ``check`` turns the daily
    PyPI lookup behind the "newer version available" hint on or off;
    ``cswap upgrade`` works either way. Off by default in this fork: its
    version is not on PyPI, so the hint would always point at upstream."""

    check: bool = False


@dataclass(frozen=True)
class ClaudeSettings:
    """What cswap sets up in Claude Code itself (``claude`` section).

    ``disable_account_dialog``: whether open Claude Code sessions carry on
    after a switch without asking. `cswap config set` applies the choice to
    Claude Code's own settings file as it stores it (see
    ``apply_disable_account_dialog``); nothing else acts on the value. Off by
    default, and an unset key leaves Claude Code's file alone.
    """

    disable_account_dialog: bool = False


_SECTION_DEFAULT_SOURCES = {
    "autoswitch": AutoSwitchSettings,
    "claude": ClaudeSettings,
    "ui": UiSettings,
    "updates": UpdateSettings,
}


@dataclass(frozen=True)
class SettingSpec:
    """Metadata for one user-tunable settings.json key.

    Single source of truth for bounds/choices: both the lenient clamp on load
    (`_clamped`) and the strict validation in `cswap config set`
    (`parse_setting_value`) read from here, so the two can't drift.
    """

    section: str  # top-level JSON section ("autoswitch", "claude", "ui", "updates")
    json_key: str  # camelCase key inside the section
    field: str  # snake_case AutoSwitchSettings field
    kind: str  # "float" | "int" | "bool" | "choice" | "string" | "pause" | "steps"
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str, ...] = ()
    help: str = ""

    @property
    def dotted(self) -> str:
        return f"{self.section}.{self.json_key}"

    @property
    def default(self):
        return getattr(_SECTION_DEFAULT_SOURCES[self.section](), self.field)


# settings.json uses camelCase (matching the repo's other JSON artifacts);
# dataclass fields stay snake_case.
SETTING_SPECS: dict[str, SettingSpec] = {
    spec.dotted: spec
    for spec in (
        SettingSpec(
            "autoswitch", "threshold", "threshold", "float", 50.0, 99.9,
            help="Max line (最高额度): switch when the 5h window (or any window, if no weekly line) reaches this pct; burn-rate and spread lines never go above it",
        ),
        SettingSpec(
            "autoswitch", "weeklyThreshold", "weekly_threshold", "float", 50.0, 99.9,
            help="Switch line for the 7d and per-model windows (unset: threshold)",
        ),
        SettingSpec(
            "autoswitch", "intervalSeconds", "interval_seconds", "float", 15.0, 3600.0,
            help="Poll interval for the cswap auto loop, in seconds",
        ),
        SettingSpec(
            "autoswitch", "cooldownSeconds", "cooldown_seconds", "float", 0.0, 86400.0,
            help="Minimum seconds between proactive switches",
        ),
        SettingSpec(
            "autoswitch", "manualHoldSeconds", "manual_hold_seconds", "float", 0.0, 86400.0,
            help="After a manual switch, seconds before auto-switch may move away by choice (0: off)",
        ),
        SettingSpec(
            "autoswitch", "manualHoldRespectsLine", "manual_hold_respects_line", "bool",
            help="A manual hold still leaves once the account crosses its max, weekly or burn-rate line (false: only at the limit)",
        ),
        SettingSpec(
            "autoswitch", "hysteresisPct", "hysteresis_pct", "float", 0.0, 50.0,
            help="A target must beat the active account by this many pct of headroom",
        ),
        SettingSpec(
            "autoswitch", "strategy", "strategy", "choice",
            choices=("best", "consume-first"),
            help="How auto-switch picks the target account",
        ),
        SettingSpec(
            "autoswitch", "reserveMode", "reserve_mode", "choice",
            choices=("manual", "latest-reset"),
            help="Reserve account: per-account flags, or the one whose 7d window resets last",
        ),
        SettingSpec(
            "autoswitch", "windowCapacity", "window_capacity", "bool",
            help="consume-first: use first the accounts whose weekly quota would expire unused (counted in 5h windows)",
        ),
        SettingSpec(
            "autoswitch", "burnRateLine", "burn_rate_line", "bool",
            help="Leave the active account early when it burns fast, by what it would burn before the next reading (never above the max line)",
        ),
        SettingSpec(
            "autoswitch", "spreadSteps", "spread_steps", "steps",
            help="Spread mode (平摊): fill all accounts round by round to these pct steps, e.g. 50,70,80, then the max line (unset: off)",
        ),
        SettingSpec(
            "autoswitch", "waitForIdle", "wait_for_idle", "bool",
            help="Wait until no chat is mid-turn before switching, at most until the max line is reached (a switch can stop open chats; see claude.disableAccountDialog)",
        ),
        SettingSpec(
            "autoswitch", "includeApiKeyAccounts", "include_api_key_accounts", "bool",
            help="Allow rotating onto managed API-key accounts (bill per token)",
        ),
        SettingSpec(
            "autoswitch", "unhealthyTicks", "unhealthy_ticks", "int", 1, 100,
            help="Consecutive failed polls before an account is unhealthy",
        ),
        SettingSpec(
            "autoswitch", "model", "model", "string",
            help="Also switch on these models' weekly limits (e.g. Fable, Fable,Opus, or all)",
        ),
        SettingSpec(
            "autoswitch", "onSwitchCommand", "on_switch_command", "string",
            help="Command run in the background after each switch (auto and manual)",
        ),
        SettingSpec(
            "autoswitch", "pausedUntil", "paused_until", "pause",
            help="Pause auto-switching until this epoch second, or 'forever'",
        ),
        SettingSpec(
            "autoswitch", "pauseAtLimit", "pause_at_limit", "bool",
            help="While paused, still switch away from an account at its limit (set by cswap auto --pause --at-limit)",
        ),
        SettingSpec(
            "claude", "disableAccountDialog", "disable_account_dialog", "bool",
            help="Open Claude Code sessions continue after a switch without asking (sets a variable in Claude Code's settings.json)",
        ),
        SettingSpec(
            "ui", "theme", "theme", "choice", choices=("dark", "light", "auto"),
            help="Color theme; auto follows the terminal background",
        ),
        SettingSpec(
            "updates", "check", "check", "bool",
            help="Check PyPI once a day and print a hint when a newer release exists",
        ),
    )
}

_AUTOSWITCH_KEYS: dict[str, str] = {
    spec.field: spec.json_key
    for spec in SETTING_SPECS.values()
    if spec.section == "autoswitch"
}


def settings_path(backup_root: Path) -> Path:
    return backup_root / SETTINGS_FILENAME


def parse_model_names(value: str | None) -> tuple[str, ...]:
    """Split a comma-separated model list, trimmed and case-insensitively
    deduped (first spelling wins). Shared by the auto engine and the manual
    switch strategies so both read ``autoswitch.model`` identically."""
    if not value:
        return ()
    seen: dict[str, str] = {}
    for part in value.split(","):
        name = part.strip()
        if name and name.lower() not in seen:
            seen[name.lower()] = name
    return tuple(seen.values())


def _clamped(settings: AutoSwitchSettings) -> AutoSwitchSettings:
    """Clamp values into the SETTING_SPECS ranges; bad types → the default."""

    def num(value, default: float | None, lo: float, hi: float) -> float | None:
        # json.loads accepts NaN/Infinity literals and min/max pass NaN
        # through unclamped, so a non-finite float is garbage too (a NaN line
        # would silently never be crossed). Floats only: an int is always
        # finite, and isfinite() would overflow on one too large for a float
        # — the clamp below handles that without ever converting it.
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or (isinstance(value, float) and not math.isfinite(value))
        ):
            return default
        return float(min(max(value, lo), hi))

    kwargs = {}
    for spec in SETTING_SPECS.values():
        if spec.section != "autoswitch":
            continue
        value = getattr(settings, spec.field)
        if spec.kind in ("float", "int"):
            clamped = num(value, spec.default, spec.lo, spec.hi)
            kwargs[spec.field] = int(clamped) if spec.kind == "int" else clamped
        elif spec.kind == "bool":
            # A pause meant to be complete must not let switches through over
            # a hand-written "false": only a real true turns this one on.
            kwargs[spec.field] = (
                value is True if spec.field == "pause_at_limit" else bool(value)
            )
        elif spec.kind == "pause":
            kwargs[spec.field] = normalize_paused_until(value)
        elif spec.kind == "steps":
            kwargs[spec.field] = normalize_spread_steps(value)
        elif spec.kind == "string":
            # A non-empty string keeps as-is; anything else reverts to default
            # (None) so a null/garbage settings.json value disables the filter.
            kwargs[spec.field] = value if isinstance(value, str) and value else spec.default
        else:  # choice
            if value not in spec.choices:
                _logger.warning(
                    "settings.json: unsupported %s %r; using %r",
                    spec.dotted, value, spec.default,
                )
                value = spec.default
            kwargs[spec.field] = value
    return AutoSwitchSettings(**kwargs)


PAUSE_FOREVER = "forever"


def normalize_paused_until(value) -> float | str | None:
    """A stored pausedUntil as the engine reads it: a finite epoch number,
    ``"forever"``, or None (not paused; also for anything malformed)."""
    if value == PAUSE_FOREVER:
        return PAUSE_FOREVER
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not math.isfinite(value))
        or value < 0
    ):
        return None
    return float(value)


def pause_active(value, now: float) -> bool:
    """Is a pausedUntil value in force at ``now``? An expired epoch is
    treated as not paused."""
    value = normalize_paused_until(value)
    if value is None:
        return False
    return value == PAUSE_FOREVER or value > now


def _read_raw(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
        _logger.warning("Could not read %s (%s); using defaults", path, e)
        return {}
    if not isinstance(raw, dict):
        _logger.warning("%s is not a JSON object; using defaults", path)
        return {}
    return raw


def load_settings(backup_root: Path) -> AutoSwitchSettings:
    """Load the autoswitch section; missing/corrupt file or fields → defaults."""
    raw = _read_raw(settings_path(backup_root))
    section = raw.get("autoswitch")
    if not isinstance(section, dict):
        return AutoSwitchSettings()
    kwargs = {}
    for field, json_key in _AUTOSWITCH_KEYS.items():
        if json_key in section:
            kwargs[field] = section[json_key]
    try:
        settings = AutoSwitchSettings(**kwargs)
    except TypeError:
        settings = AutoSwitchSettings()
    return _clamped(settings)


def load_claude_settings(backup_root: Path) -> ClaudeSettings:
    """Load the claude section; missing/corrupt file or non-bool value → default."""
    raw = _read_raw(settings_path(backup_root))
    section = raw.get("claude")
    default = ClaudeSettings()
    if not isinstance(section, dict):
        return default
    value = section.get("disableAccountDialog", default.disable_account_dialog)
    if not isinstance(value, bool):
        _logger.warning(
            "settings.json: claude.disableAccountDialog %r is not true or false; using %r",
            value, default.disable_account_dialog,
        )
        return default
    return ClaudeSettings(disable_account_dialog=value)


def explicit_disable_account_dialog(backup_root: Path) -> bool | None:
    """``claude.disableAccountDialog`` as the user set it; None when unset.

    The `cswap auto` reminder needs the difference: someone who never chose
    is told about the setting, someone who answered ``false`` is not. It is
    also what `cswap config` puts back when it has to undo its own write.
    """
    section = _read_raw(settings_path(backup_root)).get("claude")
    value = (
        section.get("disableAccountDialog") if isinstance(section, dict) else None
    )
    return value if isinstance(value, bool) else None


def apply_disable_account_dialog(claude_settings: Path, disable: bool) -> bool:
    """Set or remove ``CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG`` in Claude Code's settings.

    Claude Code ties an open session to the account that started it and
    refuses its requests once the login changes under it. The variable turns
    that check off. Any non-empty value counts; it is taken from the process
    environment or from the ``env`` block of the user's ``settings.json`` (a
    project's cannot set it), and only sessions started after it was set are
    known to follow it. Claude Code's changelog names it from 2.1.339.

    ``claude_settings`` is that user file (``paths.get_claude_settings_path``).
    ``disable`` true stores the documented value ``"1"``; false removes the
    entry whatever it holds, and an ``env`` block left empty with it. Every
    other key is kept, text outside ASCII stays as typed, the file keeps its
    mode, and a symlinked file is written through. Returns whether the file
    changed. A file that cannot be read, parsed or written raises
    ``ConfigError`` and stays as it was.

    Called only for `cswap config set|unset claude.disableAccountDialog`. The
    file is Claude Code's and nothing locks it, so cswap edits it when the
    user asks and at no other time.
    """
    remedy = "fix it and run this again"
    raw = _read_raw_for_write(claude_settings, remedy=remedy)
    env = raw.get("env")
    if env is not None and not isinstance(env, dict):
        raise ConfigError(f'{claude_settings}: "env" is not a JSON object; {remedy}')
    if disable:
        if env is not None and env.get(CLAUDE_DISABLE_ACCOUNT_DIALOG_ENV) == "1":
            return False
        raw["env"] = {**(env or {}), CLAUDE_DISABLE_ACCOUNT_DIALOG_ENV: "1"}
    else:
        if not env or CLAUDE_DISABLE_ACCOUNT_DIALOG_ENV not in env:
            return False
        del env[CLAUDE_DISABLE_ACCOUNT_DIALOG_ENV]
        if not env:
            del raw["env"]
    try:
        mode = stat.S_IMODE(claude_settings.stat().st_mode)
    except OSError:
        mode = 0o644
    try:
        claude_settings.parent.mkdir(parents=True, exist_ok=True)
        # ensure_ascii off: Claude Code writes this file as plain UTF-8, and
        # people edit it by hand.
        text = json.dumps(raw, indent=2, ensure_ascii=False) + "\n"
        atomic_write_text(claude_settings, text, mode=mode)
    except (OSError, UnicodeEncodeError) as e:
        raise ConfigError(f"could not write {claude_settings}: {e}") from e
    return True


def read_account_check(claude_settings: Path) -> tuple[bool, list[int] | None]:
    """Whether Claude Code's account check is off in its settings file, and a
    marker that changes whenever the file is written ([mtime ns, inode, size];
    None when it cannot be read).

    Only the ``env`` block counts, set by cswap or by hand: this process's own
    environment says nothing about the chats (the background service has its
    own). A missing or unreadable file reads as "check on".
    """
    try:
        with open(claude_settings, encoding="utf-8") as f:
            info = os.fstat(f.fileno())
            raw = json.load(f)
    except (OSError, ValueError, RecursionError):
        return False, None
    env = raw.get("env") if isinstance(raw, dict) else None
    off = isinstance(env, dict) and bool(env.get(CLAUDE_DISABLE_ACCOUNT_DIALOG_ENV))
    return off, [info.st_mtime_ns, info.st_ino, info.st_size]


def account_dialog_hint_due(backup_root: Path, claude_settings: Path) -> bool:
    """Whether `cswap auto` should mention ``claude.disableAccountDialog``.

    Yes while the variable is set neither in Claude Code's file nor in this
    process's environment, which a Claude Code started from the same shell
    shares, and the user has not answered with an explicit ``false``, which
    is how someone who wants Claude Code to keep asking turns it off.
    """
    return (
        explicit_disable_account_dialog(backup_root) is not False
        and not os.environ.get(CLAUDE_DISABLE_ACCOUNT_DIALOG_ENV)
        and not read_account_check(claude_settings)[0]
    )


def load_ui_settings(backup_root: Path) -> UiSettings:
    """Load the ui section; missing/corrupt file or unknown theme → default."""
    raw = _read_raw(settings_path(backup_root))
    section = raw.get("ui")
    default = UiSettings()
    if not isinstance(section, dict):
        return default
    theme = section.get("theme", default.theme)
    if theme not in SETTING_SPECS["ui.theme"].choices:
        _logger.warning(
            "settings.json: unsupported ui.theme %r; using %r",
            theme, default.theme,
        )
        return default
    return UiSettings(theme=theme)


def load_update_settings(backup_root: Path) -> UpdateSettings:
    """Load the updates section; missing/corrupt file or non-boolean → default."""
    raw = _read_raw(settings_path(backup_root))
    section = raw.get("updates")
    default = UpdateSettings()
    if not isinstance(section, dict):
        return default
    check = section.get("check", default.check)
    if not isinstance(check, bool):
        _logger.warning(
            "settings.json: updates.check %r is not true or false; using %r",
            check, default.check,
        )
        return default
    return UpdateSettings(check=check)


def save_settings(backup_root: Path, settings: AutoSwitchSettings) -> None:
    """Write the autoswitch section, preserving unknown keys and sections."""
    path = settings_path(backup_root)
    raw = _read_raw(path)
    raw["schemaVersion"] = raw.get("schemaVersion", SETTINGS_SCHEMA_VERSION)
    section = raw.get("autoswitch")
    if not isinstance(section, dict):
        section = {}
    for field, json_key in _AUTOSWITCH_KEYS.items():
        section[json_key] = getattr(settings, field)
    raw["autoswitch"] = section
    atomic_write_json(path, raw)


def setting_spec(dotted_key: str) -> SettingSpec:
    """Look up a spec by dotted key; unknown keys raise with the valid list."""
    spec = SETTING_SPECS.get(dotted_key)
    if spec is None:
        raise ConfigError(
            f"unknown setting '{dotted_key}'\n"
            f"Valid keys: {', '.join(SETTING_SPECS)}"
        )
    return spec


_BOOL_WORDS = {
    "true": True, "1": True, "yes": True,
    "false": False, "0": False, "no": False,
}


def parse_spread_steps(text: str) -> tuple[float, ...]:
    """Strictly parse ``"50,70,80"``: numbers in 1..99.9, strictly ascending,
    at most 10. Raises ValueError with a readable message."""
    parts = [p.strip() for p in str(text).replace(" ", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError("expects pct steps such as 50,70,80")
    if len(parts) > 10:
        raise ValueError("at most 10 steps")
    steps: list[float] = []
    for part in parts:
        try:
            value = float(part.rstrip("%"))
        except ValueError:
            raise ValueError(f"'{part}' is not a number") from None
        if not math.isfinite(value) or not 1.0 <= value <= 99.9:
            raise ValueError(f"step {part} is outside 1..99.9")
        if steps and value <= steps[-1]:
            raise ValueError("steps must be strictly ascending")
        steps.append(value)
    return tuple(steps)


def normalize_spread_steps(value) -> str | None:
    """Lenient load: a valid step list in canonical form, anything else None
    (spread off)."""
    if isinstance(value, (list, tuple)):
        value = ",".join(str(v) for v in value)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        steps = parse_spread_steps(value)
    except ValueError:
        _logger.warning("settings.json: invalid autoswitch.spreadSteps %r; spread off", value)
        return None
    return ",".join(f"{v:g}" for v in steps)


def parse_setting_value(spec: SettingSpec, raw_value: str):
    """Strictly parse a CLI-provided string for `cswap config set`.

    Unlike the forgiving clamp on load, out-of-range or mistyped values raise
    ConfigError so the user learns about the problem when setting the value,
    not by silently degraded behavior at `cswap auto` time.
    """
    if spec.kind == "bool":
        # Never bool(str): bool("false") is True.
        parsed = _BOOL_WORDS.get(raw_value.strip().lower())
        if parsed is None:
            raise ConfigError(
                f"{spec.dotted} expects true or false (or 1/0, yes/no), "
                f"got '{raw_value}'"
            )
        return parsed
    if spec.kind == "choice":
        if raw_value not in spec.choices:
            raise ConfigError(
                f"{spec.dotted} must be one of: {', '.join(spec.choices)}"
            )
        return raw_value
    if spec.kind == "pause":
        text = raw_value.strip()
        if text.lower() == PAUSE_FOREVER:
            return PAUSE_FOREVER
        try:
            number = float(text)
        except ValueError:
            number = None
        if number is None or not math.isfinite(number) or number < 0:
            raise ConfigError(
                f"{spec.dotted} expects epoch seconds or 'forever', got "
                f"'{raw_value}'; 'cswap auto --pause 2h' and "
                "'cswap auto --resume' set it for you"
            )
        return number
    if spec.kind == "steps":
        try:
            steps = parse_spread_steps(raw_value)
        except ValueError as exc:
            raise ConfigError(f"{spec.dotted}: {exc}") from None
        return ",".join(f"{v:g}" for v in steps)
    if spec.kind == "string":
        value = raw_value.strip()
        if not value:
            raise ConfigError(
                f"{spec.dotted} expects a non-empty value; use "
                f"'cswap config unset {spec.dotted}' to clear it"
            )
        return value
    try:
        value = int(raw_value) if spec.kind == "int" else float(raw_value)
    except ValueError:
        noun = "an integer" if spec.kind == "int" else "a number"
        # An optional number has no spelling for "unset" here; point at the
        # command that clears it instead of leaving "none" as a dead end.
        hint = (
            f"; use 'cswap config unset {spec.dotted}' to clear it"
            if spec.default is None
            else ""
        )
        raise ConfigError(
            f"{spec.dotted} expects {noun}, got '{raw_value}'{hint}"
        ) from None
    if not spec.lo <= value <= spec.hi:
        raise ConfigError(
            f"{spec.dotted} must be between {format_setting_value(spec.lo)} "
            f"and {format_setting_value(spec.hi)}"
        )
    return value


def format_setting_value(value) -> str:
    """Render a settings value the way settings.json writes it."""
    if value is None:
        return "(none)"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _read_raw_for_write(
    path: Path, *, remedy: str = "fix or delete it before changing settings"
) -> dict:
    """Raw read for the config write path: a corrupt file errors, never {}.

    ``_read_raw``'s degrade-to-defaults is right for reads, but a
    read-modify-write starting from ``{}`` would replace a malformed (and
    maybe hand-recoverable) file with a near-empty one. ``remedy`` ends the
    error; the default suits cswap's own file, which is safe to delete.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"could not read {path}: {e}") from e
    try:
        raw = json.loads(text.strip() or "{}")  # a touched, empty file is {}
    except json.JSONDecodeError as e:
        raise ConfigError(f"{path} is not valid JSON ({e}); {remedy}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} is not a JSON object; {remedy}")
    return raw


def set_setting(backup_root: Path, dotted_key: str, raw_value: str):
    """Validate and persist one key for `cswap config set`; returns the value.

    Writes only the given key (plus schemaVersion) — deliberately not
    ``save_settings``, which writes every known key and would freeze the
    current defaults into the file, pinning users to them if a later version
    changes a default. Unknown keys and sections in the file survive.
    """
    spec = setting_spec(dotted_key)
    value = parse_setting_value(spec, raw_value)
    path = settings_path(backup_root)
    raw = _read_raw_for_write(path)
    raw["schemaVersion"] = raw.get("schemaVersion", SETTINGS_SCHEMA_VERSION)
    section = raw.get(spec.section)
    if not isinstance(section, dict):
        section = {}
    section[spec.json_key] = value
    raw[spec.section] = section
    atomic_write_json(path, raw)
    return value


def unset_setting(backup_root: Path, dotted_key: str) -> bool:
    """Remove one key from settings.json; False if it wasn't set (no write)."""
    spec = setting_spec(dotted_key)
    path = settings_path(backup_root)
    raw = _read_raw_for_write(path)
    section = raw.get(spec.section)
    if not isinstance(section, dict) or spec.json_key not in section:
        return False
    raw["schemaVersion"] = raw.get("schemaVersion", SETTINGS_SCHEMA_VERSION)
    del section[spec.json_key]
    if not section:
        del raw[spec.section]
    atomic_write_json(path, raw)
    return True


def effective_settings(backup_root: Path) -> list[tuple[SettingSpec, object, bool]]:
    """(spec, effective value, explicitly set?) per key, in registry order.

    "Set" means the key is present in the raw file — an explicit value equal
    to the default still counts — so `cswap config`'s "(default)" marker
    reflects the file, not value equality.
    """
    raw = _read_raw(settings_path(backup_root))
    loaded = {
        "autoswitch": load_settings(backup_root),
        "claude": load_claude_settings(backup_root),
        "ui": load_ui_settings(backup_root),
        "updates": load_update_settings(backup_root),
    }
    rows = []
    for spec in SETTING_SPECS.values():
        section = raw.get(spec.section)
        is_set = isinstance(section, dict) and spec.json_key in section
        rows.append((spec, getattr(loaded[spec.section], spec.field), is_set))
    return rows


def merged_with_cli(settings: AutoSwitchSettings, args) -> AutoSwitchSettings:
    """Overlay non-None CLI overrides (argparse Namespace) onto settings."""
    overrides = {}
    for attr, field in (
        ("threshold", "threshold"),
        ("weekly_threshold", "weekly_threshold"),
        ("interval", "interval_seconds"),
        ("cooldown", "cooldown_seconds"),
        ("include_api_key_accounts", "include_api_key_accounts"),
        ("model", "model"),
        ("strategy", "strategy"),
        ("reserve_mode", "reserve_mode"),
        ("window_capacity", "window_capacity"),
        ("burn_rate_line", "burn_rate_line"),
        ("spread_steps", "spread_steps"),
        ("wait_for_idle", "wait_for_idle"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            overrides[field] = value
    if not overrides:
        return settings
    return _clamped(dataclasses.replace(settings, **overrides))


def atomic_write_json(path: Path, data: dict) -> None:
    """Atomically write JSON with the backup dir's 0600/0700 modes.

    Shared by settings.json and the autoswitch state file (and any future
    machine-local state files beside them).

    **Writes THROUGH a symlink, never over it.** A rename swaps a directory
    ENTRY and does not follow links, so renaming onto a symlinked path
    DETACHES the link: the write succeeds, the content is right, and the
    link target silently stops receiving updates — until something restores
    the link (a dotfiles deploy), taking every change written since with
    it. Same shape as #192/#193, which fixed ``session.py``'s own writer;
    this is the shared JSON writer. Three consequences, each deliberate:

    - A DANGLING link still writes where it points; linking a path is a
      request to write there.
    - The temp file is created beside the RESOLVED target, so the rename
      stays on one filesystem and remains atomic (beside the LINK it would
      hit EXDEV whenever the target lives on another mount).
    - The 0700 hardening stays on the directory cswap owns. Applying it to
      the resolved parent would narrow a directory belonging to something
      else, and raise ``PermissionError`` outright when that parent is not
      ours to chmod. The written file still gets 0600, and ``mkstemp``
      creates it 0600 to begin with, so the secret is never exposed.
    """
    target = publish_target(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        # `path.parent`, NOT the target's: see the docstring.
        os.chmod(path.parent, 0o700)
    atomic_write_text(target, json.dumps(data, indent=2))

"""Export and import account data for claude-swap.

Moves the OAuth credentials and config across machines via a portable
JSON envelope. No encryption is built in — users compose their own
(e.g. `cswap --export - | gpg -c > out.gpg`).
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from claude_swap import __version__
from claude_swap.credentials import looks_like_api_key
from claude_swap.exceptions import (
    ConfigError,
    CredentialReadError,
    TransferError,
)
from claude_swap.fsutil import atomic_write_text
from claude_swap.json_output import SCHEMA_VERSION as JSON_SCHEMA_VERSION
from claude_swap.json_output import usage_from_json
from claude_swap.models import Platform, get_timestamp, normalize_alias
from claude_swap.oauth import credential_fingerprint
from claude_swap.poll_policy import parse_reset_ts

if TYPE_CHECKING:
    from claude_swap.switcher import ClaudeAccountSwitcher


FORMAT_VERSION = 1

# observe-usage: the status-line hand-over from Claude Code (see
# observe_usage). Its own document, not list --json, so its own version.
OBSERVE_SCHEMA_VERSION = 1
# Readings whose request is older than this are refused: the numbers are as
# of when the headers arrived, about when the request started. The hook dates
# a reading by the newest finished request and resends an unchanged one every
# two minutes, so in an active session a reading is a few minutes old at most.
OBSERVE_MAX_AGE_S = 600.0
# Claude Code takes its rate-limit numbers from response headers: a request
# sent before a switch keeps the previous account's token and numbers
# however late it lands, and a switch does not reset the numbers Claude Code
# holds (verified in Claude Code 2.1.311). So a reading is attributed by
# when its request was sent, and only one sent this long after the switch
# counts. The margin bounds requests other agents of the same session
# (subagents, background agents) sent before the switch: they are not in
# the main transcript, and their headers are applied only when their stream
# ends, possibly after the request dated here. A refusal costs little, since
# readings keep arriving.
OBSERVE_SWITCH_MARGIN_S = 120.0
# Timestamps may run this far ahead of the clock (a hook on another clock
# source); further out they are malformed, e.g. milliseconds, not seconds.
OBSERVE_CLOCK_SKEW_S = 60.0
# A 7-day window resets within 7 days; a reset further out is not a reading.
OBSERVE_MAX_RESET_AHEAD_S = 8 * 86400.0
# Hold collectors off the slot while readings keep arriving (see adopt).
OBSERVE_HOLD_S = 900.0
# How close a reading's window reset may be to another slot's to count as that
# slot's window. Resets come rounded (7d to the hour, 5h to ten minutes) plus
# the moment they were read, so the same window agrees to within a second and
# different accounts' 7d windows rarely share the hour.
OBSERVE_SAME_RESET_S = 300.0
# Placeholder addresses add-token gives setup-tokens and API keys.
_TOKEN_EMAIL_SUFFIX = "@token.local"

_PLATFORM_TAG = {
    Platform.MACOS: "macos",
    Platform.LINUX: "linux",
    Platform.WSL: "wsl",
    Platform.WINDOWS: "windows",
    Platform.UNKNOWN: "unknown",
}


def _eprint(msg: str) -> None:
    """Print to stderr so stdout stays pure JSON in pipe mode."""
    print(msg, file=sys.stderr)


def _parse_payload(text: str, label: str) -> dict:
    """Parse a JSON string that should decode to an object."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TransferError(f"{label} is not valid JSON: {exc}")
    if not isinstance(parsed, dict):
        raise TransferError(f"{label} must be a JSON object")
    return parsed


def _validate_imported_account(switcher: ClaudeAccountSwitcher, account: dict) -> tuple[str, str]:
    """Validate per-account fields BEFORE any filename construction.

    Defends against path traversal: email + slot number flow into f-string
    filenames in switcher._read_account_credentials etc., so they must be
    constrained before use.
    """
    if not isinstance(account, dict):
        raise TransferError("account entry must be a JSON object")

    email = account.get("email")
    if not isinstance(email, str) or not switcher._validate_email(email):
        raise TransferError(f"invalid or missing email in imported account: {email!r}")

    raw_number = account.get("number")
    if isinstance(raw_number, bool) or not isinstance(raw_number, int) or raw_number < 1:
        raise TransferError(
            f"invalid slot number in imported account ({email}): {raw_number!r}"
        )

    # Org/uuid/added must be strings (or absent). A list/dict here would
    # otherwise blow up downstream (unhashable in seen_keys, broken composite
    # key matching, garbage in sequence.json).
    for field in ("organizationUuid", "organizationName", "uuid", "added", "alias"):
        if field in account and account[field] is not None:
            if not isinstance(account[field], str):
                raise TransferError(
                    f"{field} for {email} must be a string, got {type(account[field]).__name__}"
                )

    alias = account.get("alias")
    if isinstance(alias, str):
        try:
            normalize_alias(alias)
        except ValueError as e:
            raise TransferError(f"invalid alias for {email}: {e}") from e

    return email, str(raw_number)


def _atomic_write_file(path: Path, content: str) -> None:
    """Write text atomically with 0600 perms, never exposing plaintext content
    at a world-readable mode.

    Uses ``tempfile.mkstemp`` (0600 from creation, per the process umask being
    irrelevant to it) rather than ``Path.write_text`` + a follow-up ``chmod``:
    the export payload carries live OAuth refresh tokens, and a write-then-
    chmod sequence leaves the temp file at the umask-derived default mode
    (typically world-readable) for the window between creation and the chmod
    call. The shared ``fsutil.atomic_write_text`` is that pattern.

    ``follow_symlinks=False``: the destination is a path the user typed, often
    under a shared directory such as ``/tmp``, and a symlink planted there by
    another local user must not redirect an export full of refresh tokens onto
    a file of their choosing. The rename replaces the link itself (in a sticky
    directory a foreign entry makes that rename fail, which is the right
    outcome).
    """
    if path.is_dir():
        raise TransferError(
            f"export destination must be a file path, not a directory: {path}"
        )
    atomic_write_text(path, content, follow_symlinks=False)


def _slim_config(config_obj: dict, label: str) -> dict:
    """Reduce a parsed ~/.claude.json to just the keys a switch will consume.

    Today, only `oauthAccount` is read back during a switch. Stripping the
    rest at export time keeps cross-machine transfers small and avoids
    leaking source-machine identity (userID, anonymousId, absolute paths,
    cached feature flags) into the destination.
    """
    oauth = config_obj.get("oauthAccount")
    if not isinstance(oauth, dict):
        raise TransferError(
            f"{label} is missing oauthAccount — cannot export"
        )
    return {"oauthAccount": oauth}


def _slim_credentials(creds_obj: dict) -> dict:
    """Reduce an OAuth credential object to the account's own login.

    The siblings of ``claudeAiOauth`` are either machine-shared MCP/plugin
    OAuth state — owned by whichever machine the export lands on and
    replaced from the live credential at activation anyway (#135) — or
    device-bound (``trustedDeviceToken``), meaningless off-device. Both are
    secret surface with no cross-machine value. Legacy shapes without
    ``claudeAiOauth`` export verbatim; ``--full`` (same-PC backup) skips
    this and keeps the whole blob.
    """
    if "claudeAiOauth" not in creds_obj:
        return creds_obj
    return {"claudeAiOauth": creds_obj["claudeAiOauth"]}


def export_accounts(
    switcher: ClaudeAccountSwitcher,
    destination: str,
    account: str | None = None,
    full: bool = False,
) -> None:
    """Export accounts to a JSON file or stdout.

    Args:
        switcher: Initialized ClaudeAccountSwitcher.
        destination: File path, or "-" for stdout.
        account: Optional NUM|EMAIL to limit export to a single account.
        full: When True, include the entire ~/.claude.json snapshot and the
            entire credential object per account (same-PC backup). Default
            False writes only oauthAccount and the account's own
            claudeAiOauth login.

    Raises:
        TransferError: malformed/missing data, unknown account.
        CredentialReadError: failed to read credentials.
    """
    sequence_data = switcher._get_sequence_data_migrated()
    if not sequence_data or not sequence_data.get("accounts"):
        raise TransferError("no accounts to export — run cswap --add-account first")

    accounts_map = sequence_data["accounts"]

    # Resolve which account numbers to export. When the user named a specific
    # account, missing backup data is a hard failure (they asked for that one);
    # in the all-accounts case we skip broken slots with a warning so one
    # damaged slot doesn't poison the whole backup.
    explicit_account = account is not None
    if explicit_account:
        resolved = switcher._resolve_account_identifier(account)
        if resolved is None or resolved not in accounts_map:
            raise TransferError(f"account not found: {account}")
        target_nums = [resolved]
    else:
        target_nums = sorted(accounts_map.keys(), key=int)

    # Identify the live active account (live vault has fresher tokens than backup)
    current_identity = switcher._get_current_account()

    accounts_payload: list[dict[str, Any]] = []
    for num in target_nums:
        record = accounts_map[num]
        email = record.get("email", "")
        org_uuid = record.get("organizationUuid", "") or ""

        is_active = (
            current_identity is not None
            and current_identity[0] == email
            and current_identity[1] == org_uuid
        )

        if is_active:
            creds_text = switcher._read_credentials()
            if not creds_text:
                raise CredentialReadError(
                    f"failed to read live credentials for active account {email}"
                )
            config_path = switcher._get_claude_config_path()
            if not config_path.exists():
                raise ConfigError("Claude config file not found")
            config_text = config_path.read_text(encoding="utf-8")
        else:
            creds_text = switcher._read_account_credentials(num, email)
            config_text = switcher._read_account_config(num, email)
            if not creds_text or not config_text:
                if explicit_account:
                    if not creds_text:
                        raise CredentialReadError(
                            f"no backup credentials found for account {num} ({email})"
                        )
                    raise ConfigError(
                        f"no backup config found for account {num} ({email})"
                    )
                _eprint(
                    f"Skipping Account-{num} ({email}): no stored "
                    f"credentials/config — re-add with: "
                    f"cswap --add-account --slot {num}"
                )
                continue

        config_obj = _parse_payload(config_text, f"config for {email}")
        if not full:
            config_obj = _slim_config(config_obj, f"config for {email}")

        # API-key accounts store the credential as a raw ``sk-ant-…`` string,
        # not OAuth JSON — carry it verbatim (and tag the kind) so the JSON parse
        # below doesn't choke and import can restore it as-is.
        is_api_key = looks_like_api_key(creds_text)
        if is_api_key:
            creds_payload: Any = creds_text.strip()
        else:
            creds_payload = _parse_payload(creds_text, f"credentials for {email}")
            if not full:
                creds_payload = _slim_credentials(creds_payload)
        entry: dict[str, Any] = {
            "number": int(num),
            "email": email,
            "uuid": record.get("uuid", ""),
            "organizationUuid": org_uuid,
            "organizationName": record.get("organizationName", "") or "",
            "added": record.get("added", ""),
            "credentials": creds_payload,
            "config": config_obj,
        }
        if is_api_key:
            entry["kind"] = "api_key"
        if record.get("alias"):
            entry["alias"] = record["alias"]
        accounts_payload.append(entry)

    if not accounts_payload:
        raise TransferError(
            "no exportable accounts — all managed slots are missing stored "
            "credentials/config. Re-add with: cswap --add-account --slot <number>"
        )

    # Only carry activeAccountNumber if that slot is actually present in the
    # payload — otherwise import would reference an account that isn't there
    # (e.g., the recorded active slot was skipped due to missing backup).
    recorded_active = sequence_data.get("activeAccountNumber")
    exported_nums = {a["number"] for a in accounts_payload}
    active_in_payload = (
        recorded_active if recorded_active in exported_nums else None
    )

    envelope = {
        "version": FORMAT_VERSION,
        "exportedAt": get_timestamp(),
        "exportedFrom": _PLATFORM_TAG.get(switcher.platform, "unknown"),
        "swapVersion": __version__,
        "encrypted": False,
        "activeAccountNumber": active_in_payload,
        "accounts": accounts_payload,
    }

    serialized = json.dumps(envelope, indent=2)

    if destination == "-":
        sys.stdout.write(serialized)
        sys.stdout.write("\n")
        sys.stdout.flush()
        return

    out_path = Path(destination).expanduser()
    _atomic_write_file(out_path, serialized + "\n")
    _eprint(f"Exported {len(accounts_payload)} account(s) to {out_path}")


def import_accounts(
    switcher: ClaudeAccountSwitcher,
    source: str,
    force: bool = False,
) -> None:
    """Import accounts from a JSON file or stdin.

    Args:
        switcher: Initialized ClaudeAccountSwitcher.
        source: File path, or "-" for stdin.
        force: When True, overwrites the existing matching slot in place.
            Without it, existing accounts are skipped — unless the slot is
            quarantined as refresh-token-dead, which a plain import replaces
            (auto-heal, issue #136).

    Raises:
        TransferError: malformed file, version mismatch, encrypted payload.
    """
    if source == "-":
        text = sys.stdin.read()
    else:
        in_path = Path(source).expanduser()
        if not in_path.exists():
            raise TransferError(f"import file not found: {in_path}")
        text = in_path.read_text(encoding="utf-8")

    try:
        envelope = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TransferError(f"export file is not valid JSON: {exc}")

    if not isinstance(envelope, dict):
        raise TransferError("export file must be a JSON object")

    version = envelope.get("version")
    if version != FORMAT_VERSION:
        raise TransferError(
            f"unsupported export version: {version!r} (expected {FORMAT_VERSION})"
        )

    if envelope.get("encrypted") is True:
        raise TransferError(
            "encrypted exports are not supported in this version — "
            "decrypt before piping (e.g. gpg -d backup.gpg | cswap --import -)"
        )

    accounts = envelope.get("accounts")
    if not isinstance(accounts, list) or not accounts:
        raise TransferError("export file has no accounts to import")

    # Pass 1: validate every account before any writes. A malformed account
    # later in the list must not leave earlier accounts half-imported.
    local_data = switcher._get_sequence_data_migrated() or {}
    local_aliases: dict[str, tuple[str, str]] = {
        (acc.get("alias") or "").lower(): (
            acc.get("email", ""), acc.get("organizationUuid", "") or "",
        )
        for acc in local_data.get("accounts", {}).values()
        if acc.get("alias")
    }
    normalized: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    seen_aliases: set[str] = set()
    for raw in accounts:
        email, exported_num = _validate_imported_account(switcher, raw)
        org_uuid = raw.get("organizationUuid", "") or ""
        creds_obj = raw.get("credentials")
        config_obj = raw.get("config")
        if not isinstance(config_obj, dict):
            raise TransferError(f"config for {email} must be a JSON object")
        # API-key accounts carry the credential as a raw string; OAuth accounts
        # carry a JSON object.
        is_api_key = raw.get("kind") == "api_key" or isinstance(creds_obj, str)
        if is_api_key:
            if not (isinstance(creds_obj, str) and looks_like_api_key(creds_obj)):
                raise TransferError(
                    f"API-key credentials for {email} must be a raw sk-ant-… key "
                    "(not an OAuth token)"
                )
            creds_text = creds_obj.strip()
        else:
            if not isinstance(creds_obj, dict):
                raise TransferError(
                    f"credentials for {email} must be a JSON object"
                )
            creds_text = json.dumps(creds_obj)
        key = (email, org_uuid)
        if key in seen_keys:
            raise TransferError(
                f"duplicate account in export: {email} (org={org_uuid or 'personal'})"
            )
        seen_keys.add(key)

        alias = raw.get("alias") or None
        if alias:
            alias_key = normalize_alias(alias)  # already validated in pass-1 above
            if alias_key in seen_aliases:
                raise TransferError(f"duplicate alias in export: {alias_key}")
            seen_aliases.add(alias_key)
            owner = local_aliases.get(alias_key)
            if owner is not None and owner != (email, org_uuid):
                _eprint(
                    f"Warning: alias '{alias_key}' for {email} already used by an "
                    "existing account, dropping the imported alias"
                )
                alias = None
            else:
                alias = alias_key

        normalized.append(
            {
                "email": email,
                "exported_num": exported_num,
                "org_uuid": org_uuid,
                "org_name": raw.get("organizationName", "") or "",
                "uuid": raw.get("uuid", "") or "",
                "added": raw.get("added") or get_timestamp(),
                "kind": "api_key" if is_api_key else "oauth",
                "alias": alias,
                "creds_text": creds_text,
                "config_text": json.dumps(config_obj, indent=2),
            }
        )

    # Pass 2: writes. Validation is complete; remaining failures (disk I/O,
    # keyring) are environmental and don't reflect on the file's integrity.
    switcher._setup_directories()
    switcher._init_sequence_file()

    imported = 0
    skipped = 0
    overwritten = 0
    replaced = 0
    written_slots: set[str] = set()

    # Track where the envelope's active account ended up locally. We can't
    # just look up envelope_active in the final account map afterwards: the
    # destination may already have an unrelated account at that slot number,
    # while the envelope's active account got allocated to a different slot.
    envelope_active = envelope.get("activeAccountNumber")
    envelope_active_str = (
        str(envelope_active) if isinstance(envelope_active, int) else None
    )
    resolved_active_slot: str | None = None

    for entry in normalized:
        is_envelope_active = (
            envelope_active_str is not None
            and entry["exported_num"] == envelope_active_str
        )

        # Re-read sequence each iteration so per-account writes see prior updates
        data = switcher._get_sequence_data_migrated() or {
            "activeAccountNumber": None,
            "lastUpdated": get_timestamp(),
            "sequence": [],
            "accounts": {},
        }
        existing_slot = switcher._find_account_slot(
            data, entry["email"], entry["org_uuid"]
        )

        if existing_slot is not None:
            if force:
                outcome = "overwrote"
                # Snapshot the row before the write path's clear_dead_token
                # wipes it, so the "Overwrote" print can say the strike was
                # lifted. Silence here is how issue #218 read a lifted-then-
                # honestly-re-condemned strike as a clear that never happened.
                # Identity-guarded: a foreign row reads blank, so only this
                # account's own verdict narrates.
                row = switcher._usage_store.entries(
                    {existing_slot: (entry["email"], entry["org_uuid"])}
                )[existing_slot]
                had_strike = row.auth_dead_strikes > 0
                same_generation = (
                    row.struck_fingerprint is not None
                    and credential_fingerprint(entry["creds_text"])
                    == row.struck_fingerprint
                )
            elif switcher._slot_token_dead(existing_slot, entry["email"]):
                # Narrow auto-heal (issue #136): a plain import replaces a
                # slot iff its identity-matched usage row is quarantined as
                # refresh-token-dead. The verdict normally postdates the
                # slot's last credential write, so the heal targets creds that
                # failed after being stored (known exception and full
                # trade-off: INVESTIGATION-import-dead-token.md). Identity-
                # guarded — a stale row for a different account returns an
                # empty entry — so healthy slots still require --force. Never
                # triggered by the live store's "no credentials" state, which
                # isn't attributable to the backup.
                outcome = "replaced"
            else:
                _eprint(
                    f"Skipped {entry['email']} (already exists, use --force)"
                )
                skipped += 1
                # Even when skipped, the envelope's active account exists
                # locally — record where so we can seed activeAccountNumber.
                if is_envelope_active:
                    resolved_active_slot = existing_slot
                continue
            target_num = existing_slot
            # The credential write below invalidates the slot's non-live
            # session profile (chokepoint in _write_account_credentials), so
            # the next `cswap run` re-bootstraps from the imported creds. A
            # live session keeps running on its own copy — warn about it.
            live_pids = switcher._live_session_pids(target_num, entry["email"])
            if live_pids:
                _eprint(
                    f"Warning: {entry['email']} (slot {target_num}) has a live "
                    f"session-mode instance (PID {', '.join(map(str, live_pids))}); "
                    "its session profile keeps the pre-import credentials until "
                    "it is restarted via 'cswap run'."
                )
        else:
            if entry["exported_num"] not in data.get("accounts", {}):
                target_num = entry["exported_num"]
            else:
                target_num = str(switcher._get_next_account_number())
            outcome = "imported"

        switcher._write_account_credentials(
            target_num, entry["email"], entry["creds_text"]
        )
        switcher._write_account_config(
            target_num, entry["email"], entry["config_text"]
        )
        # Every successful import write introduces credential material whose
        # previous auth verdict is no longer authoritative, so lift any
        # dead-token quarantine on this slot (mirrors add_account / the
        # add-token paths). This clears for both "imported" and "overwrote":
        # account removal doesn't prune usage.json, so re-importing a removed
        # identity into the same slot would otherwise stay quarantined and
        # never re-fetch to prove the imported token — issue #138.
        switcher._usage_store.clear_dead_token(
            [target_num], {target_num: (entry["email"], entry["org_uuid"])}
        )

        data.setdefault("accounts", {})
        data.setdefault("sequence", [])
        new_record = {
            "email": entry["email"],
            "uuid": entry["uuid"],
            "organizationUuid": entry["org_uuid"],
            "organizationName": entry["org_name"],
            "added": entry["added"],
        }
        if entry["kind"] == "api_key":
            new_record["kind"] = "api_key"
        if entry.get("alias"):
            new_record["alias"] = entry["alias"]
        data["accounts"][target_num] = new_record
        if int(target_num) not in data["sequence"]:
            data["sequence"].append(int(target_num))
            data["sequence"].sort()
        data["lastUpdated"] = get_timestamp()
        switcher._write_json(switcher.sequence_file, data)

        if is_envelope_active:
            resolved_active_slot = target_num
        written_slots.add(target_num)

        if outcome == "overwrote":
            _eprint(f"Overwrote {entry['email']} (slot {target_num})")
            if had_strike:
                # Store-fact wording on purpose: import rewrites the backup,
                # so for the active slot the next poll may still exercise the
                # live credentials — promise only what actually happened.
                _eprint("  └ cleared this slot's stored dead-token strike")
                if same_generation:
                    # "credential generation" / "permanent auth failure", not
                    # "refresh-token generation" / "invalid_grant": strikes
                    # also come from no_refresh_token, where the condemned
                    # blob has no refresh token and fingerprints by content.
                    _eprint(
                        "  └ this import holds the same credential "
                        "generation the strike condemned; another permanent "
                        "auth failure will quarantine it again — recover "
                        "with a newer export or a re-login"
                    )
            overwritten += 1
        elif outcome == "replaced":
            # Describe the observed trigger (the quarantine verdict), not the
            # token itself — a stale verdict can sit over newer working creds.
            _eprint(
                f"Replaced {entry['email']} (slot {target_num} was "
                "quarantined: refresh token dead)"
            )
            replaced += 1
        else:
            _eprint(f"Imported {entry['email']} → slot {target_num}")
            imported += 1

    # Migration UX: if the destination has no recorded active account
    # (clean home, no prior preference), seed activeAccountNumber from the
    # *resolved* slot of the envelope's active account — not the envelope's
    # raw slot number, which may already be occupied locally by an unrelated
    # account. If the user already has an active selection locally, leave it.
    final = switcher._get_sequence_data()
    if (
        final is not None
        and final.get("activeAccountNumber") in (None, 0)
        and resolved_active_slot is not None
    ):
        final["activeAccountNumber"] = int(resolved_active_slot)
        final["lastUpdated"] = get_timestamp()
        switcher._write_json(switcher.sequence_file, final)

    # "replaced" gets its own count — the user must be able to distinguish
    # "I forced this" from "cswap healed this". Appended only when it
    # happened, keeping the common-case summary stable.
    summary = (
        f"Done: {imported} imported, {overwritten} overwritten, {skipped} skipped"
    )
    if replaced:
        summary += f", {replaced} replaced (dead token)"
    _eprint(summary)

    # If we just rewrote the stored backup for the account that is the current
    # live login, a plain switch would back the (possibly stale) live
    # credentials up over it (issue #79) — point at the explicit activation
    # path instead.
    identity = switcher._get_current_account()
    if identity is not None and final is not None:
        live_slot = switcher._find_account_slot(final, identity[0], identity[1])
        if live_slot is not None and live_slot in written_slots:
            _eprint(
                f"Note: {identity[0]} is your current live login — activate the "
                f"imported credentials with: cswap --switch-to {live_slot} --force"
            )


def import_usage(
    switcher: ClaudeAccountSwitcher,
    source: str,
    hold_s: float | None = None,
) -> None:
    """Adopt usage readings another machine took, from its ``cswap list --json``.

    For machines that hold the same accounts: when they share a login (moved
    with ``export``/``import``) or the account is budgeted per account rather
    than per token (see poll_policy), every machine polling it spends one
    usage-endpoint budget, so a script can let one machine poll and hand its
    readings to the rest.

    Each row with decision-grade usage (``usageStatus`` "ok") is matched to a
    local slot by (email, organizationUuid), the key ``import`` uses, and
    handed to :meth:`UsageStore.adopt` with ``usageAgeSeconds`` as its age.
    Rows without usage, and accounts not managed here, are skipped. With
    ``hold_s``, no local collector fetches the matched accounts for that long
    (bounded; see ``adopt``); 0 lifts an earlier hold, ``None`` keeps it.

    Args:
        switcher: Initialized ClaudeAccountSwitcher.
        source: File path, or "-" for stdin.
        hold_s: Seconds no local collector may fetch the matched accounts,
            0 to lift an earlier hold, None to leave it as it is.

    Raises:
        TransferError: malformed document or unsupported schema version.
    """
    if source == "-":
        text = sys.stdin.read()
    else:
        in_path = Path(source).expanduser()
        if not in_path.exists():
            raise TransferError(f"usage file not found: {in_path}")
        text = in_path.read_text(encoding="utf-8")

    document = _parse_payload(text, "usage document")
    version = document.get("schemaVersion")
    if version != JSON_SCHEMA_VERSION:
        raise TransferError(
            f"unsupported usage document schemaVersion: {version!r} "
            f"(expected {JSON_SCHEMA_VERSION}, as printed by 'cswap list --json')"
        )
    rows = document.get("accounts")
    if not isinstance(rows, list):
        raise TransferError("usage document has no accounts list")

    # Validate every row before writing any, as import_accounts does: a
    # malformed row later in the list must not leave earlier ones adopted.
    local_data = switcher._get_sequence_data_migrated() or {}
    readings: dict[str, tuple[dict, float]] = {}
    identities: dict[str, tuple[str, str]] = {}
    skipped = 0
    for row in rows:
        if not isinstance(row, dict):
            raise TransferError("each account row must be a JSON object")
        email = row.get("email")
        org_uuid = row.get("organizationUuid") or ""
        if not isinstance(email, str) or not email or not isinstance(org_uuid, str):
            raise TransferError("each account row needs an email and an organizationUuid")
        if row.get("usageStatus") != "ok":
            skipped += 1
            continue
        age_s = row.get("usageAgeSeconds")
        if (
            not isinstance(age_s, (int, float))
            or isinstance(age_s, bool)
            or not math.isfinite(age_s)
            or age_s < 0
        ):
            raise TransferError(
                f"usageAgeSeconds for {email} must be a non-negative number"
            )
        try:
            usage = usage_from_json(row.get("usage"))
        except ValueError as exc:
            raise TransferError(f"usage for {email}: {exc}")
        num = switcher._find_account_slot(local_data, email, org_uuid)
        if num is None:
            skipped += 1
            continue
        if num in readings:
            raise TransferError(
                f"duplicate account in usage document: {email} "
                f"(org={org_uuid or 'personal'})"
            )
        readings[num] = (usage, float(age_s))
        identities[num] = (email, org_uuid)

    adopted = switcher._usage_store.adopt(readings, identities, hold_s=hold_s)
    for num, (email, _org_uuid) in identities.items():
        if num in adopted:
            _eprint(f"Adopted usage for {email} → slot {num}")
        else:
            _eprint(f"Kept slot {num}'s own reading for {email}: it is newer")
    summary = (
        f"Done: {len(adopted)} adopted, {len(readings) - len(adopted)} kept, "
        f"{skipped} skipped"
    )
    if hold_s is not None and readings:
        summary += (
            f"; fetching held for up to {hold_s:.0f}s" if hold_s > 0 else "; holds lifted"
        )
    _eprint(summary)


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _observed_window(window: object, label: str, now: float) -> dict | None:
    """One status-line window as a ``usage`` JSON window, None once it reset."""
    if not isinstance(window, dict):
        raise TransferError(f"{label} must be an object")
    pct = window.get("pct")
    if not _finite_number(pct) or pct < 0:
        raise TransferError(f"{label}.pct must be a number from 0 to 100")
    # At the limit Claude Code can report a little over 100 (e.g. 100.4).
    pct = min(pct, 100)
    resets_at = window.get("resetsAt")
    if not _finite_number(resets_at):
        raise TransferError(f"{label}.resetsAt must be epoch seconds")
    if resets_at > now + OBSERVE_MAX_RESET_AHEAD_S:
        raise TransferError(f"{label}.resetsAt is too far in the future")
    if resets_at <= now:
        return None
    iso = datetime.fromtimestamp(resets_at, timezone.utc).isoformat()
    return {"pct": pct, "resetsAt": iso}


def _same_window_as(
    switcher: ClaudeAccountSwitcher, num: str, windows: dict, now: float
) -> str | None:
    """Another slot whose stored reading has the window this reading shows.

    A window's reset time belongs to one account, so a reading whose 7d reset
    matches another slot's (its 5h reset when it has no 7d window: 5h resets
    are coarser and agree across accounts more often) is that slot's numbers,
    still in a session's rate-limit state after a switch, whatever the
    timing said. A slot with no stored reading cannot be told apart.
    """
    key, stored_key = (
        ("sevenDay", "seven_day") if "sevenDay" in windows else ("fiveHour", "five_hour")
    )
    seen = parse_reset_ts(windows[key]["resetsAt"])
    if seen is None:
        return None
    for other, row in switcher._usage_store._read_rows().items():
        last_good = row.get("lastGood") if isinstance(row, dict) else None
        if other == num or not isinstance(last_good, dict):
            continue
        window = last_good.get(stored_key)
        reset = parse_reset_ts(window.get("resets_at")) if isinstance(window, dict) else None
        if reset is not None and reset > now and abs(reset - seen) <= OBSERVE_SAME_RESET_S:
            return other
    return None


def _not_own_window(
    switcher: ClaudeAccountSwitcher, num: str, windows: dict, now: float
) -> bool:
    """The reading's 7d reset differs from the slot's stored, unexpired one.

    A 7d reset does not move until its window rolls over, so that is another
    account's reading. Nothing stored, or a stored window already past its
    reset, cannot be told apart.
    """
    if "sevenDay" not in windows:
        return False
    seen = parse_reset_ts(windows["sevenDay"]["resetsAt"])
    row = switcher._usage_store._read_rows().get(num)
    last_good = row.get("lastGood") if isinstance(row, dict) else None
    window = last_good.get("seven_day") if isinstance(last_good, dict) else None
    reset = parse_reset_ts(window.get("resets_at")) if isinstance(window, dict) else None
    if seen is None or reset is None or reset <= now:
        return False
    return abs(reset - seen) > OBSERVE_SAME_RESET_S


def _last_switch_at(switcher: ClaudeAccountSwitcher) -> float | None:
    """When cswap last switched accounts, as the newest of what a switch leaves.

    The switch history and the engine's ``lastSwitchAt`` are written only
    after the switch lock is released, seconds after the live login changed,
    so the files the switch rewrites under the lock count too: the live
    credentials file (absent with Keychain storage; its contents are never
    read) and ``sequence.json``. Both are also rewritten for other reasons
    (Claude Code's own token refresh, slot edits), which only makes the
    guard stricter.
    """
    from claude_swap.autoswitch import STATE_FILENAME
    from claude_swap.autoswitch_files import read_history
    from claude_swap.paths import get_credentials_path

    root = switcher.backup_dir
    times: list[float] = []
    for path in (get_credentials_path(), switcher.sequence_file):
        try:
            times.append(path.stat().st_mtime)
        except OSError:
            pass
    history = read_history(root, limit=1)
    if history and _finite_number(history[0].get("at")):
        times.append(float(history[0]["at"]))
    try:
        state = json.loads((root / STATE_FILENAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        state = None
    if isinstance(state, dict) and _finite_number(state.get("lastSwitchAt")):
        times.append(float(state["lastSwitchAt"]))
    return max(times) if times else None


def observe_usage(switcher: ClaudeAccountSwitcher, source: str) -> None:
    """Adopt the 5h/7d usage Claude Code's status line saw for the active slot.

    A setup-token (``add-token``) cannot read the usage endpoint, but Claude
    Code gets the same numbers from response headers and passes them to its
    status line; a status-line hook hands them here. The document carries no
    identity, so the reading is attributed to the live login's slot, and only
    when the session uses the live login (not a token from an environment
    variable, ``tokenFromEnv``), that slot is an OAuth-kind slot (setup-tokens
    included), and the request behind the reading is recent and was sent late
    enough after cswap's last switch (``OBSERVE_SWITCH_MARGIN_S``) to have been
    made with this slot's token. The reading is dated by that request
    (``requestedAt``). Timing cannot see every request in a session (an
    interrupted reply, background agents retrying on the old token), so a
    reading whose window reset is another slot's is refused too
    (``_same_window_as``), and so is one on a polled slot whose 7d reset is not
    the slot's own (``_not_own_window``: a session on a login cswap does not
    manage).

    Refusals are not errors: one line on stderr says why and nothing is
    written. Newest measurement wins, polled or observed. Only a setup-token
    slot, which cannot be polled, is held off collectors (``OBSERVE_HOLD_S``);
    on a polled slot the reading's 5h and 7d windows go over the stored
    reading, keeping its per-model windows and spend, and polling goes on.

    Args:
        switcher: Initialized ClaudeAccountSwitcher.
        source: File path, or "-" for stdin.

    Raises:
        TransferError: malformed document or unsupported schema version.
    """
    if source == "-":
        text = sys.stdin.read()
    else:
        in_path = Path(source).expanduser()
        if not in_path.exists():
            raise TransferError(f"observation file not found: {in_path}")
        text = in_path.read_text(encoding="utf-8")

    document = _parse_payload(text, "usage observation")
    version = document.get("schemaVersion")
    if version != OBSERVE_SCHEMA_VERSION:
        raise TransferError(
            f"unsupported usage observation schemaVersion: {version!r} "
            f"(expected {OBSERVE_SCHEMA_VERSION})"
        )
    # Validate the whole document before deciding anything, so a malformed
    # one fails the same way whichever slot is active.
    now = time.time()
    observed_at = document.get("observedAt")
    if not _finite_number(observed_at):
        raise TransferError("observedAt must be epoch seconds")
    if observed_at > now + OBSERVE_CLOCK_SKEW_S:
        raise TransferError("observedAt is in the future (not epoch seconds?)")
    latest = max(now, observed_at) + OBSERVE_CLOCK_SKEW_S
    responded_at = document.get("respondedAt")
    requested_at = document.get("requestedAt")
    for key, value in (("respondedAt", responded_at), ("requestedAt", requested_at)):
        if value is None:
            continue
        if not _finite_number(value):
            raise TransferError(f"{key} must be epoch seconds or null")
        if value > latest:
            raise TransferError(f"{key} is in the future (not epoch seconds?)")
    if (
        requested_at is not None
        and responded_at is not None
        and requested_at > responded_at + 1
    ):
        raise TransferError("requestedAt is after respondedAt")
    token_from_env = document.get("tokenFromEnv", False)
    if not isinstance(token_from_env, bool):
        raise TransferError("tokenFromEnv must be true or false")
    if "fiveHour" not in document and "sevenDay" not in document:
        raise TransferError("usage observation has neither fiveHour nor sevenDay")

    windows: dict = {}
    for key in ("fiveHour", "sevenDay"):
        if key in document:
            window = _observed_window(document[key], key, now)
            if window is not None:
                windows[key] = window
    usage: dict = {}
    if windows:
        try:
            usage = usage_from_json(windows)
        except ValueError as exc:
            raise TransferError(f"usage observation: {exc}")

    if token_from_env:
        _eprint(
            "Refused: the session takes its login from an environment "
            "variable, not necessarily the active slot's"
        )
        return
    num = switcher.current_account_number()
    if num is None:
        _eprint("Refused: no active cswap account")
        return
    record = (switcher._get_sequence_data() or {}).get("accounts", {}).get(num, {})
    email = record.get("email", "")
    if switcher.account_kind_for(num) != "oauth":
        _eprint(f"Refused: slot {num} is not an OAuth or setup-token account")
        return
    # Setup-token slots cannot be polled at all, so a reading holds the
    # collector off them; an OAuth slot keeps its own polling and the reading
    # only adds a newer point (newest wins by measurement time either way).
    is_token = email.endswith(_TOKEN_EMAIL_SUFFIX)
    if not windows:
        _eprint(f"Refused: every window in the reading for slot {num} has reset")
        return
    if requested_at is None:
        _eprint(f"Refused: no request time to date the reading for slot {num}")
        return
    if now - requested_at > OBSERVE_MAX_AGE_S:
        _eprint(
            f"Refused: the reading for slot {num} is "
            f"{now - requested_at:.0f}s old (limit {OBSERVE_MAX_AGE_S:.0f}s)"
        )
        return
    switched_at = _last_switch_at(switcher)
    if switched_at is not None and requested_at <= switched_at + OBSERVE_SWITCH_MARGIN_S:
        _eprint(
            f"Refused: the request behind the reading for slot {num} was not "
            f"sent at least {OBSERVE_SWITCH_MARGIN_S:.0f}s after the last switch"
        )
        return
    other = _same_window_as(switcher, num, windows, now)
    if other is not None:
        _eprint(
            f"Refused: the reading for slot {num} shows slot {other}'s usage "
            "window (the session has not had a reply on this slot's login yet)"
        )
        return
    if not is_token and _not_own_window(switcher, num, windows, now):
        _eprint(
            f"Refused: the reading for slot {num} shows a weekly reset that is "
            "not this slot's (a session on another login?)"
        )
        return

    org_uuid = record.get("organizationUuid") or ""
    adopted = switcher._usage_store.adopt(
        {num: (usage, max(0.0, now - requested_at))},
        {num: (email, org_uuid)},
        hold_s=OBSERVE_HOLD_S if is_token else None,
        merge_windows=not is_token,
    )
    if num in adopted:
        _eprint(f"Adopted usage for slot {num}")
    else:
        _eprint(f"Kept slot {num}'s own reading: it is newer")

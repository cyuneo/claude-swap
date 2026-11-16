"""Whose login the live credential actually is, for the JSON views.

The account record (``.claude.json``) and the credential file can disagree
(a config split, a running session that cached its name at start), so the
record-active slot is not proof of which account requests go out as. The
profile endpoint answers that; this module asks it at most once per
invocation, and only when the live credential's fingerprint changed or the
cached answer is old. The cache holds hashes and the resolved identity only,
never a token.
"""

from __future__ import annotations

import json
import logging
import time

from claude_swap import oauth
from claude_swap.credentials import looks_like_api_key
from claude_swap.fsutil import atomic_write_text

CACHE_FILENAME = "live_identity.json"
# A verified answer is re-checked after this long; a failed one sooner.
MAX_AGE_S = 600
ERROR_RETRY_S = 60

_logger = logging.getLogger(__name__)


def _slot_for_profile(data: dict, entry: dict) -> int | None:
    """Managed slot of a resolved identity, by the switch-time rules: a uuid
    match whose org agrees when both sides have one (one user can be in
    several orgs, so several slots may share a uuid: the org picks), then
    (email, org) when the response carried an organization block, never a
    slot whose stored uuid is another account's."""
    accounts = data.get("accounts", {})
    uuid = (entry.get("uuid") or "").strip()
    email, org = entry.get("email"), entry.get("organizationUuid")
    if uuid:
        compatible = []
        for num, acct in accounts.items():
            if (acct.get("uuid") or "").strip() != uuid:
                continue
            own_org = acct.get("organizationUuid") or ""
            if org and own_org and own_org != org:
                continue
            if org and own_org == org:
                return int(num)
            compatible.append(num)
        if compatible:
            return int(compatible[0])
    if email and org is not None:
        for num, acct in accounts.items():
            own_uuid = (acct.get("uuid") or "").strip()
            if uuid and own_uuid and own_uuid != uuid:
                continue
            if (acct.get("email") == email
                    and (acct.get("organizationUuid") or "") == org):
                return int(num)
    return None


def live_identity(switcher, now: float | None = None) -> dict | None:
    """``{"email", "slot", "verifiedAt", "method"}`` for the live credential,
    or None when there is no OAuth login to ask about (logged out, API key).

    ``method`` is ``"profile"`` (resolved by the profile endpoint at
    ``verifiedAt``), ``"unverifiable"`` (a setup-token: no call is made) or
    ``"error"`` (the lookup failed or the access token has expired).
    ``slot`` is the managed slot number the identity belongs to, None when
    no slot is that account. Never raises."""
    from claude_swap.switcher import is_setup_token_credential

    now = time.time() if now is None else now
    try:
        creds = switcher._read_active_credentials().value or ""
    except Exception:
        _logger.debug("Live credential unreadable", exc_info=True)
        return None
    if not creds or looks_like_api_key(creds):
        return None
    if is_setup_token_credential(creds):
        return {"email": None, "slot": None, "verifiedAt": None,
                "method": "unverifiable"}
    fp = oauth.credential_fingerprint(creds)
    path = switcher.backup_dir / "cache" / CACHE_FILENAME
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cached, dict) or cached.get("fingerprint") != fp:
            cached = None
    except (OSError, ValueError):
        cached = None

    entry = cached
    checked = cached.get("checkedAt") if cached else None
    max_age = MAX_AGE_S if cached and cached.get("method") == "profile" else ERROR_RETRY_S
    if not (isinstance(checked, (int, float)) and 0 <= now - checked < max_age):
        oauth_data = oauth.extract_oauth_data(creds) or {}
        token = oauth_data.get("accessToken")
        profile = None
        if isinstance(token, str) and token and not oauth.is_oauth_token_expired(
            oauth_data.get("expiresAt")
        ):
            profile = oauth.fetch_oauth_profile(token)
        if profile:
            entry = {
                "fingerprint": fp, "method": "profile",
                "uuid": profile.get("uuid"), "email": profile.get("email"),
                "organizationUuid": profile.get("organizationUuid"),
                "verifiedAt": now, "checkedAt": now,
            }
        elif cached and cached.get("method") == "profile":
            # A lineage's owner does not change: keep the earlier answer,
            # with its own verifiedAt, until the next check.
            entry = dict(cached, checkedAt=now)
        else:
            entry = {"fingerprint": fp, "method": "error", "checkedAt": now}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(path, json.dumps(entry))
        except OSError:
            _logger.debug("Live identity cache not written", exc_info=True)

    if entry.get("method") != "profile":
        return {"email": None, "slot": None, "verifiedAt": None,
                "method": "error"}
    data = switcher._get_sequence_data() or {}
    return {
        "email": entry.get("email"),
        "slot": _slot_for_profile(data, entry),
        "verifiedAt": entry.get("verifiedAt"),
        "method": "profile",
    }

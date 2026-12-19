"""Path resolution for Claude Code config and credential files.

Mirrors claude-code's own resolution so cswap reads and writes the same files
claude-code does. Key rules (from claude-code source):

- Config home: ``CLAUDE_CONFIG_DIR`` if set, else ``~/.claude``.
- Global config: ``<config_home>/.config.json`` (legacy) if it is a regular
  file that is non-empty, or empty and writable with no ``.claude.json`` (the
  rule of claude-code 2.1.299), otherwise
  ``(CLAUDE_CONFIG_DIR || $HOME)/.claude.json``. Note the asymmetry:
  ``.claude.json`` sits at homedir by default, not inside ``.claude/``.
- Credentials: ``<config_home>/.credentials.json``.

Also resolves the cswap backup root, which on Linux/WSL follows the XDG Base
Directory Specification (``$XDG_DATA_HOME/claude-swap``) and falls back to the
legacy ``~/.claude-swap-backup`` on macOS/Windows.

References:
- claude-code utils/env.ts getGlobalClaudeFile
- claude-code utils/secureStorage/plainTextStorage.ts getStoragePath
- XDG Base Directory Specification: https://specifications.freedesktop.org/basedir-spec/basedir-spec-latest.html
"""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

from claude_swap.exceptions import MigrationError
from claude_swap.models import Platform

LEGACY_BACKUP_DIRNAME = ".claude-swap-backup"


def get_claude_config_home() -> Path:
    """Return the Claude config home directory (CLAUDE_CONFIG_DIR or ~/.claude)."""
    env = os.environ.get("CLAUDE_CONFIG_DIR")
    if env:
        return Path(env)
    return Path.home() / ".claude"


def get_claude_settings_path() -> Path:
    """Return Claude Code's user settings file (``<config_home>/settings.json``)."""
    return get_claude_config_home() / "settings.json"


def _pick_global_config(legacy: Path, global_cfg: Path) -> Path:
    """Claude Code 2.1.299's choice between ``.config.json`` and ``.claude.json``."""
    try:
        st = legacy.stat()  # follows symlinks; an error makes the global file win
    except OSError:
        return global_cfg
    if stat.S_ISREG(st.st_mode) and (
        st.st_size > 0 or (st.st_mode & 0o222 and not os.path.exists(global_cfg))
    ):
        return legacy
    return global_cfg


def get_global_config_path() -> Path:
    """Return the path to the global Claude config file.

    Returns the legacy ``<config_home>/.config.json`` if Claude Code would use
    it (see :func:`_pick_global_config`), else
    ``(CLAUDE_CONFIG_DIR || $HOME)/.claude.json``.
    """
    env = os.environ.get("CLAUDE_CONFIG_DIR")
    base = Path(env) if env else Path.home()
    return _pick_global_config(
        get_claude_config_home() / ".config.json", base / ".claude.json"
    )


def get_default_claude_config_home() -> Path:
    """Return the *default* profile's config home, ignoring ``CLAUDE_CONFIG_DIR``.

    ``_read_capture_credentials`` has to tell an env var that names the default
    profile from one that names another, since only the former's credential is
    the active store's.
    """
    return Path.home() / ".claude"


def get_default_global_config_path() -> Path:
    """Return the global config path of the *default* profile.

    Same legacy fallback as :func:`get_global_config_path`, but deliberately
    ignores ``CLAUDE_CONFIG_DIR``: callers that mirror the user's real profile
    (session sharing) must not source from another session when invoked from
    inside one.
    """
    return _pick_global_config(
        get_default_claude_config_home() / ".config.json", Path.home() / ".claude.json"
    )


def global_config_for(config_dir: str | None) -> Path:
    """The global config a process with ``CLAUDE_CONFIG_DIR=config_dir``
    (None for unset) reads, under this process's home."""
    if not config_dir:
        return get_default_global_config_path()
    base = Path(config_dir)
    return _pick_global_config(base / ".config.json", base / ".claude.json")


def get_credentials_path() -> Path:
    """Return the path to the Claude credentials file."""
    return get_claude_config_home() / ".credentials.json"


def config_record_candidates() -> list[tuple[str | None, Path, Path]]:
    """``(CLAUDE_CONFIG_DIR, global config, credentials)`` for each view.

    The views Claude Code itself would take: this process's own, the
    default profile's (``CLAUDE_CONFIG_DIR`` unset: ``~/.claude.json``) and
    ``CLAUDE_CONFIG_DIR=~/.claude`` (``~/.claude/.claude.json``). The first
    item is the env value of that view, None when unset. With ``~/.claude``
    a symlink to a directory another process names in ``CLAUDE_CONFIG_DIR``,
    two of these share one credential file but not one account record.

    Read-only: no env is read beyond the existing ``CLAUDE_CONFIG_DIR`` and
    nothing is created. Views whose config resolves to the same file as an
    earlier one are dropped, so this process's own view is never compared
    with itself under another spelling.
    """
    default_home = get_default_claude_config_home()
    default_creds = default_home / ".credentials.json"
    views = [
        (
            os.environ.get("CLAUDE_CONFIG_DIR") or None,
            get_global_config_path(),
            get_credentials_path(),
        ),
        (None, get_default_global_config_path(), default_creds),
        (
            str(default_home),
            _pick_global_config(
                default_home / ".config.json", default_home / ".claude.json"
            ),
            default_creds,
        ),
    ]
    seen: set[str] = set()
    out: list[tuple[str | None, Path, Path]] = []
    for env, config, creds in views:
        key = os.path.realpath(config)
        if key in seen:
            continue
        seen.add(key)
        out.append((env, config, creds))
    return out


def get_legacy_backup_root() -> Path:
    """Return the legacy (pre-XDG) backup root: ``~/.claude-swap-backup``."""
    return Path.home() / LEGACY_BACKUP_DIRNAME


def get_backup_root() -> Path:
    """Return the cswap backup root for the current platform.

    Linux/WSL: ``$XDG_DATA_HOME/claude-swap`` (default ``~/.local/share/claude-swap``).
    macOS/Windows/unknown: ``~/.claude-swap-backup`` (legacy layout).

    Per the XDG spec, ``$XDG_DATA_HOME`` is ignored when unset, empty, or
    non-absolute. A leading ``~`` is expanded so values like ``~/data`` set
    via systemd unit files or Dockerfiles (which don't get shell expansion)
    still work.
    """
    if Platform.detect() in (Platform.LINUX, Platform.WSL):
        xdg = os.environ.get("XDG_DATA_HOME", "")
        if xdg:
            xdg_path = Path(os.path.expanduser(xdg))
            if xdg_path.is_absolute():
                return xdg_path / "claude-swap"
        return Path.home() / ".local" / "share" / "claude-swap"
    return get_legacy_backup_root()


# Names that any prior cswap run may have created in the backup root without
# user data being present (logger output, update-check + usage cache). The
# migration treats a target containing only these as effectively empty, since
# wiping them loses no real state.
_THROWAWAY_NAMES = {"cache"}
_THROWAWAY_PREFIXES = ("claude-swap.log",)


def _target_has_meaningful_data(target: Path) -> bool:
    """Return True if target contains anything beyond throwaway artifacts."""
    try:
        entries = list(target.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return False
    for entry in entries:
        if entry.name in _THROWAWAY_NAMES:
            continue
        if any(entry.name.startswith(p) for p in _THROWAWAY_PREFIXES):
            continue
        return True
    return False


def _wipe_throwaway_artifacts(target: Path) -> None:
    """Remove cache dir / log files so shutil.move can land on target."""
    try:
        entries = list(target.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return
    for entry in entries:
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    target.rmdir()


def migration_flag_for(target: Path) -> Path:
    """The interrupted-migration flag for ``target``: a SIBLING of the
    backup root, not a child.

    Spell it here only -- this flag is what turns the collision refusal
    below into an rmtree of the destination, and a second copy drifts.
    """
    return target.parent / f".{target.name}.migrating"


def migrate_legacy_backup_dir(target: Path) -> bool:
    """Move the legacy backup directory to ``target`` if needed.

    Uses ``shutil.move`` (atomic ``rename`` on same FS; copy + unlink across
    FS) guarded by a ``<target>.migrating`` flag file. Touching the flag
    *before* the move and removing it *after* lets us tell an interrupted
    migration apart from a foreign collision on the next run:

    * Flag present, legacy still there → resume (discard any partial target
      and retry).
    * Flag present, legacy gone → previous run completed but didn't get to
      clean the flag; just unlink it.
    * No flag, both paths exist → genuine collision, refuse — *unless* the
      target only holds throwaway artifacts (cache/, log files) that any
      prior cswap run may have laid down before legacy reappeared (e.g.
      first run on a fresh box, then legacy synced in from another machine).
      In that case wipe the artifacts and migrate normally.

    Returns:
        True if the move ran in this call, False if it was a no-op.

    Raises:
        MigrationError: on a genuine collision, or when ``shutil.move`` fails.
    """
    legacy = get_legacy_backup_root()
    try:
        same_path = legacy.resolve() == target.resolve()
    except OSError:
        same_path = legacy == target
    if same_path:
        return False

    flag = migration_flag_for(target)

    if not legacy.exists():
        # Successful prior run that died before unlinking the flag.
        flag.unlink(missing_ok=True)
        return False

    try:
        if flag.exists():
            # Prior run was interrupted before completion. Discard any
            # (potentially partial) target and retry the move from legacy.
            if target.exists():
                shutil.rmtree(target)
        elif target.exists():
            if _target_has_meaningful_data(target):
                raise MigrationError(
                    f"Both legacy ({legacy}) and new ({target}) backup paths exist. "
                    f"Refusing to merge or overwrite — inspect both and remove the "
                    f"stale one manually before re-running."
                )
            _wipe_throwaway_artifacts(target)

        target.parent.mkdir(parents=True, exist_ok=True)
        flag.touch()
        shutil.move(legacy, target)
        flag.unlink()
    except OSError as exc:
        raise MigrationError(
            f"Migration of {legacy} → {target} failed: {exc}"
        ) from exc

    return True

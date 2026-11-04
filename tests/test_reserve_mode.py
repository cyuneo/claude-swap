"""autoswitch.reserveMode latest-reset: the reserve is the account whose 7d
window resets last, so the quota that expires first is used first."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from claude_swap.account_policy import (
    AccountPolicy,
    PolicyTable,
    latest_reset_reserve,
    load_policies,
    pick_latest_reset_reserve,
    reserve_reset_ts,
    set_account_policy,
    with_single_reserve,
)
from claude_swap.autoswitch import (
    RESERVE_STATE_KEY,
    NoSwitchEvent,
    ReserveChangedEvent,
    SwitchEvent,
    TickOutcome,
)
from claude_swap.settings import (
    AutoSwitchSettings,
    load_settings,
    merged_with_cli,
    set_setting,
    settings_path,
)
from tests.test_autoswitch import EngineHarness, _iso_at

HOUR = 3600.0
NOW = 1_000_000.0  # FakeClock's default


def _u(pct7: float, reset_in_h: float | None, now: float = NOW) -> dict:
    seven: dict = {"pct": pct7}
    if reset_in_h is not None:
        seven["resets_at"] = _iso_at(now + reset_in_h * HOUR)
    return {"five_hour": {"pct": 10.0}, "seven_day": seven}


def _of(h: EngineHarness, cls):
    return [e for e in h.events if isinstance(e, cls)]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestReserveResetTs:
    def test_future_reset_is_used(self):
        assert reserve_reset_ts(_u(30, 10), NOW) == NOW + 10 * HOUR

    def test_rolled_over_or_unstarted_week_is_latest(self):
        assert reserve_reset_ts(_u(30, -1), NOW) == math.inf
        assert reserve_reset_ts(_u(0, None), NOW) == math.inf

    def test_unknown_is_none(self):
        assert reserve_reset_ts(None, NOW) is None
        assert reserve_reset_ts(_u(30, 10), NOW, 3 * HOUR) is None
        assert reserve_reset_ts(_u(30, -1), NOW, 2 * HOUR) is None
        assert reserve_reset_ts(_u(30, 10), NOW, None) is None
        assert reserve_reset_ts({"five_hour": {"pct": 1.0}}, NOW) is None
        assert reserve_reset_ts(_u(30, None), NOW) is None


class TestPick:
    def test_picks_latest(self):
        assert pick_latest_reset_reserve({"1": 10.0, "2": 30.0, "3": 20.0}, None) == "2"

    def test_empty_is_none(self):
        assert pick_latest_reset_reserve({}, "1") is None

    def test_tie_keeps_previous_else_lowest_slot(self):
        resets = {"10": 50 * HOUR, "9": 50 * HOUR, "2": 50 * HOUR, "1": 5 * HOUR}
        assert pick_latest_reset_reserve(resets, "9") == "9"
        assert pick_latest_reset_reserve(resets, None) == "2"
        assert pick_latest_reset_reserve(resets, "1") == "2"
        assert pick_latest_reset_reserve({"10": 1.0, "9": 1.0}, None) == "9"

    def test_hysteresis(self):
        base = 100 * HOUR
        # Later by under an hour: the current reserve keeps the role.
        assert pick_latest_reset_reserve(
            {"1": base, "2": base + 0.9 * HOUR}, "1"
        ) == "1"
        # Later by more than an hour: it moves.
        assert pick_latest_reset_reserve(
            {"1": base, "2": base + 1.1 * HOUR}, "1"
        ) == "2"
        # A previous reserve that no longer qualifies has no say.
        assert pick_latest_reset_reserve({"2": base}, "1") == "2"
        # A rolled-over week (inf) always beats a finite reset.
        assert pick_latest_reset_reserve({"1": base, "2": math.inf}, "1") == "2"


class TestLatestResetReserve:
    A, B, C, D = (("a@x", ""), ("b@x", ""), ("c@x", "org"), ("d@x", ""))

    def test_old_readings_cannot_hold_the_role(self):
        # #2 cannot be read any more (expired login): its last reading is
        # two hours old and its reset has passed. It must not rank as a
        # rolled-over week (inf) and keep the role forever.
        accounts = [
            ("1", self.A, _u(10, 50), 60.0),
            ("2", self.B, _u(80, -1), 2 * HOUR),
            ("3", self.C, _u(10, 100), 600.0),
        ]
        assert latest_reset_reserve(PolicyTable(), accounts, self.B, NOW) == self.C
        # A fresh reading taken before a reset that just passed: inf.
        accounts[1] = ("2", self.B, _u(80, -0.1), 300.0)
        assert latest_reset_reserve(PolicyTable(), accounts, None, NOW) == self.B
        # Unknown age: cannot be judged.
        accounts[1] = ("2", self.B, _u(80, -0.1), None)
        assert latest_reset_reserve(PolicyTable(), accounts, None, NOW) == self.C

    def test_scheduled_accounts_are_never_reserve(self):
        table = PolicyTable(policies={
            self.C: AccountPolicy("c@x", schedule=("00:00-23:59",)),
        })
        accounts = [
            ("1", self.A, _u(10, 50)),
            ("2", self.B, _u(10, 100)),
            ("3", self.C, _u(10, 160)),
        ]
        assert latest_reset_reserve(table, accounts, None, NOW) == self.B

    def test_excludes_per_day_and_unknown(self):
        table = PolicyTable(policies={
            self.A: AccountPolicy("a@x", daily_7d=13.5, max_7d=95.0),
        })
        accounts = [
            ("1", self.A, _u(10, 200)),  # latest, but a lent account
            ("2", self.B, _u(10, 50)),
            ("3", self.C, _u(10, 100)),
            ("4", self.D, None),          # no reading
        ]
        assert latest_reset_reserve(table, accounts, None, NOW) == self.C

    def test_no_candidate_no_reserve(self):
        assert latest_reset_reserve(
            PolicyTable(), [("1", self.A, None)], self.A, NOW
        ) is None

    def test_previous_identity_breaks_ties(self):
        accounts = [("1", self.A, _u(10, 50)), ("2", self.B, _u(10, 50))]
        assert latest_reset_reserve(PolicyTable(), accounts, self.B, NOW) == self.B
        assert latest_reset_reserve(PolicyTable(), accounts, None, NOW) == self.A

    def test_with_single_reserve(self):
        table = PolicyTable(policies={
            self.A: AccountPolicy("a@x", reserve=True, priority=1),
            self.B: AccountPolicy("b@x", max_5h=40.0),
        })
        out = with_single_reserve(table, self.C)
        assert out.get(*self.A).reserve is False
        assert out.get(*self.A).priority == 1
        assert out.get(*self.B) is table.get(*self.B)
        assert out.get(*self.C) == AccountPolicy("c@x", "org", reserve=True)
        assert table.get(*self.A).reserve is True  # input untouched
        assert not any(
            p.reserve for p in with_single_reserve(table, None).policies.values()
        )


class TestSetting:
    def test_default_manual_and_choices(self, tmp_path: Path):
        assert load_settings(tmp_path).reserve_mode == "manual"
        set_setting(tmp_path, "autoswitch.reserveMode", "latest-reset")
        assert load_settings(tmp_path).reserve_mode == "latest-reset"
        settings_path(tmp_path).write_text(
            json.dumps({"autoswitch": {"reserveMode": "chaos"}})
        )
        assert load_settings(tmp_path).reserve_mode == "manual"

    def test_cli_override(self):
        import argparse

        merged = merged_with_cli(
            AutoSwitchSettings(), argparse.Namespace(reserve_mode="latest-reset")
        )
        assert merged.reserve_mode == "latest-reset"


# ---------------------------------------------------------------------------
# Engine. Accounts 1=a (stored reserve flag), 2=b, 3=c.
# ---------------------------------------------------------------------------


def _fleet(temp_home: Path, active: int, **settings) -> EngineHarness:
    settings.setdefault("reserve_mode", "latest-reset")
    h = EngineHarness(temp_home, **settings)
    for num, email in ((1, "a@x.com"), (2, "b@x.com"), (3, "c@x.com")):
        h.seed(num, email)
    h.make_live(f"{'abc'[active - 1]}@x.com", active)
    set_account_policy(h.switcher.backup_dir, "a@x.com", "", reserve=True)
    return h


def _stored(h: EngineHarness):
    entry = h.state().get(RESERVE_STATE_KEY)
    return entry and entry["email"]


class TestEngine:
    def test_consume_first_uses_the_flagged_reserve_that_resets_sooner(
        self, temp_home
    ):
        # The waste case: #1 (flagged reserve) resets in 124h at 34%, active
        # #2 in 158h. With a fixed reserve #1's 66% would expire unused.
        usage = {"1": _u(34, 124), "2": _u(20, 158), "3": _u(10, 170)}
        h = _fleet(temp_home, 2, strategy="consume-first", reserve_mode="manual")
        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        assert _of(h, NoSwitchEvent)[-1].reason == "already-consuming-soonest"

        h.settings = AutoSwitchSettings(
            strategy="consume-first", reserve_mode="latest-reset"
        )
        h.engine = h._make_engine()
        h.events.clear()
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        [sw] = _of(h, SwitchEvent)
        assert sw.trigger == "consume-first" and h.active_number() == 1
        assert _stored(h) == "c@x.com"
        [changed] = _of(h, ReserveChangedEvent)
        assert changed.number == "3"
        # The stored flag is untouched.
        assert load_policies(h.switcher.backup_dir).get("a@x.com", "").reserve

    def test_active_account_that_becomes_reserve_leaves_once(self, temp_home):
        h = _fleet(temp_home, 3)
        usage = {"1": _u(60, 100), "2": _u(30, 120), "3": _u(5, 160)}
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        [sw] = _of(h, SwitchEvent)
        assert sw.trigger == "reserve-return" and h.active_number() == 2
        # Afterwards: #3 stays the reserve, nothing moves back or around.
        for _ in range(5):
            h.clock.advance(400)
            h.events.clear()
            assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
            assert not _of(h, SwitchEvent) and not _of(h, ReserveChangedEvent)
        assert h.active_number() == 2 and _stored(h) == "c@x.com"

    def test_near_equal_resets_do_not_flip(self, temp_home):
        h = _fleet(temp_home, 1)
        h.tick_with_usage({"1": _u(10, 50), "2": _u(10, 100), "3": _u(10, 100.5)})
        assert _stored(h) == "c@x.com"
        # #2 now resets 50 minutes after #3: within the hysteresis, also in a
        # new process reading the remembered pick.
        h.engine = h._make_engine()
        h.events.clear()
        h.tick_with_usage({"1": _u(10, 50), "2": _u(10, 101.3), "3": _u(10, 100.5)})
        assert _stored(h) == "c@x.com" and not _of(h, ReserveChangedEvent)
        h.tick_with_usage({"1": _u(10, 50), "2": _u(10, 102), "3": _u(10, 100.5)})
        assert _stored(h) == "b@x.com"
        assert [e.number for e in _of(h, ReserveChangedEvent)] == ["2"]

    def test_disabled_and_per_day_accounts_are_never_reserve(self, temp_home):
        h = _fleet(temp_home, 1)
        set_account_policy(
            h.switcher.backup_dir, "b@x.com", "", daily_7d=13.5, max_7d=95.0
        )
        h.switcher.set_account_disabled("3", True)
        h.tick_with_usage({"1": _u(10, 50), "2": _u(10, 160), "3": _u(10, 170)})
        assert _stored(h) == "a@x.com"

    def test_scheduled_account_keeps_its_window(self, temp_home):
        # #3 resets last but has a schedule covering now: making it the
        # reserve would switch away from it inside its own window.
        h = _fleet(temp_home, 3)
        set_account_policy(
            h.switcher.backup_dir, "c@x.com", "", schedule=("00:00-23:59",)
        )
        h.tick_with_usage({"1": _u(10, 50), "2": _u(10, 100), "3": _u(10, 160)})
        assert _stored(h) == "b@x.com"
        assert not _of(h, SwitchEvent)

    def test_dry_run_writes_nothing(self, temp_home):
        h = _fleet(temp_home, 1)
        h.engine = h._make_engine(dry_run=True)
        h.tick_with_usage({"1": _u(10, 50), "2": _u(10, 100), "3": _u(10, 160)})
        assert RESERVE_STATE_KEY not in h.state()

    def test_manual_mode_keeps_the_stored_flags(self, temp_home):
        h = _fleet(temp_home, 1, reserve_mode="manual")
        h.tick_with_usage({"1": _u(10, 50), "2": _u(10, 100), "3": _u(10, 160)})
        # On the flagged reserve: hand back to a normal account.
        assert _of(h, SwitchEvent)[0].trigger == "reserve-return"
        assert RESERVE_STATE_KEY not in h.state()

    def test_reserve_mode_in_status_settings(self, temp_home):
        h = _fleet(temp_home, 1)
        assert h.engine._status_payload(TickOutcome.NO_ACTION, None)[
            "settings"]["reserveMode"] == "latest-reset"


# ---------------------------------------------------------------------------
# `cswap policy list --json`
# ---------------------------------------------------------------------------


class TestPolicyListJson:
    @pytest.fixture
    def fleet(self, temp_home):
        from claude_swap.usage_store import FetchRecord

        h = EngineHarness(temp_home)
        emails = {"1": "a@co.com", "2": "b@co.com", "3": "c@co.com"}
        for num, email in emails.items():
            h.seed(int(num), email)
        h.make_live("b@co.com", 2)
        h.switcher._usage_store.clock = time.time
        now = time.time()
        set_account_policy(h.switcher.backup_dir, "a@co.com", "", reserve=True)
        h.switcher._usage_store.record(
            {
                "1": FetchRecord(usage=_u(34, 124, now)),
                "2": FetchRecord(usage=_u(20, 158, now)),
                "3": FetchRecord(usage=_u(10, 170, now)),
            },
            {n: (e, "") for n, e in emails.items()},
        )
        with patch("os.geteuid", return_value=1000, create=True):
            yield h

    def _doc(self, capsys) -> dict:
        from claude_swap import cli

        capsys.readouterr()
        cli._policy_command(["list", "--json"])
        return json.loads(capsys.readouterr().out)

    def test_manual(self, fleet, capsys):
        doc = self._doc(capsys)
        assert doc["autoswitch"]["reserveMode"] == "manual"
        rows = {r["number"]: r for r in doc["accounts"]}
        assert [(rows[n]["reserve"], rows[n]["reserveSet"]) for n in "123"] == [
            (True, True), (False, False), (False, False),
        ]

    def test_latest_reset(self, fleet, capsys):
        set_setting(fleet.switcher.backup_dir, "autoswitch.reserveMode", "latest-reset")
        doc = self._doc(capsys)
        assert doc["autoswitch"]["reserveMode"] == "latest-reset"
        rows = {r["number"]: r for r in doc["accounts"]}
        assert [(rows[n]["reserve"], rows[n]["reserveSet"]) for n in "123"] == [
            (False, True), (False, False), (True, False),
        ]
        assert rows["3"]["state"] == "reserve" and rows["1"]["state"] == "ready"
        # An account with no entry of its own stays unconfigured.
        assert rows["3"]["configured"] is False

    def test_text_list_names_the_mode(self, fleet, capsys):
        from claude_swap import cli

        set_setting(fleet.switcher.backup_dir, "autoswitch.reserveMode", "latest-reset")
        capsys.readouterr()
        cli._policy_command(["list"])
        assert "Reserve by reset time" in capsys.readouterr().out

    def test_follows_the_running_engines_mode(self, fleet, capsys):
        # `cswap auto --reserve-mode latest-reset` while settings.json says
        # manual: the view must name the engine's reserve, not the file's.
        from claude_swap.autoswitch_files import status_path

        status_path(fleet.switcher.backup_dir).write_text(json.dumps({
            "lastTickAt": time.time(),
            "settings": {"intervalSeconds": 60, "reserveMode": "latest-reset"},
        }))
        doc = self._doc(capsys)
        assert doc["autoswitch"]["reserveMode"] == "latest-reset"
        rows = {r["number"]: r for r in doc["accounts"]}
        assert [rows[n]["reserve"] for n in "123"] == [False, False, True]
        # A stopped engine: back to settings.json.
        status_path(fleet.switcher.backup_dir).write_text(json.dumps({
            "lastTickAt": time.time() - 3600,
            "settings": {"intervalSeconds": 60, "reserveMode": "latest-reset"},
        }))
        assert self._doc(capsys)["autoswitch"]["reserveMode"] == "manual"

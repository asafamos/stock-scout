"""Aggregate legacy risk budget (2026-12-01)."""
import pytest

from core.trading import risk_budget as rb

POS = [  # the three positions bought on 2026-12-01
    {"quantity": 9, "entry_price": 24.6, "trailing_stop_pct": 12.8},
    {"quantity": 10, "entry_price": 13.995, "trailing_stop_pct": 20.0},
    {"quantity": 5, "entry_price": 30.7465, "trailing_stop_pct": 19.0},
]


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("TRADE_LEGACY_RISK_BUDGET_PCT", raising=False)
    assert rb.budget_pct() == 0.0
    assert rb.remaining_usd(741.2, POS) is None
    assert rb.capped_qty(10.0, 10.0, 741.2, POS, 5) == (5, None, "")


def test_open_risk_matches_the_manual_numbers():
    assert rb.open_risk_usd(POS) == pytest.approx(28.3 + 28.0 + 29.2, abs=0.2)


def test_budget_blocks_new_buys_when_exhausted(monkeypatch):
    monkeypatch.setenv("TRADE_LEGACY_RISK_BUDGET_PCT", "6")
    q, rem, why = rb.capped_qty(24.0, 12.0, 741.2, POS, 6)         # 6 % of 741 = $44 < $85 already at risk
    assert q == 0 and rem < 0 and "legacy risk budget" in why


def test_new_buy_is_shrunk_to_the_remaining_budget(monkeypatch):
    monkeypatch.setenv("TRADE_LEGACY_RISK_BUDGET_PCT", "6")
    one = [POS[0]]                                                   # $28.3 used of $44.5 -> $16.2 left
    q, rem, why = rb.capped_qty(10.0, 20.0, 741.2, one, 10)          # 1 share risks $2.00 -> 8 shares fit
    assert q == 8 and why
    q, rem, why = rb.capped_qty(10.0, 20.0, 741.2, one, 4)           # fits entirely
    assert (q, why) == (4, "")


def test_missing_trail_is_treated_conservatively_and_bad_data_is_safe(monkeypatch):
    assert rb.position_risk_usd({"quantity": 1, "entry_price": 100}) == pytest.approx(20.0)
    assert rb.position_risk_usd({"quantity": "x"}) == 0.0
    monkeypatch.setenv("TRADE_LEGACY_RISK_BUDGET_PCT", "abc")
    assert rb.budget_pct() == 0.0

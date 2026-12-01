"""Aggregate risk budget for the legacy stock channel (2026-12-01, owner-delegated).

Why: the per-position cap (exit_profile.RISK_PCT_NETLIQ = 4 % of NetLiq if the initial trail is hit) has no aggregate
counterpart. On 2026-12-01 CoreTrend sold QQQM and the legacy bot immediately used 69 % of the account on three
small caps (all initial stops hit = -11.5 % of NetLiq), a share the design documents never intended (they assumed
CoreTrend ~ 75 %). The budget makes the split an explicit parameter instead of an accident.

Rule: sum over open legacy positions of qty x entry x trail% must stay <= TRADE_LEGACY_RISK_BUDGET_PCT of NetLiq.
A new buy is shrunk to the remaining budget and skipped when it no longer fits (the notional floor is re-applied).
Existing positions are never touched; the budget only limits NEW buys. 0 (the code default) disables it.
"""
from __future__ import annotations

import os
from typing import Iterable, Optional, Tuple

DEFAULT_TRAIL_PCT = 20.0   # conservative when a tracked position has no stored trail (atr_wide maximum)


def budget_pct() -> float:
    try:
        return max(0.0, float(os.getenv("TRADE_LEGACY_RISK_BUDGET_PCT", "0") or 0.0))
    except ValueError:
        return 0.0


def position_risk_usd(pos: dict) -> float:
    """Loss if the position's initial trailing stop is hit (static: qty x entry x trail %)."""
    try:
        qty = float(pos.get("quantity") or 0)
        entry = float(pos.get("entry_price") or 0)
        trail = float(pos.get("trailing_stop_pct") or DEFAULT_TRAIL_PCT)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, qty * entry * trail / 100.0)


def open_risk_usd(positions: Iterable[dict]) -> float:
    return sum(position_risk_usd(p) for p in positions or [])


def remaining_usd(netliq: float, positions: Iterable[dict]) -> Optional[float]:
    """Dollars of initial-stop risk still available, or None when the budget is disabled / NetLiq unknown."""
    pct = budget_pct()
    if pct <= 0 or not netliq or netliq <= 0:
        return None
    return pct / 100.0 * netliq - open_risk_usd(positions)


def capped_qty(price: float, trail_pct: float, netliq: float, positions: Iterable[dict], qty: int) -> Tuple[int, Optional[float], str]:
    """(new_qty, remaining_usd, reason). Returns qty unchanged when the budget is off or the trade fits."""
    rem = remaining_usd(netliq, positions)
    if rem is None or qty <= 0 or price <= 0 or trail_pct <= 0:
        return qty, rem, ""
    per_share = price * trail_pct / 100.0
    fit = int(max(0.0, rem) // per_share)
    if fit >= qty:
        return qty, rem, ""
    used = open_risk_usd(positions)
    why = (f"legacy risk budget: open initial-stop risk ${used:.0f} of ${budget_pct() / 100.0 * netliq:.0f} "
           f"({budget_pct():g}% of NetLiq); ${max(rem, 0.0):.0f} left, one share of this trade risks ${per_share:.2f}")
    return max(0, fit), rem, why

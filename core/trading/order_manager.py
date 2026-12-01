"""Order orchestration — the brain of auto-trading.

Reads scan recommendations, runs them through risk checks,
and executes buy + stop + target orders via IBKR.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from core.trading.config import CONFIG, TradingConfig
from core.trading.ibkr_client import IBKRClient, TradeResult
from core.trading.position_tracker import PositionTracker
from core.trading.risk_manager import RiskManager
from core.trading import notifications as notify

logger = logging.getLogger(__name__)


# Small process-local cache so we don't hit yfinance per _execute_single.
# Keyed by ticker; value is (analyst_mean, analyst_high, n_analysts, fetched_at_ts).
_ANALYST_CACHE: dict = {}
_ANALYST_CACHE_TTL = 6 * 3600  # 6 hours — analyst PTs change slowly

# SPY 5-day return cache — fetched once per scan run to enable
# momentum-vs-market filter. Critical insight from 31-day forensic
# comparison (2026-05-14): StockScout underperformed SPY by -1.41pp
# largely because our ranking favored high-R:R Energy/value names while
# SPY's gains were driven by mega-cap tech. A candidate that LAGS SPY
# in the recent 5 days is statistically unlikely to outperform over a
# 20-day swing — the rising tide isn't lifting their boat.
_SPY_5D_CACHE: dict = {"return": None, "fetched_at": 0.0}
_SPY_CACHE_TTL = 6 * 3600  # 6 hours — daily-bar precision is fine


def _fetch_spy_5d_return() -> float:
    """SPY's 5-day return %, cached. Returns 0.0 on any failure (filter
    becomes a no-op rather than rejecting all candidates)."""
    import time as _time
    if _SPY_5D_CACHE["return"] is not None:
        if _time.time() - _SPY_5D_CACHE["fetched_at"] < _SPY_CACHE_TTL:
            return _SPY_5D_CACHE["return"]

    def _do_fetch():
        import yfinance as yf
        hist = yf.Ticker("SPY").history(period="10d", interval="1d")
        if hist is None or len(hist) < 6:
            return 0.0
        closes = hist["Close"].dropna()
        if len(closes) < 6:
            return 0.0
        # 5-day return = (latest_close / close_5_days_ago - 1) * 100
        return (closes.iloc[-1] / closes.iloc[-6] - 1.0) * 100.0

    try:
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as _TO
        with ThreadPoolExecutor(max_workers=1) as ex:
            r = ex.submit(_do_fetch).result(timeout=10.0)
        _SPY_5D_CACHE["return"] = r
        _SPY_5D_CACHE["fetched_at"] = _time.time()
        return r
    except Exception as e:
        logger.warning("SPY 5d return fetch failed: %s — filter disabled this run", e)
        return 0.0

# Hard wall-clock timeout for yfinance .info calls. Real-world failure
# 2026-05-05: a manual evaluator run blocked for 11+ min on per-candidate
# `yf.Ticker(...).info` because yfinance has NO native timeout — its
# urllib session uses Python's default (= forever). With 17 candidates,
# even a 60s soft hang per call burns 17 min before the trade window
# even closes. We wrap the call in a thread with .result(timeout=N) so
# a slow yfinance just returns the (0,0,0) "no data" path instead of
# stalling the whole pipeline.
_YFINANCE_INFO_TIMEOUT_SEC = 6.0


def _fetch_analyst_target(ticker: str) -> tuple:
    """Fetch (mean_pt, high_pt, n_analysts) from yfinance. Returns (0,0,0) on
    any failure or timeout. The timeout (default 6s) prevents the trade
    evaluator from stalling indefinitely when yfinance is rate-limiting or
    just slow (their CDN occasionally takes 30-60s for .info responses)."""
    import time as _time
    cached = _ANALYST_CACHE.get(ticker)
    if cached and (_time.time() - cached[3] < _ANALYST_CACHE_TTL):
        return cached[:3]

    def _do_fetch():
        import yfinance as yf
        info = yf.Ticker(ticker).info or {}
        return (
            float(info.get("targetMeanPrice", 0) or 0),
            float(info.get("targetHighPrice", 0) or 0),
            int(info.get("numberOfAnalystOpinions", 0) or 0),
        )

    try:
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as _TO
        with ThreadPoolExecutor(max_workers=1) as ex:
            mean_pt, high_pt, n = ex.submit(_do_fetch).result(
                timeout=_YFINANCE_INFO_TIMEOUT_SEC
            )
        _ANALYST_CACHE[ticker] = (mean_pt, high_pt, n, _time.time())
        return mean_pt, high_pt, n
    except _TO:
        logger.warning(
            "Analyst fetch TIMED OUT (%.0fs) for %s — proceeding without consensus",
            _YFINANCE_INFO_TIMEOUT_SEC, ticker,
        )
        # Cache empty result for 5min so we don't retry every call site
        _ANALYST_CACHE[ticker] = (0.0, 0.0, 0, _time.time() - _ANALYST_CACHE_TTL + 300)
        return 0.0, 0.0, 0
    except Exception as e:
        logger.debug("Analyst fetch failed for %s: %s", ticker, e)
        return 0.0, 0.0, 0


def _cap_target_with_analysts(ticker: str, current_price: float,
                               scan_target: float) -> float:
    """Cap scan target by Wall Street consensus.

    Returns:
        - None if the stock is rated overvalued (analyst_mean < current_price)
          and there are enough analysts (≥3) covering it to trust that signal.
        - Otherwise, midpoint of (scan_target, analyst_mean), floored at scan_target
          × 0.95 so we don't over-reduce. If no analyst data, returns scan_target.
    """
    if scan_target <= 0 or current_price <= 0:
        return scan_target
    mean_pt, high_pt, n = _fetch_analyst_target(ticker)
    # No coverage or thin coverage → trust scan-target
    if mean_pt <= 0 or n < 3:
        return scan_target
    # Overvalued per consensus (with meaningful coverage).
    # 2026-05-29: this is now a configurable lever. A hard veto here
    # systematically rejects the strongest MOMENTUM names — they often run
    # ABOVE slow-to-update analyst targets, and we VALIDATED (out-of-time
    # corr +0.22) that our score predicts returns regardless of analyst PT.
    # We CAN'T backtest this gate (no historical analyst data), so the
    # default stays the safe veto; flip TRADE_ANALYST_VETO_OVERVALUED=0 to
    # A/B test forward — then it trades the name with a modest realistic
    # target (analyst high if above price, else +6%) instead of skipping.
    if mean_pt < current_price:
        from core.trading.config import CONFIG as _C
        # NEW 2026-07-21: Adaptive gate can auto-flip to SOFT MODE after
        # N dry cycles. If the adaptive layer is telling us to relax this
        # gate, treat as if the env flag was 0 for this call.
        _static_veto = bool(getattr(_C, "analyst_veto_overvalued", True))
        _adaptive_relax = False
        if bool(getattr(_C, "adaptive_gates_enabled", True)):
            try:
                from core.trading.adaptive_gates import get_adaptive_analyst_pt_relaxed
                _adaptive_relax = get_adaptive_analyst_pt_relaxed()
            except Exception:
                pass
        _effective_veto = _static_veto and not _adaptive_relax
        if _effective_veto:
            logger.info(
                "Analyst veto for %s: mean PT $%.2f < current $%.2f (n=%d)",
                ticker, mean_pt, current_price, n,
            )
            return None
        soft_target = max(high_pt if high_pt > current_price else 0.0,
                          current_price * 1.06)
        logger.info(
            "Analyst 'overvalued' for %s (mean $%.2f < $%.2f, n=%d) but veto OFF "
            "— trading with capped target $%.2f",
            ticker, mean_pt, current_price, n, soft_target,
        )
        return round(soft_target, 2)
    # Cap target at midpoint between scan's target and analyst mean.
    # Lean slightly toward scan (0.55) so we don't over-trim — scan has
    # technical momentum data analysts lack.
    blended = scan_target * 0.55 + mean_pt * 0.45
    # Floor: never reduce below 95% of original scan target
    capped = max(blended, scan_target * 0.95)
    return round(capped, 2)


_TRADE_LOCK_PATH = "/tmp/stockscout-trade.lock"


def _acquire_trade_lock(path: str = _TRADE_LOCK_PATH):
    """Non-blocking exclusive flock; returns an open handle, or None if another run holds it.

    Lock-infrastructure failures (unwritable path) log loudly and proceed — a broken lock
    file must not silently stop all trading; the held/open-order filters still apply.
    """
    import fcntl, os
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            os.chmod(path, 0o666)  # root and stockscout may both run trades
        except OSError:
            pass
        fh = os.fdopen(fd, "r+")
    except OSError as e:
        logger.error("trade lock unavailable (%s) — proceeding WITHOUT lock", e)
        return _NoLock()
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


class _NoLock:
    def close(self):
        pass


def _release_trade_lock(fh) -> None:
    import fcntl
    try:
        if not isinstance(fh, _NoLock):
            fcntl.flock(fh, fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        fh.close()
    except Exception:
        pass


class OrderManager:
    """Orchestrates scan → risk check → order execution → tracking."""

    def __init__(self, config: Optional[TradingConfig] = None):
        self.cfg = config or CONFIG
        self.client = IBKRClient(self.cfg)
        self.tracker = PositionTracker(self.cfg)
        self.risk = RiskManager(self.client, self.tracker, self.cfg)

    def execute_recommendations(
        self,
        scan_df: Optional[pd.DataFrame] = None,
        _adaptive_retry: bool = False,
    ) -> List[Dict]:
        """Locked entry point — see `_execute_recommendations_locked` for the logic.

        2026-09-29 (audit): the only process lock lived in deploy/scan_and_trade.sh, so a
        manual `run_auto_trade` or the monitor's opportunistic buy could overlap a pipeline
        run; both passed the held-ticker check before either had filled -> double buy.
        The lock is taken here, covering every caller. The adaptive retry (same process,
        `_adaptive_retry=True`) runs INSIDE the outer call and must not re-lock.
        """
        if _adaptive_retry or getattr(self.cfg, "dry_run", False):
            return self._execute_recommendations_locked(scan_df, _adaptive_retry)
        lock_fh = _acquire_trade_lock()
        if lock_fh is None:
            logger.error("Another trade run holds the trade lock — aborting this run to avoid a double buy")
            return []
        try:
            return self._execute_recommendations_locked(scan_df, _adaptive_retry)
        finally:
            _release_trade_lock(lock_fh)

    # ── v2 sleeve (volatility + size tilt, next-open protocol) ──────────────────────────────
    def execute_v2_sleeve(self, scan_df: Optional[pd.DataFrame] = None) -> List[Dict]:
        """Run the v2 sleeve once: trade the top S3_v1 candidate from the PRIOR close's scan.

        Default OFF (TRADE_V2_SLEEVE). Takes the same process lock as the legacy path so the two can
        never overlap, never runs while the sleeve is self-disabled, and respects every safety gate
        (risk.can_open_position(sleeve="v2")).
        """
        from core.trading import v2_selector as v2
        if not v2.enabled():
            logger.info("v2 sleeve: disabled (TRADE_V2_SLEEVE != 1)")
            return []
        why = v2.disabled_reason()
        if why:
            logger.warning("v2 sleeve: self-disabled — %s (delete data/state/v2_sleeve_disabled.json to re-enable)", why)
            return []
        if getattr(self.cfg, "dry_run", False):
            return self._execute_v2_locked(scan_df)
        lock_fh = _acquire_trade_lock()
        if lock_fh is None:
            logger.error("v2 sleeve: another trade run holds the trade lock — skipping")
            return []
        try:
            return self._execute_v2_locked(scan_df)
        finally:
            _release_trade_lock(lock_fh)

    def _execute_v2_locked(self, scan_df: Optional[pd.DataFrame]) -> List[Dict]:
        from core.trading import exit_profile as xp
        from core.trading import v2_selector as v2
        if scan_df is None:
            scan_df = self._load_scan_results()
        if scan_df is None or scan_df.empty:
            logger.warning("v2 sleeve: no scan — abort")
            return []
        # freshness: the signal must come from a recent COMPLETED session, not an old file
        try:
            asof = pd.to_datetime(scan_df["As_Of_Date"]).max().date()
        except Exception:
            asof = None
        # 2026-09-30: was "<= 4 calendar days", which let a weekday run trade a 3-4 day old signal when a
        # close scan failed. Require the scan to cover the last COMPLETED session (or a newer one).
        from core.trading.market_hours import last_completed_session
        _need = last_completed_session()
        if asof is None or asof < _need:
            logger.error("v2 sleeve: scan As_Of_Date %s is older than the last completed session %s — abort", asof, _need)
            try:
                notify.notify_error("v2 sleeve", f"scan As_Of_Date {asof} is older than the last session {_need} — no v2 trade today")
            except Exception:
                pass
            return []
        if not self.client.connect():
            logger.error("v2 sleeve: cannot connect to IBKR — abort")
            return []
        results: List[Dict] = []
        try:
            # self-kill check (sleeve's own closed trades)
            try:
                from core.trading import ledger
                health = v2.sleeve_health(ledger.closed_round_trips(self.cfg))
            except Exception as _he:
                logger.warning("v2 sleeve: health check unavailable (%s) — continuing", _he)
                health = {"ok": True, "n": 0}
            if not health["ok"]:
                v2.disable(health["reason"])
                logger.error("v2 sleeve SELF-DISABLED: %s", health["reason"])
                try:
                    notify.notify_error("v2 sleeve STOPPED", f"{health['reason']}. Re-enable by deleting data/state/v2_sleeve_disabled.json")
                except Exception:
                    pass
                return []
            try:
                held = self._strict_held_tickers()
                open_pos = self.tracker.get_open_positions_strict()
                open_buys = set(self.client.get_open_buy_symbols())
            except Exception as _de:
                logger.error("v2 sleeve: held-position data unavailable (%s) — no buys", _de)
                return []
            n_sleeve = sum(1 for p in open_pos if p.get("sleeve") == "v2")
            if n_sleeve >= v2.V2_MAX_POSITIONS:
                logger.info("v2 sleeve: already %d sleeve position(s) open (max %d)", n_sleeve, v2.V2_MAX_POSITIONS)
                return []
            blocked = {x.strip() for x in getattr(self.cfg, "blocked_sectors_list", []) if x.strip()}
            ranks = v2.select_s3(v2.rows_from_scan(scan_df), blocked, top_n=8)
            if not ranks:
                logger.info("v2 sleeve: empty candidate set")
                return []
            by_t = {str(r.get("Ticker", r.get("ticker", ""))).upper(): r for _, r in scan_df.iterrows()}
            logger.info("v2 sleeve candidates (S3_v1): %s", list(ranks))
            for tkr in ranks:
                if tkr.upper() in held or tkr.upper() in open_buys:
                    results.append({"ticker": tkr, "status": "skipped", "reason": "already held / open order"})
                    continue
                row = by_t[tkr.upper()].copy()
                close = float(row.get("Close", row.get("close", 0)) or 0)
                atr = float(row.get("ATR_Pct", row.get("atr_pct", 0)) or 0)
                if close <= 0:
                    continue
                trail = xp.wide_trail_pct(atr)
                row["Entry_Price"] = close                       # signal-time close = reference
                row["Stop_Loss"] = round(close * (1 - trail / 100.0), 2)
                row["Target_Price"] = round(close * 1.6, 2)
                row["FinalScore_20d"] = 75.0                     # neutral sizing inputs (conviction tier 1.0)
                row["RewardRisk"] = 2.0
                row["ML_20d_Prob"] = 0.40
                row["Target_Date"] = ""
                res = self._execute_single(row, sleeve="v2")
                results.append(res)
                if res.get("status") in ("success", "dry_run"):
                    break
            done = [r for r in results if r.get("status") in ("success", "dry_run")]
            if not done:
                reasons = "; ".join(f"{r.get('ticker')}: {str(r.get('reason', r.get('error', '?')))[:70]}" for r in results[:4])
                logger.info("v2 sleeve: no buy — %s", reasons)
                try:
                    tag = "[DRY] " if getattr(self.cfg, "dry_run", False) else ""
                    notify._send(f"🎲 {tag}v2 sleeve: no buy today\n{reasons or 'no eligible candidate'}")
                except Exception:
                    pass
            return results
        finally:
            try:
                self.client.disconnect()
            except Exception:
                pass

    def _execute_recommendations_locked(
        self,
        scan_df: Optional[pd.DataFrame] = None,
        _adaptive_retry: bool = False,
    ) -> List[Dict]:
        """Main entry: read scan, filter, execute trades.

        Returns list of trade result dicts for logging/display.

        `_adaptive_retry` (internal): set to True on the second call inside
        the same pipeline run after adaptive gates ACTIVATED — see task #144.
        Prevents recursion loops (max one retry per invocation).
        """
        logger.info("=" * 60)
        logger.info("AUTO-TRADE: Starting execution")
        logger.info(self.cfg.summary())
        logger.info("=" * 60)

        # 1. Load scan results
        if scan_df is None:
            scan_df = self._load_scan_results()
        if scan_df is None or scan_df.empty:
            logger.warning("No scan results available — aborting")
            return []

        # 2. Connect to IBKR FIRST so the candidate filter can use real IB
        # position data for dedup. Previously connect() ran AFTER filter,
        # which meant `client.get_positions()` inside _filter_candidates
        # raised + was swallowed → ibkr_held was always empty. The tracker
        # was the only de-dup source — and a stale tracker (e.g. KNX
        # phantom) would let us over-buy. (Audit finding #6.)
        if not self.client.connect():
            logger.error("Failed to connect to IBKR — aborting")
            return []

        # 3. Filter candidates (now with live IB data available)
        candidates = self._filter_candidates(scan_df)
        if candidates.empty:
            logger.info("No candidates passed filters")
            # BUG FIX 2026-07-23: previously returned immediately, skipping the
            # adaptive-gates recorder at line ~345. That meant when the
            # confidence filter dropped everything (the exact case adaptive was
            # designed for), the dry-streak counter never advanced, and adaptive
            # never activated. Observed: streak stayed at 0 for 2+ days of dry
            # cycles. Call the recorder here before returning so filter-only
            # dry cycles count toward the streak. Task #142.
            activated = self._record_adaptive_outcome(bought_count=0, results=[])
            # TASK #144: if adaptive JUST activated this call, retry the SAME
            # scan once with the freshly-relaxed state. Prevents waiting 1-4h
            # for the next pipeline to benefit from the activation.
            if activated and not _adaptive_retry:
                logger.info(
                    "Adaptive gates just activated — retrying filter+trade "
                    "with relaxed state on the same scan"
                )
                return self.execute_recommendations(
                    scan_df=scan_df, _adaptive_retry=True
                )
            return []

        logger.info("Candidates after filtering: %d", len(candidates))

        # Audit M5+H6 (2026-05-01): pre-warm analyst-PT cache for top-N
        # candidates BEFORE entering the trade loop. Each
        # `_cap_target_with_analysts` call inside `_execute_single` would
        # otherwise hit yfinance during the time-sensitive trade window.
        # If yfinance is rate-limiting at scan-end (fairly common), trades
        # would skip with no analyst data — silently bypassing the
        # analyst-veto gate. Pre-fetching outside the trade loop also
        # lets us short-circuit when yfinance is fully down (we know
        # before placing any orders that the analyst gate is degraded).
        try:
            n_to_prefetch = min(len(candidates), int(self.cfg.max_daily_buys * 2))
            top_tickers = candidates.head(n_to_prefetch).get("Ticker", pd.Series([])).tolist()
            for _t in top_tickers:
                _fetch_analyst_target(_t)  # populates module-level cache
            # Also pre-warm SPY for the momentum-vs-SPY filter — same
            # network round-trip pattern, so do it now rather than during
            # the time-sensitive trade window.
            _spy = _fetch_spy_5d_return()
            logger.info(
                "Pre-warmed: %d analyst-PT entries + SPY 5d=%+.2f%%",
                n_to_prefetch, _spy,
            )
        except Exception as _pw_err:
            logger.debug("Pre-warm skipped: %s", _pw_err)

        results = []
        try:
            # 2026-05-29 ROOT-CAUSE FIX (snapshot-stale false positive):
            # Previously this loop ran _execute_single (a ~15-30s live-price +
            # analyst fetch) for EVERY candidate, even after cash was
            # exhausted. Real incident: after an opportunistic re-buy left
            # $117 cash, the loop evaluated ~160 more candidates one-by-one —
            # all rejected by the sub-$2k buffer rule (post_buy_cash<$25, i.e.
            # any cost>$92) — taking 3+ minutes. When this loop runs inside the
            # monitor's cycle (opportunistic-after-close), it blocked the
            # snapshot write long enough to trip the stale auto-recover, which
            # SIGKILLed a perfectly-healthy, actively-trading monitor.
            #
            # Fix: track deployable cash and do a CHEAP affordability pre-check
            # (using the scan price already in the row — no network) before the
            # expensive _execute_single. Skip unaffordable candidates instantly,
            # and break entirely once we can't fund even one share of the
            # cheapest remaining name. Candidates are rank-ordered, so the best
            # buys are evaluated first; we only short-circuit the tail we could
            # never afford anyway.
            SUB_2K_MIN_BUFFER = 25.0
            try:
                _running_cash = float(self.client.get_cash_balance() or 0)
            except Exception:
                _running_cash = 0.0
            _is_sub_2k = 0 < _running_cash < 2000

            for _, row in candidates.iterrows():
                # Cheap affordability gate (sub-$2k tier only) — no network.
                if _is_sub_2k:
                    _scan_px = float(
                        row.get("Entry_Price", row.get("Close", row.get("close", 0))) or 0
                    )
                    _deployable = _running_cash - SUB_2K_MIN_BUFFER
                    if _scan_px > 0 and _deployable < _scan_px:
                        # Can't afford even 1 share of THIS name. Since the
                        # cheapest position is 1 share, once deployable cash is
                        # below a typical floor there's nothing left to buy —
                        # stop the whole loop rather than spin the tail.
                        if _deployable < float(getattr(self.cfg, "effective_min_position_usd",
                                                       getattr(self.cfg, "min_viable_position_usd", 30.0))):
                            logger.info(
                                "Cash exhausted (deployable $%.0f < min) — stopping "
                                "candidate loop early (avoids minutes of unaffordable evals)",
                                _deployable,
                            )
                            break
                        # Otherwise this one's just too pricey; skip cheaply.
                        results.append({"ticker": str(row.get("Ticker", row.get("ticker", "?"))),
                                        "status": "skipped",
                                        "reason": f"Unaffordable: 1 share ${_scan_px:.0f} > deployable ${_deployable:.0f}"})
                        continue

                result = self._execute_single(row)
                results.append(result)

                # Decrement running cash on a successful buy so the next
                # iteration's affordability check is accurate without an IB call.
                # _execute_single's success dict carries quantity + entry_price.
                if result.get("status") == "success":
                    try:
                        _running_cash -= (
                            float(result.get("quantity", 0) or 0)
                            * float(result.get("entry_price", 0) or 0)
                        )
                    except Exception:
                        pass

                # Stop if daily limit reached
                if self.tracker.daily_buy_count() >= self.cfg.max_daily_buys:
                    logger.info("Daily buy limit reached — stopping")
                    break
        finally:
            self.client.disconnect()

        # 5. Summary + notifications
        bought = [r for r in results if r.get("status") == "success"]
        skipped = [r for r in results if r.get("status") == "skipped"]
        failed = [r for r in results if r.get("status") == "error"]
        logger.info(
            "AUTO-TRADE complete: %d bought, %d skipped, %d failed",
            len(bought), len(skipped), len(failed),
        )

        # NEW 2026-07-21: Adaptive gates recording (see _record_adaptive_outcome).
        # Extracted 2026-07-23 so the early-return path (no candidates passed
        # filters) can call it too — otherwise dry cycles blocked at the
        # filter never counted toward the streak. Task #142.
        activated = self._record_adaptive_outcome(
            bought_count=len(bought), results=results
        )
        # TASK #144: if adaptive JUST activated AND we bought nothing this
        # round (evaluated candidates were all rejected, e.g. by analyst PT
        # veto), retry the same scan once with the new relaxed state. Skip
        # retry if we DID buy anything (streak reset, no relax active).
        if activated and len(bought) == 0 and not _adaptive_retry:
            logger.info(
                "Adaptive gates just activated after eval — retrying same "
                "scan with relaxed state"
            )
            return self.execute_recommendations(
                scan_df=scan_df, _adaptive_retry=True
            )

        # Telegram notification
        notify.notify_scan_complete(
            total=len(scan_df) if scan_df is not None else 0,
            candidates=len(candidates),
            bought=len(bought),
        )
        for r in failed:
            notify.notify_error("Trade", f"{r.get('ticker')}: {r.get('error')}")

        # NEW 2026-07-17: dry-cycle alert. If we ended a trade cycle with
        # 0 buys AND we had cash AND we had capacity, the user should
        # SEE WHY. Silent dry cycles for days (like 2026-07-15 → 2026-07-17)
        # let the account sit idle and the user never learns which gate
        # is blocking. Emit the top skip reasons.
        try:
            open_count = len(self.tracker.get_open_positions())
            max_open = int(getattr(self.cfg, "max_open_positions", 0) or 0)
            slots_free = max_open - open_count if max_open > 0 else 0
            cash_avail = 0.0
            try:
                cash_avail = float(self.client.get_cash_balance() or 0)
            except Exception:
                pass
            min_viable = float(getattr(self.cfg, "effective_min_position_usd", getattr(self.cfg, "min_viable_position_usd", 30)) or 30)

            if len(bought) == 0 and slots_free > 0 and cash_avail >= min_viable:
                # Bucket skip reasons
                reason_counts: dict = {}
                for r in skipped:
                    rsn = str(r.get("reason", "unknown"))
                    # First 60 chars as canonical bucket
                    key = rsn[:60]
                    reason_counts[key] = reason_counts.get(key, 0) + 1
                # Top 5 by frequency
                top = sorted(reason_counts.items(), key=lambda kv: -kv[1])[:5]
                reasons_txt = "\n".join([f"  • {n}× {r}" for r, n in top]) or "  (no candidates reached evaluation)"
                # BUG FIX 2026-07-23: suppress DryCycle alert entirely in
                # DRY_RUN mode. DryCycle is a "human attention needed"
                # signal — it does not fire on simulations. When user runs
                # `python -m scripts.run_auto_trade` on their laptop the
                # scan-complete alert already carries the [DRY] tag; a
                # second scary "0 bought Slots free 2/3 Cash $10000" from
                # a DRY paper account only confused the user.
                import os as _os
                _is_dry = _os.getenv("TRADE_DRY_RUN", "1").strip() not in (
                    "0", "false", "False", "no", "NO"
                )
                if not _is_dry:
                    notify.notify_error(
                        "DryCycle",
                        (
                            f"⚠️ Trade cycle: 0 bought.\n"
                            f"Slots free: {slots_free}/{max_open}\n"
                            f"Cash: ${cash_avail:.0f}\n"
                            f"Candidates evaluated: {len(candidates)}, skipped: {len(skipped)}\n\n"
                            f"Top skip reasons:\n{reasons_txt}"
                        ),
                    )
                    logger.info("Dry-cycle alert sent (slots=%d cash=%.0f skipped=%d)",
                                slots_free, cash_avail, len(skipped))
                else:
                    logger.info("Dry-cycle alert SUPPRESSED (DRY_RUN): "
                                "slots=%d cash=%.0f skipped=%d",
                                slots_free, cash_avail, len(skipped))
        except Exception as _dce:
            logger.warning("Dry-cycle alert emit failed: %s", _dce)

        return results

    def _record_adaptive_outcome(self, bought_count: int, results: List[Dict]) -> bool:
        """Feed pipeline outcome to the adaptive_gates tracker.

        Called from BOTH the normal end-of-execute path AND the early-return
        path (all candidates dropped by filters). Prior version only called
        from the normal path; task #142 fixed the early-return miss that
        caused the streak to stay at 0 for consecutive dry cycles.

        Also resets the instance flag `_adaptive_confidence_blocked` so the
        next call starts clean.

        Returns:
            True if adaptive activation happened this call (either flag
            newly True) — signal to the caller that an immediate re-eval
            with the freshly-relaxed state may catch a candidate that was
            just blocked. See task #144.
        """
        try:
            if not getattr(self.cfg, "adaptive_gates_enabled", True):
                return False
            # BUG FIX 2026-07-23: DRY_RUN was polluting adaptive state — a
            # local `run_auto_trade` test with DRY_RUN would advance the
            # streak counter and even ACTIVATE relax flags, then send real
            # Telegram alerts. State file was permanently modified. Skip the
            # recorder entirely in DRY_RUN — adaptive is a LIVE-outcome
            # tracker, not a simulation counter.
            import os as _os_dry
            if _os_dry.getenv("TRADE_DRY_RUN", "1").strip() not in ("0", "false", "False", "no", "NO"):
                logger.info("Adaptive-gate recorder SKIPPED (DRY_RUN — no state pollution)")
                return False
            from core.trading.adaptive_gates import (
                record_pipeline_outcome, get_state,
            )
            # Snapshot state BEFORE recording so we can detect a same-call
            # activation (state was False → became True).
            state_before = get_state()
            was_conf_relaxed_before = bool(state_before.get("confidence_relaxed_active"))
            was_pt_relaxed_before = bool(state_before.get("analyst_pt_relaxed_active"))

            _conf_blocked = bool(getattr(self, "_adaptive_confidence_blocked", False))
            _regime_seen = getattr(self, "_adaptive_regime", "") or ""
            threshold = int(getattr(self.cfg, "adaptive_gates_dry_threshold", 5))
            _pt_blocked = any(
                "Analyst mean PT" in str(r.get("reason", "") or "")
                for r in (results or [])
            )
            pt_threshold = int(getattr(self.cfg, "adaptive_gates_pt_threshold", 3))
            _rr_blocked = bool(getattr(self, "_adaptive_rr_blocked", False))
            rr_threshold = int(getattr(self.cfg, "adaptive_gates_rr_threshold", 3))
            _ml_blocked = bool(getattr(self, "_adaptive_ml_blocked", False))
            ml_threshold = int(getattr(self.cfg, "adaptive_gates_ml_threshold", 5))
            _score_blocked = bool(getattr(self, "_adaptive_score_blocked", False))
            score_threshold = int(getattr(self.cfg, "adaptive_gates_score_threshold", 3))
            _msg = record_pipeline_outcome(
                bought=bought_count,
                confidence_dropped=_conf_blocked,
                regime=_regime_seen,
                threshold=threshold,
                analyst_pt_dropped=_pt_blocked,
                analyst_pt_threshold=pt_threshold,
                rr_dropped=_rr_blocked,
                rr_threshold=rr_threshold,
                ml_dropped=_ml_blocked,
                ml_threshold=ml_threshold,
                score_dropped=_score_blocked,
                score_threshold=score_threshold,
            )
            if _msg:
                # RESET messages (any successful buy) are positive events —
                # don't tag them "⚠️ Error" (misleading). Same for PRE-WARN.
                # Only actual "🔓 ACTIVATED" alerts are neutral warnings.
                # Fix 2026-07-23.
                try:
                    if "RESET" in _msg or "PRE-WARN" in _msg or "DEACTIVATED" in _msg:
                        notify._send(f"🔔 <b>AdaptiveGates</b>\n{_msg}")
                    else:
                        notify.notify_error("AdaptiveGates", _msg)
                except Exception:
                    logger.info("Adaptive-gate state change (notify failed): %s", _msg)
                logger.info("Adaptive-gate: %s", _msg)
            self._adaptive_confidence_blocked = False
            self._adaptive_regime = ""
            self._adaptive_rr_blocked = False
            self._adaptive_ml_blocked = False
            self._adaptive_score_blocked = False

            # Detect activation: any flag flipped False → True this call.
            state_after = get_state()
            was_rr_relaxed_before_local = bool(state_before.get("rr_relaxed_active"))
            was_ml_relaxed_before_local = bool(state_before.get("ml_relaxed_active"))
            was_score_relaxed_before = bool(state_before.get("score_relaxed_active"))
            activated = (
                (not was_conf_relaxed_before
                 and bool(state_after.get("confidence_relaxed_active")))
                or (not was_pt_relaxed_before
                    and bool(state_after.get("analyst_pt_relaxed_active")))
                or (not was_rr_relaxed_before_local
                    and bool(state_after.get("rr_relaxed_active")))
                or (not was_ml_relaxed_before_local
                    and bool(state_after.get("ml_relaxed_active")))
                or (not was_score_relaxed_before
                    and bool(state_after.get("score_relaxed_active")))
            )
            return activated
        except Exception as _ae:
            logger.warning("Adaptive gates recording failed: %s", _ae)
            return False

    def check_exits(self) -> List[Dict]:
        """Check open positions for target-date exits."""
        expired = self.tracker.check_target_date_exits()
        if not expired:
            logger.info("No positions at target date")
            return []

        results = []
        if not self.client.connect():
            logger.error("Cannot connect to IBKR for exit check")
            return []

        try:
            for ticker in expired:
                pos = self.tracker.get_position(ticker)
                if not pos:
                    continue
                logger.info("Target date reached for %s — closing", ticker)
                trade = self.client.buy_market(ticker, 0)  # placeholder
                # In practice: sell at market
                # For now, just log
                results.append({
                    "ticker": ticker,
                    "action": "TARGET_DATE_EXIT",
                    "status": "pending_manual" if self.cfg.dry_run else "executed",
                })
        finally:
            self.client.disconnect()

        return results

    def resubmit_protections(self, only_ticker: Optional[str] = None) -> List[Dict]:
        """Re-submit protective orders (trailing stop + limit sell) for open positions.

        Use when orders expired because they were placed as DAY instead of GTC,
        or via command_bus to manually re-protect a specific ticker.

        only_ticker: if provided, only resubmits for that one position.
        """
        positions = self.tracker.get_open_positions()
        if only_ticker:
            positions = [p for p in positions if p["ticker"].upper() == only_ticker.upper()]
        if not positions:
            logger.info("No open positions — nothing to resubmit")
            return []

        if not self.client.connect():
            logger.error("Failed to connect to IBKR — cannot resubmit")
            return []

        results = []
        try:
            for pos in positions:
                ticker = pos["ticker"]
                qty = pos["quantity"]
                entry_price = pos["entry_price"]
                stop_loss = pos.get("stop_loss", 0)
                target_price = pos.get("target_price", 0)

                # Prefer stored trailing_stop_pct — ratchet updates it in-place, so
                # this reflects the current effective trail (post-tightening). Falling
                # back to computing from stop_loss can cap at 8% (below original 9%)
                # and lose post-split/post-ratchet width entirely.
                stored_trail = float(pos.get("trailing_stop_pct", 0) or 0)
                if stored_trail > 0:
                    trail_pct = stored_trail
                elif stop_loss > 0 and entry_price > 0:
                    trail_pct = round((entry_price - stop_loss) / entry_price * 100, 1)
                    trail_pct = max(3.0, min(trail_pct, 8.0))
                else:
                    trail_pct = self.cfg.trailing_stop_pct

                logger.info(
                    "RESUBMIT: %s x%d | Trail: %.1f%% | Target: $%.2f",
                    ticker, qty, trail_pct, target_price,
                )

                result = self.client.resubmit_protective_orders(
                    ticker=ticker,
                    qty=qty,
                    trail_pct=trail_pct,
                    target_price=target_price,
                )

                # Update position with new order IDs
                new_order_ids = {
                    "buy": pos.get("order_ids", {}).get("buy", 0),
                    "trailing_stop": result["trailing_stop"].order_id,
                    "limit_sell": result["limit_sell"].order_id,
                    "oca_group": result.get("oca_group", ""),
                }
                self._update_position_order_ids(ticker, new_order_ids)

                status = "success" if result["trailing_stop"].status != "Error" else "error"
                results.append({
                    "ticker": ticker,
                    "status": status,
                    "trail_pct": trail_pct,
                    "target_price": target_price,
                    "order_ids": new_order_ids,
                })

                # Notify
                notify.notify_buy(
                    ticker, qty, entry_price, stop_loss, target_price,
                    pos.get("score", 0),
                    trail_pct=trail_pct,
                    rr=0,
                    target_date=pos.get("target_date", ""),
                    prefix="🔄 RESUBMIT",
                )
        finally:
            self.client.disconnect()

        ok = sum(1 for r in results if r["status"] == "success")
        fail = sum(1 for r in results if r["status"] == "error")
        logger.info("RESUBMIT complete: %d ok, %d failed", ok, fail)
        return results

    def _update_position_order_ids(self, ticker: str, new_order_ids: dict):
        """Update order IDs for an existing position."""
        positions = self.tracker.get_open_positions()
        for p in positions:
            if p["ticker"] == ticker:
                p["order_ids"] = new_order_ids
                break
        self.tracker.merge_save(positions)

    def emergency_close_all(self) -> bool:
        """Kill switch: cancel all open orders."""
        logger.warning("EMERGENCY CLOSE ALL triggered")
        if not self.client.connect():
            logger.error("Cannot connect for emergency close")
            return False
        try:
            return self.client.cancel_all_orders()
        finally:
            self.client.disconnect()

    # ── Internals ─────────────────────────────────────────────

    def _load_scan_results(self) -> Optional[pd.DataFrame]:
        """Load the most recent scan — auto (GH Actions) or manual (Streamlit).

        Compares modification times of:
          - data/scans/latest_scan_live.json/.parquet  (Streamlit / manual)
          - data/scans/latest_scan.parquet/.json       (GH Actions / auto)
        and loads whichever is newer.
        """
        scans_dir = Path("data/scans")
        candidates = [
            scans_dir / "latest_scan_live.json",
            scans_dir / "latest_scan_live.parquet",
            scans_dir / "latest_scan.parquet",
        ]
        # Find the most recently modified scan file
        best_path = None
        best_mtime = 0.0
        for p in candidates:
            if p.exists() and p.stat().st_mtime > best_mtime:
                best_mtime = p.stat().st_mtime
                best_path = p

        if best_path is None:
            logger.error("No scan results found in %s", scans_dir)
            return None

        # Staleness check — refuse to trade on scan data older than 4 hours.
        # Entry/stop/target from an old scan may be hundreds of bps off and
        # protective orders sized to stale volatility are unsafe.
        import time as _time
        age_sec = _time.time() - best_mtime
        MAX_SCAN_AGE_HOURS = 4

        # FALLBACK (2026-05-05 incident): if the file mtime says >4h but
        # git knows about a recent commit on this path, trust the git
        # commit time. `git checkout` sometimes preserves the blob's
        # original mtime when content hashes match, which made fresh
        # scans look 66h old to the previous staleness check.
        if age_sec > MAX_SCAN_AGE_HOURS * 3600:
            try:
                import subprocess as _sp
                # %ct = committer date (UNIX timestamp). Most recent commit
                # touching this exact path on the local repo.
                rel = str(best_path).replace(str(scans_dir.parent.parent) + "/", "")
                result = _sp.run(
                    ["git", "log", "-1", "--format=%ct", "--", rel],
                    capture_output=True, text=True, timeout=5,
                    cwd=scans_dir.parent.parent,
                )
                if result.returncode == 0 and result.stdout.strip():
                    commit_ts = int(result.stdout.strip())
                    git_age_sec = _time.time() - commit_ts
                    if git_age_sec < MAX_SCAN_AGE_HOURS * 3600:
                        logger.warning(
                            "File mtime says %.1fh old but git commit was "
                            "%.1fh ago — trusting git (likely git-checkout "
                            "preserved blob mtime).",
                            age_sec / 3600, git_age_sec / 3600,
                        )
                        age_sec = git_age_sec
            except Exception as _e:
                logger.debug("git commit-time fallback failed: %s", _e)

        if age_sec > MAX_SCAN_AGE_HOURS * 3600:
            hours = age_sec / 3600
            logger.error(
                "Scan file %s is %.1fh old (max %dh) — refusing to trade on stale data",
                best_path.name, hours, MAX_SCAN_AGE_HOURS,
            )
            return None

        logger.info("Loading scan from: %s (modified %s, age %.1fm)",
                     best_path.name,
                     pd.Timestamp.fromtimestamp(best_mtime).strftime("%Y-%m-%d %H:%M"),
                     age_sec / 60)
        try:
            if best_path.suffix == ".parquet":
                return pd.read_parquet(best_path)
            return pd.read_json(best_path)
        except Exception as e:
            logger.error("Failed to load scan results from %s: %s", best_path, e)
            return None

    def _strict_held_tickers(self) -> set:
        """Tickers IB says we hold. RAISES if the tracker file or IB positions are unreadable."""
        self.tracker.get_open_positions_strict()  # raises TrackerUnreadable on a corrupt file
        return {p.ticker for p in self.client.get_positions_strict() if p.quantity > 0}

    def _filter_candidates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply portfolio-informed smart filters for auto-trading.

        Filters based on virtual portfolio analysis (98 closed trades):
        - Score sweet spot: Q3-Q4 perform best, Q5 underperforms
        - ML Prob >= 0.4: below this, expected return is negative
        - Blocked sectors: Consumer Defensive = -4.47% avg, 20% win rate
        """
        # Normalize column names
        score_col = self._find_col(df, ["FinalScore_20d", "Score", "final_score"])
        rr_col = self._find_col(df, ["RewardRisk", "RR_Ratio", "RR", "rr"])
        ticker_col = self._find_col(df, ["Ticker", "ticker", "Symbol"])
        ml_col = self._find_col(df, ["ML_20d_Prob", "ml_prob", "ML_Prob"])
        sector_col = self._find_col(df, ["Sector", "sector"])
        regime_col = self._find_col(df, ["Market_Regime", "market_regime", "Regime"])
        # SignalQuality is the richer signal (High/Medium/Speculative based on signal count);
        # Confidence_Level is always "medium" for most scans, less useful
        confidence_col = self._find_col(df, ["SignalQuality", "Signal_Quality", "Confidence_Level", "Confidence"])
        reliability_col = self._find_col(df, ["Reliability_Score", "Reliability", "reliability"])
        entry_col = self._find_col(df, ["Entry_Price", "entry_price"])
        stop_col = self._find_col(df, ["Stop_Loss", "stop_loss"])

        # ── ML DEGENERACY GUARD (2026-09-29 audit) ──
        # If the model silently failed, the scan fills ML_20d_Prob with the neutral 0.5 (or one
        # constant) for every row. 0.5 sits INSIDE the 0.40-0.60 window, so a broken model would
        # PASS the ML gate for every candidate. A healthy scan has a spread (185 rows: std 0.07,
        # 185 distinct values). Refuse to trade off a collapsed ML column.
        if ml_col and ml_col in df.columns and len(df) >= 20:
            _mlv = pd.to_numeric(df[ml_col], errors="coerce")
            _half = float((_mlv == 0.5).mean())
            if _mlv.isna().mean() > 0.5 or _half > 0.5 or _mlv.nunique() <= 3 or float(_mlv.std() or 0) < 0.005:
                logger.error("ML degeneracy: %d rows, %.0f%% exactly 0.5, %d distinct, std %.4f — no trades",
                             len(df), _half * 100, int(_mlv.nunique()), float(_mlv.std() or 0))
                try:
                    notify.notify_error(
                        "ML model degenerate",
                        f"Scan ML_20d_Prob collapsed ({len(df)} rows, {_half*100:.0f}% exactly 0.5, "
                        f"{int(_mlv.nunique())} distinct values). Model probably failed silently — "
                        f"buys BLOCKED this cycle. Check the scan job / models/ bundle.")
                except Exception:
                    pass
                return pd.DataFrame()

        # ── R:R NORMALIZATION (revised 2026-05-14) ──
        # Forensic analysis on 8 system-bought closes showed losers had
        # AVG R:R 4.12 vs winners 2.50 — lottery-ticket pattern. Root cause:
        # scan emits artificially tight stop_loss values (ELVN: stop 1.6%
        # below entry → R:R inflates to 12.28). The 25% ranking weight on
        # R:R then promotes these "lottery" candidates over realistic ones.
        #
        # Fix: compute and inject an `effective_rr` column. Uses raw target
        # but FLOORS stop distance at 3% before computing R:R. Removes the
        # numerator inflation without rejecting the trade outright — the
        # min_rr_to_trade=2.0 floor still gates. CF (winner) had a scan
        # data corruption (stop > entry); for those rows we fall back to
        # raw RR if available (so CF isn't double-penalized by our fix).
        if entry_col and stop_col and entry_col in df.columns and stop_col in df.columns:
            e_vals = pd.to_numeric(df[entry_col], errors="coerce")
            s_vals = pd.to_numeric(df[stop_col], errors="coerce")
            t_vals_col = self._find_col(df, ["Target_Price", "target_price"])
            if t_vals_col:
                t_vals = pd.to_numeric(df[t_vals_col], errors="coerce")
                # Effective stop pct floored at 3%
                raw_stop_pct = (e_vals - s_vals) / e_vals * 100
                eff_stop_pct = raw_stop_pct.clip(lower=3.0)  # floor 3%
                eff_stop = e_vals * (1 - eff_stop_pct / 100)
                # R:R using floored stop
                eff_rr = (t_vals - e_vals) / (e_vals - eff_stop)
                df = df.copy()
                df["_effective_rr"] = eff_rr

        if not score_col or not ticker_col:
            logger.error("Missing required columns (Score/Ticker) in %s",
                         list(df.columns)[:15])
            return pd.DataFrame()

        result = df.copy()
        initial_count = len(result)

        # ── Market Regime Gate (CRITICAL) ───────────────────────
        # Don't trade at all if market is in PANIC/CORRECTION
        if regime_col and regime_col in result.columns:
            # Check the regime — it should be consistent across all rows (market-wide)
            regimes = result[regime_col].dropna().astype(str).str.upper().unique()
            blocked = [r for r in regimes if r in self.cfg.blocked_regimes_list]
            if blocked:
                logger.warning(
                    "MARKET REGIME BLOCK: regime=%s is blocked — no trades today",
                    blocked[0],
                )
                # (module-level `notify` is used; a local import here made `notify` a local
                # name for the whole function -> UnboundLocalError anywhere else in it)
                notify.notify_error(
                    "Market Regime",
                    f"Market regime is {blocked[0]} — auto-trade BLOCKED. No buys today."
                )
                return pd.DataFrame()

        # Score band filter — regime-aware via policy.regime_score_floor
        # (same helper risk_manager + dashboard preview use). Single source
        # of truth — when CONFIG knobs change, all three paths update together.
        cur_regime = ""
        if regime_col and regime_col in result.columns:
            _r = result[regime_col].dropna().astype(str).str.upper()
            if not _r.empty:
                cur_regime = _r.iloc[0]
        from core.trading.policy import regime_score_floor
        _min_score = regime_score_floor(cur_regime, self.cfg)
        scores = pd.to_numeric(result[score_col], errors="coerce")
        # Snapshot pre-score-filter for observability (near-miss log below).
        _pre_score_df = result.copy()
        result = result[
            (scores >= _min_score) &
            (scores <= self.cfg.max_score_to_trade)
        ]
        if result.empty:
            logger.info(
                "No stocks pass score filter (%.0f-%.0f, regime=%s)",
                _min_score, self.cfg.max_score_to_trade, cur_regime or "default",
            )
            # 2026-09-18 Phase 4b (observability): log top-3 near-misses so we
            # can see WHAT specifically fell short, not just "0 passed". Answers
            # the "is the gate blocking near-misses or is the market genuinely
            # bad?" question in-line, without needing a separate analysis run.
            try:
                _tk_col = next((c for c in ("ticker","Ticker","symbol","Symbol")
                                if c in _pre_score_df.columns), None)
                if _tk_col and score_col in _pre_score_df.columns:
                    _top = _pre_score_df.nlargest(3, score_col)
                    lines = []
                    for _, _row in _top.iterrows():
                        _s = float(_row.get(score_col, 0) or 0)
                        _gap = _s - _min_score
                        lines.append(f"{_row.get(_tk_col, '?')}={_s:.1f} ({_gap:+.1f} vs floor)")
                    if lines:
                        logger.info("  near-misses (top 3 by score): %s", " | ".join(lines))
            except Exception as _obe:
                logger.debug("near-miss log failed: %s", _obe)
            # Task #148: mark for adaptive-score recorder. If we saw candidates
            # with a score in the "would have passed if floor were 5pt lower"
            # zone, that's the dry-cycle signal.
            self._adaptive_score_blocked = True
            return result

        # ML probability filter — WINDOW (2026-06-05 sweet spot 0.40-0.55).
        # Pre-filter now enforces BOTH bounds so we don't waste rank/iteration
        # cycles on candidates the SSOT (policy.evaluate_static_gates) will
        # ultimately reject for ML > max_ml_prob.
        #
        # ADAPTIVE ML (task #146, 2026-08-05): mirrors adaptive RR pattern.
        # After N consecutive cycles blocked by ML, relax floor 0.40 → 0.35
        # if env TRADE_ADAPTIVE_ML_ENABLED=1. Streak is tracked regardless
        # (observability); actual floor-relax is opt-in.
        if getattr(self.cfg, "ml_gate_enabled", True) and ml_col and ml_col in result.columns:
            ml_vals = pd.to_numeric(result[ml_col], errors="coerce")
            before = len(result)
            _ml_max = float(getattr(self.cfg, "max_ml_prob", 0) or 0)
            _ml_min = float(self.cfg.min_ml_prob)
            try:
                if bool(getattr(self.cfg, "adaptive_gates_enabled", True)):
                    from core.trading.adaptive_gates import get_adaptive_ml_relaxed
                    if get_adaptive_ml_relaxed():
                        _relaxed = float(getattr(self.cfg, "adaptive_ml_relaxed_floor", 0.35))
                        if _relaxed < _ml_min:
                            logger.info(
                                "Adaptive ML ACTIVE — floor %.2f → %.2f for this cycle",
                                _ml_min, _relaxed,
                            )
                            _ml_min = _relaxed
            except Exception as _ae:
                # 2026-09-28 fix: was logger.debug (invisible). Adaptive-ML lookup
                # affects selection (relaxes floor after dry streak) — a silent
                # exception disables the safety-net that unblocks the trader
                # during long dry periods. Escalated to warning.
                logger.warning("Adaptive ML lookup failed (using non-relaxed floor): %s", _ae)

            if _ml_max > 0:
                result = result[(ml_vals >= _ml_min) & (ml_vals <= _ml_max)]
            else:
                result = result[ml_vals >= _ml_min]
            dropped = before - len(result)
            if dropped:
                _label = f"{_ml_min}-{_ml_max}" if _ml_max > 0 else f">={_ml_min}"
                logger.info("ML filter dropped %d stocks (window %s)", dropped, _label)
            if result.empty:
                logger.info("No stocks pass ML filter (window %s)",
                            f"{_ml_min}-{_ml_max}" if _ml_max > 0 else f">={_ml_min}")
                # Track for adaptive ML — task #146
                self._adaptive_ml_blocked = True
                return result

        # Sector blocklist filter
        blocked = self.cfg.blocked_sectors_list
        if blocked and sector_col and sector_col in result.columns:
            before = len(result)
            result = result[~result[sector_col].isin(blocked)]
            dropped = before - len(result)
            if dropped:
                logger.info("Sector filter dropped %d stocks (blocked: %s)",
                            dropped, blocked)

        # 2026-09-29: COHORT VETO — reject sector×score sub-buckets that pass
        # single-var gates but historically LOSE. Empirical n=44K attribution
        # found 5 buckets (Financial Services 78-84, Consumer Cyclical 72-75,
        # Healthcare 72-78, Communication Services 75-78, Industrials 81-84)
        # with mean_return < -1% AND n >= 30. Removing them lifts expected
        # return from +1.09% to +2.90% (+1.82pp/trade) while cutting 38% of
        # trades. Env-toggle: TRADE_COHORT_VETO_ENABLED=0 to disable.
        if sector_col and sector_col in result.columns and score_col in result.columns:
            from core.trading.cohort_veto import get_veto_reason
            before = len(result)
            def _cohort_check(row):
                return get_veto_reason(str(row.get(sector_col, "")), float(row.get(score_col, 0) or 0))
            veto_reasons = result.apply(_cohort_check, axis=1)
            vetoed_mask = veto_reasons.astype(bool)
            if vetoed_mask.any():
                # Log which tickers got vetoed + why (helps operator understand)
                vetoed_rows = result[vetoed_mask]
                for _, vr in vetoed_rows.iterrows():
                    tk = vr.get(ticker_col, "?")
                    reason = veto_reasons.loc[vr.name]
                    logger.info("Cohort veto: %s — %s", tk, reason)
                result = result[~vetoed_mask]
                logger.info("Cohort-veto dropped %d stocks (see per-ticker reasons above)",
                            before - len(result))

        # ── MOMENTUM-vs-SPY FILTER (added 2026-05-14 from SPY comparison) ──
        # 31-day forensic showed StockScout underperformed SPY by -1.41pp
        # despite a healthy PF 2.42. Root cause: our ranking favored
        # high-R:R Energy/value names while SPY's gains were dominated
        # by mega-cap tech (which has low R:R but persistent momentum).
        #
        # CAVEAT: our scan deliberately selects mean-reversion / pullback
        # setups, so scan-avg Return_5d ≈ 0% (below SPY). A strict filter
        # (e.g., SPY - 1pp) rejected 100% of candidates in initial test.
        # Solution: very loose default threshold (5pp lag) — only blocks
        # CATASTROPHIC relative weakness. The 5% ranking boost (below)
        # provides the real bias toward market-leaders.
        # Toggle: TRADE_MOMENTUM_VS_SPY_ENABLED (default true).
        # Threshold: TRADE_MOMENTUM_VS_SPY_MAX_LAG (default 5.0pp).
        # SPY fetch fails open — filter becomes a no-op.
        import os as _os
        mom_enabled = _os.getenv("TRADE_MOMENTUM_VS_SPY_ENABLED", "true").lower() in ("1", "true", "yes")
        mom_lag_max = float(_os.getenv("TRADE_MOMENTUM_VS_SPY_MAX_LAG", "5.0"))
        ret5d_col = self._find_col(result, ["Return_5d", "Returns_5d", "5d_Return"])
        if mom_enabled and ret5d_col and ret5d_col in result.columns:
            spy_5d = _fetch_spy_5d_return()
            if spy_5d != 0.0:  # successful fetch (0.0 means failure)
                # Allow within `mom_lag_max` pp under SPY (small underperformance OK)
                # but reject anything more
                threshold = spy_5d - mom_lag_max
                ret_vals = pd.to_numeric(result[ret5d_col], errors="coerce")
                # NaN rows pass (don't penalize missing data)
                mom_ok = ret_vals.isna() | (ret_vals >= threshold)
                before = len(result)
                result = result[mom_ok]
                dropped = before - len(result)
                if dropped:
                    logger.info(
                        "Momentum-vs-SPY filter: SPY 5d=%+.2f%%, threshold=%+.2f%%, "
                        "dropped %d candidate(s) lagging market",
                        spy_5d, threshold, dropped,
                    )
                if result.empty:
                    logger.info(
                        "No candidates pass momentum-vs-SPY filter (SPY 5d=%+.2f%%)",
                        spy_5d,
                    )
                    return result

        # RR filter — uses _effective_rr if available (computed above with
        # stop_distance floor 3%), otherwise raw rr_col. Forensic analysis
        # 2026-05-14 showed scan-tight stops produce R:R 10+ that
        # over-promotes lottery-ticket candidates.
        # RR WINDOW (2026-06-05 sweet spot 3.0-5.0). Pre-filter enforces both
        # bounds so the SSOT doesn't have to reject 7+ RR candidates after
        # they've consumed rank/iteration cycles.
        #
        # ADAPTIVE RR (task #145, 2026-07-23): if adaptive_gates has activated
        # rr_relaxed_active (after N consecutive dry cycles blocked by RR),
        # use a lowered floor for this cycle. Reset happens on any buy.
        _rr_max = float(getattr(self.cfg, "max_rr_to_trade", 0) or 0)
        _min_rr_effective = float(self.cfg.min_rr_to_trade)
        try:
            if bool(getattr(self.cfg, "adaptive_gates_enabled", True)):
                from core.trading.adaptive_gates import get_adaptive_rr_relaxed
                if get_adaptive_rr_relaxed():
                    _relaxed_floor = float(
                        getattr(self.cfg, "adaptive_rr_relaxed_floor", 2.0)
                    )
                    if _relaxed_floor < _min_rr_effective:
                        logger.info(
                            "Adaptive RR ACTIVE — floor %.2f → %.2f for this cycle",
                            _min_rr_effective, _relaxed_floor,
                        )
                        _min_rr_effective = _relaxed_floor
        except Exception as _ae:
            # 2026-09-28 fix: same reasoning as adaptive ML above — escalated
            # from debug so a broken adaptive layer becomes visible instead of
            # silently trading with the strict floor forever.
            logger.warning("Adaptive RR lookup failed (using non-relaxed floor): %s", _ae)

        def _apply_rr(rr_vals):
            if _rr_max > 0:
                return result[(rr_vals >= _min_rr_effective) & (rr_vals <= _rr_max)]
            return result[rr_vals >= _min_rr_effective]

        if "_effective_rr" in result.columns:
            rr_vals = pd.to_numeric(result["_effective_rr"], errors="coerce")
            if rr_col and rr_col in result.columns:
                raw_rr = pd.to_numeric(result[rr_col], errors="coerce")
                rr_vals = rr_vals.fillna(raw_rr)
            result = _apply_rr(rr_vals)
            if result.empty:
                logger.info(
                    "No stocks pass effective-RR filter (window %.1f-%.1f)",
                    _min_rr_effective, _rr_max or 999,
                )
                # Track for adaptive RR — task #145
                self._adaptive_rr_blocked = True
                return result
        elif rr_col and rr_col in result.columns:
            rr_vals = pd.to_numeric(result[rr_col], errors="coerce")
            result = _apply_rr(rr_vals)
            if result.empty:
                logger.info("No stocks pass RR filter (window %.1f-%.1f)",
                            _min_rr_effective, _rr_max or 999)
                self._adaptive_rr_blocked = True
                return result

        # ATR floor (NEW 2026-06-05) — volatility = opportunity.
        # Pre-filter so low-vol stocks (ATR < 4%) don't waste rank cycles.
        _min_atr = float(getattr(self.cfg, "min_atr_pct", 0) or 0)
        if _min_atr > 0:
            for _atr_col in ("ATR_Pct", "atr_pct"):
                if _atr_col in result.columns:
                    atr_vals = pd.to_numeric(result[_atr_col], errors="coerce")
                    before = len(result)
                    # 2026-06-12: treat ATR=0 / NaN as MISSING DATA (pass through).
                    # Real stocks have non-zero ATR; 0.000 means upstream
                    # provider failed. Don't kill valid picks because of that.
                    # Drop only real low-vol stocks (0 < atr < min_atr).
                    keep = (atr_vals.isna()) | (atr_vals == 0) | (atr_vals >= _min_atr)
                    result = result[keep]
                    dropped = before - len(result)
                    if dropped:
                        logger.info("ATR filter dropped %d stocks (ATR < %.2f)",
                                    dropped, _min_atr)
                    if result.empty:
                        logger.info("No stocks pass ATR filter (>= %.2f)", _min_atr)
                        return result
                    break

        # Confidence filter — regime-aware. In TREND_UP / MODERATE_UP markets
        # Medium-quality setups are tradable (the macro tailwind compensates
        # for thinner per-stock confirmation). In SIDEWAYS we keep the High
        # bar; DISTRIBUTION is even stricter (cfg default already "High",
        # but we don't lower it). PANIC/CORRECTION are blocked entirely
        # upstream by blocked_regimes.
        if confidence_col and confidence_col in result.columns:
            # Confidence floor — regime-aware via policy.confidence_floor
            # (single source of truth — preview and production agree).
            from core.trading.policy import confidence_floor as _cf
            from core.trading.policy import _CONF_MAP as conf_map
            cur_regime = ""
            if regime_col and regime_col in result.columns:
                _r = result[regime_col].dropna().astype(str).str.upper()
                if not _r.empty:
                    cur_regime = _r.iloc[0]
            min_conf_val = _cf(cur_regime, self.cfg)
            conf_vals = result[confidence_col].astype(str).str.upper().map(
                lambda x: conf_map.get(x, 0)
            )
            before = len(result)
            result = result[conf_vals >= min_conf_val]
            dropped = before - len(result)
            if dropped:
                _floor_label = {3: "High", 2: "Medium", 1: "Low"}.get(min_conf_val, "?")
                logger.info(
                    "Confidence filter dropped %d stocks (< %s, regime=%s)",
                    dropped, _floor_label, cur_regime or "default",
                )
            # Track for adaptive gate: if this filter emptied the pool AND
            # its floor was High (i.e. the user isn't already at Medium),
            # this cycle counts toward the dry-streak.
            if dropped > 0 and result.empty and min_conf_val >= 3:
                self._adaptive_confidence_blocked = True
                self._adaptive_regime = cur_regime or ""
            if result.empty:
                logger.info(
                    "No stocks pass confidence filter (regime=%s)",
                    cur_regime or "default",
                )
                return result

        # Reliability filter — only trade stocks with reliable data
        if reliability_col and reliability_col in result.columns:
            rel_vals = pd.to_numeric(result[reliability_col], errors="coerce")
            before = len(result)
            result = result[rel_vals >= self.cfg.min_reliability]
            dropped = before - len(result)
            if dropped:
                logger.info("Reliability filter dropped %d stocks (< %.0f)",
                            dropped, self.cfg.min_reliability)
            if result.empty:
                logger.info("No stocks pass reliability filter (>= %.0f)", self.cfg.min_reliability)
                return result

        # Remove already-held tickers (check both tracker AND live IBKR positions)
        # 2026-09-29 (audit): FAIL CLOSED. Both readers used to swallow errors and return [],
        # so an IB hiccup or a corrupt open_positions.json made every ticker look buyable and
        # every slot free. Without trustworthy dedup data we do not buy this cycle.
        try:
            ibkr_held = self._strict_held_tickers()
        except Exception as _dd_err:
            logger.error("DEDUP DATA UNAVAILABLE (%s) — refusing to trade this cycle (fail-closed)", _dd_err)
            try:
                from core.trading import notifications as _nf
                _nf.notify_error("Buy path blocked", f"Held-position data unavailable ({_dd_err}). No buys this cycle.")
            except Exception:
                pass
            return result.iloc[0:0]
        # 2026-09-29 (audit): also skip tickers with an ACTIVE BUY order on IB (any clientId) —
        # covers an overlapping/manual run whose order has been sent but not yet filled.
        try:
            from core.trading.ibkr_client import _ib_symbol as _ibsym
            _open_buys = self.client.get_open_buy_symbols()
        except Exception as _ob_err:
            logger.warning("open-BUY-order check unavailable: %s", _ob_err)
            _ibsym, _open_buys = (lambda t: t), set()
        result = result[
            ~result[ticker_col].apply(
                lambda t: self.tracker.is_holding(t) or t in ibkr_held
                or _ibsym(t) in _open_buys
            )
        ]

        logger.info("Smart filter: %d → %d candidates", initial_count, len(result))

        # ── Combined rank — SINGLE-PASS WEIGHTED SUM ──
        # Audit H5 (2026-05-01): the previous version applied multipliers
        # SEQUENTIALLY:
        #     rank = base(45/25/20) → rank * 0.9 + sector * 0.1
        #            → rank * 0.9 + insider * 0.1
        # That produced an effective weighting of:
        #     score   = 0.45 * 0.9 * 0.9 = 0.3645  (advertised: 0.45)
        #     RR      = 0.25 * 0.9 * 0.9 = 0.2025  (advertised: 0.25)
        #     ML      = 0.20 * 0.9 * 0.9 = 0.1620  (advertised: 0.20)
        #     sector  = 0.10 * 0.9       = 0.0900  (advertised: 0.10)
        #     insider = 0.10             = 0.1000  (advertised: 0.10)
        #     ─────────────────────────────────────
        #     total                    = 0.9190 ≠ 1.0
        # The headline weights AND the total were both wrong.
        #
        # Now: collect every available signal as a (weight, normalized series)
        # pair, then compute the weighted sum in ONE pass at the end.
        # Weights are renormalized to sum to exactly 1.0 across whatever
        # signals are present this run (so missing data degrades gracefully
        # without silently re-distributing weight).
        def _norm(series):
            s = pd.to_numeric(series, errors="coerce")
            rng = s.max() - s.min()
            if pd.isna(rng) or rng < 1e-9:
                return s * 0.0 + 0.5  # all-equal → neutral 0.5
            return (s - s.min()) / rng

        # 2026-06-05 LATE NIGHT: REBALANCED based on Supabase backtest
        # (18,709 production scan rows + actual forward returns).
        #
        # The OLD weights (SCORE=0.45 dominant) were PROVEN suboptimal:
        #   On OLD PROD pool (n=1957):
        #     CURRENT (score 0.45):  TOP-2 returns +2.55% (WORSE than pool +2.62%!)
        #     RR-HEAVY (rr 0.50):    TOP-2 returns +6.34% ← BEST
        #     ATR-HEAVY (atr 0.40):  TOP-2 returns +5.18%
        # Picking by SCORE was even worse than random pick from the pool.
        #
        # Component correlations with fwd_return_20d (n=18,709):
        #   final_score:  -0.13  (NEGATIVE — score↑ returns↓)
        #   ml_prob:      sweet-spot peak around 0.45-0.50
        #   rr_ratio:     +0.088 (best stable signal)
        #   atr_pct:      +0.140 (POSITIVE — vol = opportunity)
        #
        # 2026-06-26 rebalance — deep dive on 1,748 trades exposed a gap:
        # `Fundamental_Score` was NOT in the ranking but turned out to be
        # the strongest single-signal picker. Within the tradeable universe
        # (n=303): corr(fund, return) = +0.117 p=0.04 SIG, while corr(rr)
        # = -0.07 NS and corr(ml_prob) = -0.05 NS. Simulated top-3 per
        # scan day: rank-by-fund alone = +8.98% vs current weighted blend
        # = +4.65%. Added Tech_Score (top-3 by tech alone = +6.72%) at a
        # smaller weight as a complementary momentum signal. Dropped
        # WEIGHT_SCORE to 0 (FinalScore is anti-predictive at the ranker
        # stage even though it's still used as the gate floor).
        #
        # Weights sum to EXACTLY 1.00 (plus WEIGHT_MOM=0.05 added below
        # only when SPY momentum data is available → renormalized).
        WEIGHT_FUND = 0.25     # NEW 2026-06-26 — top single-signal picker (+8.98% top-3)
        WEIGHT_RR = 0.30       # was 0.40 — still important but corr near zero in tradeable universe
        WEIGHT_ML = 0.20       # was 0.25
        WEIGHT_ATR = 0.10      # was 0.15
        WEIGHT_TECH = 0.05     # NEW 2026-06-26 — momentum complement (+6.72% top-3)
        WEIGHT_SCORE = 0.00    # was 0.05 — anti-predictive in tradeable universe (corr -0.04)
        WEIGHT_SECTOR = 0.05
        WEIGHT_INSIDER = 0.05
        # 0.25 + 0.30 + 0.20 + 0.10 + 0.05 + 0.00 + 0.05 + 0.05 = 1.00 ✓

        signals = [(WEIGHT_SCORE, _norm(result[score_col]))]

        # RANKING: prefer effective_rr (stop-distance floored at 3%) over
        # raw rr_col. Then ALSO cap at 5 — even if a ticker has wide stop
        # but absurdly high target (target $200 from $30 entry = 5x+ raw R:R
        # but no stop inflation), prevent one extreme from compressing
        # everyone else into the bottom half. Filter (min_rr_to_trade=2)
        # is unaffected — it uses the same normalized value.
        rr_for_ranking_src = None
        if "_effective_rr" in result.columns:
            rr_for_ranking_src = result["_effective_rr"]
        elif rr_col and rr_col in result.columns:
            rr_for_ranking_src = result[rr_col]
        if rr_for_ranking_src is not None:
            rr_for_ranking = pd.to_numeric(rr_for_ranking_src, errors="coerce").clip(upper=5.0)
            signals.append((WEIGHT_RR, _norm(rr_for_ranking)))

        # MOMENTUM-vs-SPY ranking BOOST (added 2026-05-14).
        # In addition to the hard filter above, give a small ranking weight
        # to candidates that BEAT SPY in the recent 5d. Helps prefer
        # market-leaders within the surviving pool. Weight kept modest
        # (5%) so it doesn't dominate fundamental signals. Disabled if
        # the SPY fetch failed (filter would also be disabled).
        if (mom_enabled and ret5d_col and ret5d_col in result.columns
                and _SPY_5D_CACHE.get("return") is not None):
            spy_5d_val = _SPY_5D_CACHE["return"]
            # Per-candidate "momentum surplus" vs SPY (+ = outperform)
            surplus = pd.to_numeric(result[ret5d_col], errors="coerce") - spy_5d_val
            # Cap so one super-strong outlier doesn't compress the rest
            surplus_capped = surplus.clip(-10.0, 10.0)
            WEIGHT_MOM = 0.05
            signals.append((WEIGHT_MOM, _norm(surplus_capped)))

        if ml_col and ml_col in result.columns:
            signals.append((WEIGHT_ML, _norm(result[ml_col])))

            # ML sub-window bimodal penalty (2026-07-03).
            # Live-data backtest: ML 0.40-0.45 = +4.24%, 0.45-0.55 = +2.04%
            # (dead zone), 0.55-0.60 = +4.93%. Add a small penalty for
            # picks inside the dead zone so ties tilt toward the wings.
            # Non-gating (still passes if ML in [0.40, 0.60]) — pure
            # rank tilt.
            WEIGHT_ML_DEADZONE = 0.03
            try:
                ml_v = pd.to_numeric(result[ml_col], errors="coerce").fillna(0)
                # Deadzone penalty: 1.0 outside 0.45-0.55, 0.0 in dead center.
                # Triangular: distance from 0.50, capped 0 at boundaries.
                dist_from_center = (ml_v - 0.50).abs()
                # Penalty = 0 when distance > 0.05 (outside deadzone),
                # scales up to 0.05 at ml=0.50 (dead center).
                # Convert to bonus: outside deadzone gets full weight,
                # inside deadzone loses weight linearly.
                deadzone_bonus = (dist_from_center * 20).clip(0.0, 1.0)  # 0..1
                signals.append((WEIGHT_ML_DEADZONE, _norm(deadzone_bonus)))
            except Exception as _e:
                logger.debug("ml deadzone penalty skipped: %s", _e)

        # ATR signal (NEW 2026-06-05) — Supabase backtest showed +0.14 corr
        # with fwd_return_20d. ATR 5-7% returns +6.13% mean (n=1960) vs
        # ATR 0-2% returns -0.86% (n=1600). Volatility = opportunity for
        # 20-day swing strategy. Find ATR column (column name varies).
        for atr_col_candidate in ("ATR_Pct", "atr_pct", "ATR%", "atr"):
            if atr_col_candidate in result.columns:
                signals.append((WEIGHT_ATR, _norm(result[atr_col_candidate])))
                break

        # Fundamental score (NEW 2026-06-26) — strongest single-signal picker
        # on 1,748-trade analysis (rank top-3 by fund alone = +8.98% per day).
        # corr(fund, fwd_return) = +0.117 p=0.04 SIG within tradeable universe.
        for fund_col_candidate in ("Fundamental_Score", "fundamental_score"):
            if fund_col_candidate in result.columns:
                signals.append((WEIGHT_FUND, _norm(result[fund_col_candidate])))
                break

        # Technical score (NEW 2026-06-26) — second-best single-signal picker
        # (rank top-3 by tech alone = +6.72%). Smaller weight; complements
        # fundamental_score with a momentum/price-action component.
        for tech_col_candidate in ("TechScore_20d", "Tech_Score", "technical_score"):
            if tech_col_candidate in result.columns:
                signals.append((WEIGHT_TECH, _norm(result[tech_col_candidate])))
                break

        # SPECULATIVE ranking bonus (NEW 2026-07-17) — deep-dive on 402
        # closed Supabase positions (March-June 2026) found:
        #   speculative: n=80  mean +3.98%  p<0.001 (HIGHLY significant)
        #   core:        n=322 mean +0.33%  p=0.426 (not significant)
        #   speculative + score 73-80: n=20  mean +7.48%  p=0.002 ***
        #   speculative + score 80-85: n=9   mean +7.69%  p=0.029 **
        # Delta +$3.65/trade. Speculative candidates peak >+5% at 56.2%
        # rate vs core 40.7%.
        # Caveat: much of the lift is April 2026 (SPEC +5.9% vs CORE -0.8%);
        # March was inverse. Regime-sensitive but statistically robust.
        # Add small ranking bonus so specs bubble up when competing.
        # Env kill-switch: TRADE_SPEC_BONUS_WEIGHT=0 disables.
        import os as _os
        try:
            WEIGHT_SPEC = float(_os.getenv("TRADE_SPEC_BONUS_WEIGHT", "0.05"))
        except Exception:
            WEIGHT_SPEC = 0.05
        try:
            risk_col_spec = next((c for c in ("Risk_Level", "risk_level", "risk_class") if c in result.columns), None)
            if risk_col_spec and WEIGHT_SPEC > 0:
                spec_mask = (result[risk_col_spec].astype(str).str.lower() == "speculative").astype(float)
                if spec_mask.sum() > 0:
                    signals.append((WEIGHT_SPEC, spec_mask))
                    logger.debug("spec bonus: %d speculative candidates get +%.0f%% rank weight",
                                 int(spec_mask.sum()), WEIGHT_SPEC * 100)
        except Exception as _e:
            logger.debug("speculative bonus skipped: %s", _e)

        # ELITE bonus (NEW 2026-07-03) — deep-dive on 1,748 trades found:
        #   fund>=45 + tech>=60 + vol_surge<1.0 → +10.69% mean, 85% WR (n=81)
        #   vs baseline gate-passed → +6.11% mean
        # That's +4.6pp lift PER TRADE from this combined signal. Apply as
        # a small ranking bonus (5%) to bubble ELITE candidates to top-3.
        WEIGHT_ELITE = 0.05
        try:
            fund_col = next((c for c in ("Fundamental_Score","fundamental_score") if c in result.columns), None)
            tech_col = next((c for c in ("TechScore_20d","Tech_Score","technical_score") if c in result.columns), None)
            vs_col = next((c for c in ("Volume_Surge","volume_surge","VolumeSurge") if c in result.columns), None)
            if fund_col and tech_col and vs_col:
                fund_v = pd.to_numeric(result[fund_col], errors="coerce").fillna(0)
                tech_v = pd.to_numeric(result[tech_col], errors="coerce").fillna(0)
                vs_v = pd.to_numeric(result[vs_col], errors="coerce").fillna(0)
                elite_mask = ((fund_v >= 45) & (tech_v >= 60) & (vs_v > 0) & (vs_v < 1.0)).astype(float)
                signals.append((WEIGHT_ELITE, elite_mask))
        except Exception as _e:
            logger.debug("elite bonus skipped: %s", _e)

        # SECTOR CHAMPION bonus (NEW 2026-07-21) — validated on 402 real
        # Supabase closes. Score×Sector cohorts with WR>=70% AND mean>+2%:
        #   Energy 70-75 n=12 WR=75.0% mean=+2.88%
        #   Energy 75-80 n=14 WR=78.6% mean=+3.49%
        #   Energy 80-85 n=23 WR=73.9% mean=+5.24%
        #   Technology 70-85 (all 3 bands) WR=70-75% mean=+3.94..+5.98%
        #   Healthcare 70-75 n=13 WR=84.6% mean=+2.69%
        # vs baseline (all 402): mean=+1.06% WR=51.0%.
        # Env kill-switch: TRADE_SECTOR_CHAMPION_WEIGHT=0 disables.
        try:
            from core.trading.sector_champion import champion_bonus_mask
            WEIGHT_CHAMPION = float(_os.getenv("TRADE_SECTOR_CHAMPION_WEIGHT", "0.05"))
            score_col_ch = next((c for c in ("FinalScore_20d","Score","final_score") if c in result.columns), None)
            if sector_col and score_col_ch and WEIGHT_CHAMPION > 0:
                score_v = pd.to_numeric(result[score_col_ch], errors="coerce").fillna(0)
                champion_mask = result.apply(
                    lambda r: champion_bonus_mask(str(r.get(sector_col, "")), float(r.get(score_col_ch, 0) or 0)),
                    axis=1,
                ).astype(float)
                if champion_mask.sum() > 0:
                    signals.append((WEIGHT_CHAMPION, champion_mask))
                    logger.debug("sector champion bonus: %d candidates get +%.0f%% rank weight",
                                 int(champion_mask.sum()), WEIGHT_CHAMPION * 100)
        except Exception as _e:
            logger.debug("sector champion bonus skipped: %s", _e)

        # Volume_surge as an INVERTED ranking penalty (2026-07-03).
        # Correlation -0.117 SIG with forward returns. Within the passing
        # window (<1.5, already filtered by gate), LOWER surge is better.
        # We add a small 5% weight to the inverted signal so a stock with
        # vs=0.8 out-ranks vs=1.4, all else equal. This is additive on top
        # of the ELITE bonus which specifically requires vs<1.0.
        WEIGHT_VS_INV = 0.05
        try:
            vs_col2 = next((c for c in ("Volume_Surge","volume_surge","VolumeSurge") if c in result.columns), None)
            if vs_col2:
                vs_series = pd.to_numeric(result[vs_col2], errors="coerce").fillna(1.0)
                # Invert: lower vs → higher score. Cap at 0..1.5, then invert.
                vs_capped = vs_series.clip(lower=0.0, upper=1.5)
                vs_inverted = 1.5 - vs_capped  # 0.8 → 0.7, 1.4 → 0.1
                signals.append((WEIGHT_VS_INV, _norm(vs_inverted)))
        except Exception as _e:
            logger.debug("volume_surge inverse skipped: %s", _e)

        # Sector momentum signal (positive ranking input, not just block).
        if sector_col and sector_col in result.columns:
            try:
                sector_boost = self._compute_sector_momentum_boost(result[sector_col])
                signals.append((WEIGHT_SECTOR, sector_boost))
            except Exception as _e:
                logger.debug("sector momentum boost skipped: %s", _e)

        # ── LIVE-WR SECTOR AWARENESS (Audit H7, 2026-05-01) ──
        # Adjust rank by historical performance OF THE SAME SECTOR in
        # this strategy's live trade log. Idea: if we've lost 5/5 in
        # Energy lately, rank Energy candidates LOWER even when their
        # forward-looking signals (score, RR, ML) are strong — the live
        # data is telling us this strategy isn't capturing those wins.
        #
        # Implementation: compute per-sector P&L over the last
        # `live_wr_window` closed trades, normalize to [0..1] across
        # all sectors present, give it a small (default 5%) weight in
        # the rank. New sectors with no trade history get 0.5 (neutral).
        # Disabled when there are <5 closed trades total (premature).
        if sector_col and sector_col in result.columns:
            try:
                LIVE_WR_WINDOW = 30
                LIVE_WR_WEIGHT = 0.05
                trade_log = self.tracker.get_trade_log()
                closes = [
                    t for t in trade_log
                    if t.get("action") == "CLOSE"
                    and t.get("pnl") is not None
                ]
                if len(closes) >= 5:
                    recent_closes = closes[-LIVE_WR_WINDOW:]
                    sector_pnls: Dict[str, list] = {}
                    for c in recent_closes:
                        sec_c = str(c.get("sector", "") or "")
                        if not sec_c:
                            # Look up from open_positions history if tracker
                            # didn't persist sector on the CLOSE row.
                            continue
                        sector_pnls.setdefault(sec_c, []).append(
                            float(c.get("pnl") or 0)
                        )
                    # Average pnl per sector → normalize to [0..1]
                    if sector_pnls:
                        avg_by_sector = {s: sum(v) / len(v) for s, v in sector_pnls.items()}
                        vals = list(avg_by_sector.values())
                        rng = max(vals) - min(vals)
                        if rng > 1e-9:
                            sector_live_wr = {
                                s: (v - min(vals)) / rng
                                for s, v in avg_by_sector.items()
                            }
                        else:
                            sector_live_wr = {s: 0.5 for s in avg_by_sector}
                        # Map per-row; unknown sectors → 0.5 (neutral)
                        live_wr_series = result[sector_col].astype(str).map(
                            lambda s: sector_live_wr.get(s, 0.5)
                        ).astype(float)
                        signals.append((LIVE_WR_WEIGHT, live_wr_series))
                        logger.info(
                            "LIVE-WR sector boost: %s",
                            ", ".join(
                                f"{s}={sector_live_wr.get(s, 0.5):.2f}"
                                for s in avg_by_sector
                            ),
                        )
            except Exception as _e:
                logger.debug("live-WR sector ranking skipped: %s", _e)

        # Insider buying signal (Form 4 from SEC EDGAR). Only computed
        # for the top-20 candidates by base rank to cap API spend; the
        # rest get 0, which is the unbiased neutral for an additive signal.
        if self.cfg.insider_signal_enabled:
            try:
                # Compute a provisional rank (score-only) to pick the top 20
                provisional_rank = _norm(result[score_col])
                top_idx = provisional_rank.sort_values(ascending=False).head(20).index
                from core.data.insider_signal import insider_score as _ins_score
                insider_vals = []
                for idx in result.index:
                    if idx in top_idx:
                        ticker = str(result.loc[idx, ticker_col])
                        insider_vals.append(_ins_score(ticker))
                    else:
                        insider_vals.append(0.0)
                ins_series = pd.Series(insider_vals, index=result.index)
                signals.append((WEIGHT_INSIDER, ins_series))
                if (ins_series > 0).any():
                    boosted = result[ins_series > 0][ticker_col].tolist()
                    logger.info("INSIDER BOOST: %s have insider buying", boosted)
            except Exception as _e:
                logger.debug("insider signal skipped: %s", _e)

        # Renormalize weights so they sum to 1.0 across whatever signals
        # are actually present (graceful degradation: a yfinance outage
        # disabling sector momentum won't silently shift weight to insider).
        total_weight = sum(w for w, _ in signals)
        if total_weight <= 0:
            rank = _norm(result[score_col])  # fallback
        else:
            rank = sum((w / total_weight) * series for w, series in signals)

        # Log the effective weights for observability — invisible weight
        # drift bugs (like the previous compounded multipliers) will show
        # up immediately in the logs after this commit.
        try:
            effective = ", ".join(
                f"{name}={w/total_weight:.2f}"
                for name, (w, _) in zip(
                    ["score", "rr", "ml", "sector", "insider"][:len(signals)],
                    signals,
                )
            )
            logger.info("RANK WEIGHTS (effective): %s (total signals: %d)",
                        effective, len(signals))
        except Exception:
            pass

        result["_rank_score"] = rank
        result = result.sort_values("_rank_score", ascending=False)
        result = result.drop(columns=["_rank_score"])

        return result

    def _compute_sector_momentum_boost(self, sector_series) -> "pd.Series":
        """Map each row's sector to a 30-day-momentum-based [0,1] score.
        Strong sectors (XLE +5%) get ~1.0, weak sectors (XLE -5%) get ~0.0.

        Cached per-call: only fetches each unique ETF once per filter run.
        Falls back to neutral 0.5 on errors.
        """
        import pandas as pd
        sector_to_etf = {
            "Technology": "XLK", "Communication Services": "XLC",
            "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP",
            "Financial Services": "XLF", "Health Care": "XLV",
            "Healthcare": "XLV", "Industrials": "XLI",
            "Real Estate": "XLRE", "Utilities": "XLU",
            "Materials": "XLB", "Basic Materials": "XLB",
            "Energy": "XLE",
        }
        # Cache momentum per unique ETF
        unique_sectors = set(s for s in sector_series.dropna().unique() if s)
        etf_momentum = {}
        try:
            import yfinance as yf
            for sec in unique_sectors:
                etf = sector_to_etf.get(sec)
                if etf is None:
                    etf_momentum[sec] = 0.5  # unknown sector
                    continue
                try:
                    # Same timeout pattern as _fetch_analyst_target — yfinance
                    # .history() can also hang on slow CDN responses.
                    def _fetch_etf_hist(_etf=etf):
                        return yf.Ticker(_etf).history(period="35d", interval="1d")
                    from concurrent.futures import ThreadPoolExecutor, TimeoutError as _ETO
                    try:
                        with ThreadPoolExecutor(max_workers=1) as _ex:
                            hist = _ex.submit(_fetch_etf_hist).result(timeout=8.0)
                    except _ETO:
                        logger.warning(
                            "Sector ETF %s history fetch TIMED OUT — using neutral 0.5",
                            etf,
                        )
                        etf_momentum[sec] = 0.5
                        continue
                    if hist is None or len(hist) < 25:
                        etf_momentum[sec] = 0.5
                        continue
                    closes = hist["Close"].dropna()
                    if len(closes) < 25:
                        etf_momentum[sec] = 0.5
                        continue
                    mom_30d = (closes.iloc[-1] / closes.iloc[-25] - 1) * 100
                    # Map -10%..+10% to 0..1 via clipping; neutral at 0% → 0.5
                    boost = max(0.0, min(1.0, (mom_30d + 10) / 20))
                    etf_momentum[sec] = boost
                except Exception:
                    etf_momentum[sec] = 0.5
        except Exception:
            return pd.Series([0.5] * len(sector_series), index=sector_series.index)
        return sector_series.map(lambda s: etf_momentum.get(s, 0.5)).astype(float)

    def _execute_single(self, row: pd.Series, sleeve: str = "") -> Dict:
        """Execute a single recommendation: buy + trailing stop + limit sell.

        sleeve="v2": the volatility/size sleeve (core/trading/v2_selector.py). Same order/protection
        machinery, but: atr_wide exit profile forced, legacy performance gates and heuristics (analyst
        veto, news-catalyst skip, score/RR windows) skipped, gap/slippage guard widened to the sleeve's
        next-open protocol (v2_selector.MAX_GAP_PCT).
        """
        ticker = row.get("Ticker", row.get("ticker", ""))
        score = float(row.get("FinalScore_20d", row.get("Score", 0)))
        rr = float(row.get("RewardRisk", row.get("RR", 0)))
        entry = float(row.get("Entry_Price", row.get("entry_price", 0)))
        target = float(row.get("Target_Price", row.get("target_price", 0)))
        stop = float(row.get("Stop_Loss", row.get("stop_loss", 0)))
        # Compute target exit date from HoldingDays or Target_Date
        _raw_target_date = row.get("Target_Date", row.get("target_date", ""))
        _holding_days = row.get("HoldingDays", row.get("holding_days", 0))
        if _raw_target_date and str(_raw_target_date).strip():
            target_date = str(_raw_target_date)
        elif _holding_days and int(_holding_days) > 0:
            from datetime import datetime, timedelta
            target_date = (datetime.utcnow() + timedelta(days=int(_holding_days))).strftime("%Y-%m-%d")
        else:
            target_date = ""
        # ATR-wide exit profile (canary): fixed time exit, not the scan's 20-day horizon. The
        # earnings-aware cap just below still applies on top.
        from core.trading import exit_profile as _xp
        from core.trading import v2_selector as _v2
        _exit_prof = _xp.PROFILE_ATR_WIDE if sleeve == "v2" else _xp.profile()
        if _exit_prof == _xp.PROFILE_ATR_WIDE:
            from datetime import datetime as _dtx, timedelta as _tdx
            target_date = (_dtx.utcnow() + _tdx(days=_xp.MAX_HOLD_CAL_DAYS)).strftime("%Y-%m-%d")

        # EARNINGS-AWARE TARGET DATE (added 2026-05-05).
        # Real-world failure today: ELVN bought with target_date 2026-05-20
        # but earnings 2026-05-13 — earnings block-gate (5 days) wasn't
        # triggered since 8 > 5, but we'd still hold THROUGH earnings,
        # exposing the position to overnight gap risk on a $543 trade
        # (a -10% gap = $54 loss, ~10% of the position). Solution: cap
        # target_date at earnings_date - 1 day if earnings falls within
        # the planned hold horizon. The position auto-exits day-before
        # earnings; if we want to ride through, operator can /resubmit
        # with explicit override.
        if target_date:
            try:
                from datetime import datetime as _dt, date as _date, timedelta as _td
                _t = _dt.strptime(target_date, "%Y-%m-%d").date()
                # Try yfinance for next earnings date — wrapped in same
                # ThreadPoolExecutor timeout pattern as analyst PT fetch
                # so a slow/hung yfinance doesn't block the trade.
                from concurrent.futures import ThreadPoolExecutor, TimeoutError as _ETO
                def _fetch_earn(_t=ticker):
                    import yfinance as yf
                    cal = yf.Ticker(_t).calendar or {}
                    eds = cal.get("Earnings Date") if isinstance(cal, dict) else None
                    if eds and isinstance(eds, list) and eds:
                        return eds[0]
                    return None
                try:
                    with ThreadPoolExecutor(max_workers=1) as _ex:
                        ed = _ex.submit(_fetch_earn).result(timeout=5.0)
                except _ETO:
                    ed = None
                except Exception:
                    ed = None
                if ed and isinstance(ed, _date) and ed <= _t:
                    safe_t = ed - _td(days=1)
                    today = _date.today()
                    # Only apply if the safer date is still in the future
                    # (i.e. earnings is more than 1 day away). Otherwise
                    # we'd set target_date in the past — let the buy
                    # itself be re-evaluated by the earnings_block gate.
                    if safe_t > today:
                        original_td = target_date
                        target_date = safe_t.strftime("%Y-%m-%d")
                        logger.info(
                            "Earnings-aware target_date for %s: %s → %s "
                            "(earnings on %s, exit 1 day prior)",
                            ticker, original_td, target_date, ed.isoformat(),
                        )
            except Exception as _ee:
                logger.debug("Earnings-date check failed for %s (non-fatal): %s",
                             ticker, _ee)

        # Use current price as entry estimate if Entry_Price not available
        price = entry if entry > 0 else float(row.get("Close", row.get("close", 0)))
        scan_price = price  # remember scan-time price for gap_guard/slippage compare

        # ── LIVE PRICE REFRESH ────────────────────────────────────────────
        # Scan completed 60-90 minutes ago; prices have moved. Professional
        # algo systems (AQR, Renaissance, Quantopian's `data.current()`)
        # separate signal generation (slow) from execution-time price
        # discovery (fast). We do the same: fetch the latest quote from
        # IB and use it as our entry price, then re-derive stop/target
        # PROPORTIONALLY so R:R stays as the scan intended.
        # Falls back to scan price on any quote failure.
        # 2026-09-29: prefer a REAL-TIME quote (FMP → Finnhub, age-checked) over
        # IB's 15-min-delayed feed, which priced marketable limits below the real
        # market and left PBF unfilled twice. IB delayed stays as the fallback.
        live_price = None
        try:
            from core.trading.live_quote import get_realtime_price, QuoteDisagreement
            try:
                _rt = get_realtime_price(ticker)
            except QuoteDisagreement as _qd:
                # Two fresh sources disagree — a doubtful price is worse than no
                # trade. Skip (do NOT fall back to the delayed feed here).
                logger.warning("QUOTE DISAGREEMENT — skipping: %s", _qd)
                return {"ticker": ticker, "status": "skipped",
                        "reason": f"Real-time quote sources disagree ({_qd})"}
            if _rt:
                live_price = _rt[0]
                logger.info("Real-time quote %s: $%.2f (%s)", ticker, _rt[0], _rt[1])
        except Exception as _rt_err:
            logger.warning("real-time quote lookup raised for %s: %s", ticker, _rt_err)
        if not live_price:
            try:
                live_price = self.client.get_live_price(ticker)
            except Exception as _live_err:
                logger.debug("live price fetch raised for %s: %s", ticker, _live_err)
                live_price = None
        if live_price and live_price > 0 and scan_price > 0:
            move_pct = (live_price - scan_price) / scan_price * 100

            # SLIPPAGE HARD-REJECT — refuse to trade against a price that
            # has moved too far from scan time. Beyond that we're chasing a
            # different stock than the one the scan analyzed (halt+reopen,
            # gap-up news, etc). Proportional rescaling of stop/target
            # masks the problem; backtests showed runaway losses on these
            # entries. (Audit 2026-04-30 finding #3.)
            # 2026-06-26: tightened from 5% to 3%. Slippage analysis on
            # 29 OPEN events showed 34% had >2% slippage (mean 1.79%); the
            # 5% threshold let chase-and-lose trades through. 3% catches
            # the worst 10-15% of cases while keeping legit breakout entries.
            # Env-overridable via TRADE_MAX_SLIPPAGE_PCT for flexibility.
            _max_slip = float(getattr(self.cfg, "max_slippage_pct", 3.0))
            if sleeve == "v2":
                _max_slip = max(_max_slip, _v2.MAX_GAP_PCT)   # next-open entries legitimately gap
            if abs(move_pct) > _max_slip:
                logger.warning(
                    "SLIPPAGE REJECT %s: scan $%.2f → live $%.2f (%+.2f%%, > %.1f%% threshold)",
                    ticker, scan_price, live_price, move_pct, _max_slip,
                )
                return {
                    "ticker": ticker, "status": "skipped",
                    "reason": (
                        f"Live price ${live_price:.2f} moved {move_pct:+.1f}% "
                        f"from scan ${scan_price:.2f} (> {_max_slip:.1f}% reject threshold)"
                    ),
                }

            # Re-derive stop & target using the scan's intended R:R/stop ratios
            # so the trade preserves its risk profile around the live price.
            if stop > 0:
                stop_pct = (scan_price - stop) / scan_price  # positive number
                stop = round(live_price * (1 - stop_pct), 2)
            if target > 0:
                tgt_pct = (target - scan_price) / scan_price  # positive number
                target = round(live_price * (1 + tgt_pct), 2)
            logger.info(
                "LIVE REFRESH %s: scan $%.2f → live $%.2f (%+.2f%%) — "
                "stop adjusted to $%.2f, target to $%.2f",
                ticker, scan_price, live_price, move_pct, stop, target,
            )
            price = live_price  # downstream sizing/gating uses the live price

        # Analyst target cap — compare scan's target to Wall Street consensus.
        # If analyst mean < current price, the stock is rated overvalued —
        # refuse to trade.  Otherwise, cap our target at midpoint between
        # scan-target and analyst-mean so we don't target beyond consensus.
        adjusted_target = target if sleeve == "v2" else _cap_target_with_analysts(ticker, price, target)
        if adjusted_target is None:
            return {"ticker": ticker, "status": "skipped",
                    "reason": f"Analyst mean PT below current price (overvalued)"}
        if adjusted_target < target:
            logger.info(
                "Target capped by analyst consensus for %s: "
                "scan=$%.2f → adjusted=$%.2f",
                ticker, target, adjusted_target,
            )
            target = adjusted_target

        # Extract extra context for risk checks
        sector = str(row.get("Sector", row.get("sector", "")))
        atr_pct = float(row.get("ATR_Pct", row.get("atr_pct", 0)) or 0)

        # Gap protection — skip if stock gapped unfavorably vs scan entry.
        # Tightened 2026-04-22 from ±3% to ±2%: commodity names (TDW, oil)
        # routinely gap 2-3% on macro news; previous 3% threshold missed
        # the TDW oil-crash entry that stopped out 3 days later.
        scan_close = float(row.get("Close", row.get("close", 0)) or 0)
        _gap_lim = _v2.MAX_GAP_PCT if sleeve == "v2" else 2.0
        if scan_close > 0 and price > 0:
            gap_pct = (price - scan_close) / scan_close * 100
            if gap_pct > _gap_lim:
                return {"ticker": ticker, "status": "skipped",
                        "reason": f"Gap up {gap_pct:+.1f}% vs scan (entry risk too high)"}
            if gap_pct < -_gap_lim:
                return {"ticker": ticker, "status": "skipped",
                        "reason": f"Gap down {gap_pct:+.1f}% vs scan (possible news event)"}

        # News catalyst gate — refuse to enter when the stock has had a
        # large 24h move on heavy volume. The technicals look great
        # (just rallied!) but the catalyst is already priced in — we'd
        # be the bagholder. Crude proxy: 24h price move > 8% AND volume
        # > 2× average. (Recommendation #5 from 2026-04-30 audit.)
        try:
            move_24h_pct = abs(float(row.get("Price_Change_1d_pct",
                                            row.get("Pct_Change_1d", 0)) or 0))
            vol_ratio = float(row.get("VolumeSurge",
                                       row.get("Volume_Surge", 1)) or 1)
            if sleeve != "v2" and move_24h_pct >= 8.0 and vol_ratio >= 2.0:
                logger.info(
                    "NEWS CATALYST SKIP %s: 24h move %.1f%% on %.1fx volume "
                    "— catalyst priced in",
                    ticker, move_24h_pct, vol_ratio,
                )
                return {"ticker": ticker, "status": "skipped",
                        "reason": (
                            f"News catalyst already priced in: "
                            f"24h move {move_24h_pct:.1f}% on {vol_ratio:.1f}x volume"
                        )}
        except Exception:
            pass

        # Risk check — now validates target/stop sanity too.
        # Pass market_regime so the score floor adjusts to the regime
        # (matches scoring_config.REGIME_MIN_SCORE + 5 buffer) instead of
        # using the static 73 that blocked all SIDEWAYS-day trades.
        _row_regime = str(row.get("Market_Regime", "") or "").upper()
        _row_ml = float(row.get("ML_20d_Prob", row.get("ml_prob", 0)) or 0)
        _row_sq = str(row.get("SignalQuality", row.get("Confidence_Level", "")))
        _row_rel = float(row.get("Reliability_Score", row.get("Reliability", 100)) or 100)
        # 2026-07-08 BUG FIX: extract fund/tech/volume from row so gates can
        # see them. Previously these were dropped between row and gate call,
        # letting fund<40 picks (like ARCB fund=36) buy without rejection.
        _row_fund = float(row.get("Fundamental_Score", row.get("fundamental_score", -1)) or -1)
        _row_tech = float(row.get("TechScore_20d", row.get("Tech_Score", -1)) or -1)
        _row_vs = float(row.get("Volume_Surge", row.get("volume_surge", -1)) or -1)
        allowed, reason = self.risk.can_open_position(
            ticker, price, score, rr, sector=sector, atr_pct=atr_pct,
            stop_loss=stop, target_price=target, market_regime=_row_regime,
            ml_prob=_row_ml,
            signal_quality=_row_sq, reliability_score=_row_rel,
            fundamental_score=_row_fund, tech_score=_row_tech, volume_surge=_row_vs,
            sleeve=sleeve,
        )
        if not allowed:
            logger.info("SKIP %s: %s", ticker, reason)
            return {"ticker": ticker, "status": "skipped", "reason": reason}

        # Calculate quantity — cash + volatility + ML + throttle aware sizing.
        # Conviction (score+RR), ML probability, and the rolling-window
        # performance throttle all flow through here.
        cash = self.client.get_cash_balance()
        available_cash = max(0, cash - self.cfg.cash_reserve)
        qty = self.risk.calculate_qty(
            price, cash_available=available_cash, atr_pct=atr_pct,
            score=score, rr=rr, ml_prob=_row_ml,
            throttle_mult=getattr(self.risk, "_last_throttle_mult", 1.0),
        )
        if qty <= 0:
            return {"ticker": ticker, "status": "skipped",
                    "reason": f"Can't afford {ticker} @ ${price:.2f} (cash=${cash:.0f})"}

        # Reduce position size in cautious regimes (DISTRIBUTION)
        regime = str(row.get("Market_Regime", "")).upper()
        if regime in self.cfg.reduce_regimes_list:
            qty = max(1, qty // 2)
            logger.info("REGIME CAUTION: %s — reducing %s qty to %d", regime, ticker, qty)

        from core.trading.policy import notional_floor_reason
        _floor_reason = notional_floor_reason(qty, price, float(getattr(self.cfg, "min_position_notional_usd", 0.0) or 0.0))
        if _floor_reason:
            logger.info("SKIP %s: %s", ticker, _floor_reason)
            return {"ticker": ticker, "status": "skipped", "reason": _floor_reason}

        logger.info("EXECUTING: BUY %d x %s @ ~$%.2f (score=%.1f, RR=%.2f)",
                     qty, ticker, price, score, rr)

        # Calculate trailing stop % — volatility-adaptive AND regime-adaptive.
        # Blend 3 sources, then scale the result by a regime multiplier so
        # trends get wider trails (let winners run) while choppy / declining
        # regimes get tighter trails (cut faster). (Recommendation #4 from
        # 2026-04-30 audit.)
        #
        # Sources:
        #   1. Scan's stop loss → (price - stop) / price
        #   2. ATR-based (1.5 × ATR%) → dynamic per-stock volatility match
        #   3. Fallback: config default
        # Regime multiplier:
        #   TREND_UP / MODERATE_UP: 1.20 (wider — let winners run)
        #   SIDEWAYS / NEUTRAL:     1.00 (baseline)
        #   DISTRIBUTION:           0.85 (tighter — sellers active)
        #   CORRECTION / PANIC:     0.70 (much tighter — preserve capital)
        _trail_candidates = []
        if stop > 0 and price > 0:
            _trail_candidates.append(round((price - stop) / price * 100, 1))
        if atr_pct > 0:
            # 1.5x ATR gives stop that's wide enough to avoid noise, tight enough to protect
            _trail_candidates.append(round(atr_pct * 1.5, 1))
        if _trail_candidates:
            base_trail_pct = sum(_trail_candidates) / len(_trail_candidates)
        else:
            base_trail_pct = self.cfg.trailing_stop_pct

        # Regime adjustment
        # 2026-05-15 PARITY FIX: STRONG_UPTREND and UPTREND were missing
        # from the bullish list, defaulting to 1.0 instead of 1.20. ILMN
        # (bought today in STRONG_UPTREND) got a tighter trail (4.0%
        # instead of 4.8%) — exactly the trail-too-tight whipsaw setup.
        # policy.py already had these regimes in its bullish list at
        # line 537 — this brings order_manager into parity.
        regime_mult = 1.0
        _row_regime = str(row.get("Market_Regime", "") or "").upper()
        if _row_regime in ("TREND_UP", "MODERATE_UP", "BULLISH",
                           "STRONG_UPTREND", "UPTREND"):
            regime_mult = 1.20
        elif _row_regime in ("DISTRIBUTION",):
            regime_mult = 0.85
        elif _row_regime in ("CORRECTION", "BEARISH", "PANIC"):
            regime_mult = 0.70
        # SIDEWAYS / NEUTRAL / unknown → 1.0 baseline

        trail_pct = base_trail_pct * regime_mult
        # Floor/cap for safety. Floor is configurable via
        # TRADE_MIN_INITIAL_TRAIL_PCT (default 4.0) — protects against
        # day-1 noise stopouts on a 20-day swing thesis. The ratchet in
        # monitor_positions can still tighten BELOW this floor later
        # (tier 1=4%, tier 2=3%, tier 3=2%) once peak gains earn that
        # protection. Cap stays at 9% — even in raging bull, $300
        # positions don't need 12% trails ($36 of paper loss).
        # 2026-05-29: REGIME-AWARE floor. The wide 5.5% floor is for normal/
        # bull markets (let winners run — validated by backtest). But in a
        # CORRECTION/PANIC the regime_mult ×0.70 is meant to TIGHTEN the stop
        # to preserve capital — and a flat 5.5% floor would override that,
        # holding a too-wide stop in a falling market. So defensive regimes
        # get a lower floor (default 3.0%), letting the regime tightening
        # actually work. This keeps the system "wide in good markets, tight
        # in bad" — the whole point of regime-awareness.
        _defensive = _row_regime in ("CORRECTION", "BEARISH", "PANIC", "DISTRIBUTION")
        initial_floor = float(getattr(self.cfg,
            "min_initial_trail_pct_defensive" if _defensive else "min_initial_trail_pct",
            3.0 if _defensive else 5.5))
        # ATR-based floor (added 2026-05-15) — prevents trail tighter than
        # the stock's normal daily volatility. Without this, ILMN (ATR 4.49%)
        # could get a 4.0% trail = guaranteed whipsaw on a single 1σ day.
        atr_floor_mult = float(getattr(self.cfg, "initial_trail_atr_floor_mult", 0.0))
        atr_floor = atr_pct * atr_floor_mult if (atr_pct > 0 and atr_floor_mult > 0) else 0
        effective_floor = max(initial_floor, atr_floor)
        trail_pct = max(effective_floor, min(trail_pct, 9.0))
        logger.info(
            "  Trail %.1f%% (base %.1f%% × regime %.2f, ATR %.1f%%, scan stop %.1f%%, "
            "atr_floor %.1f%%, regime=%s)",
            trail_pct, base_trail_pct, regime_mult,
            atr_pct if atr_pct > 0 else 0,
            (price - stop) / price * 100 if stop > 0 else 0,
            atr_floor,
            _row_regime or "default",
        )

        # ── ATR-wide exit profile (canary, 2026-09-29; default OFF via TRADE_EXIT_PROFILE) ──
        # Overrides the legacy trail (which is pinned at 9% and whose ATR term was inert: the scan's
        # ATR_Pct is a FRACTION but was multiplied as if percent). Wide, ATR-scaled trail + risk-based
        # size + no LMT cap on winners. See core/trading/exit_profile.py for the evidence.
        if _exit_prof == _xp.PROFILE_ATR_WIDE:
            trail_pct = _xp.wide_trail_pct(atr_pct)
            try:
                _netliq = float(self.client.get_net_liquidation() or 0)
            except Exception:
                _netliq = 0.0
            if _netliq <= 0:
                return {"ticker": ticker, "status": "skipped",
                        "reason": "atr_wide profile: NetLiq unavailable — cannot size by risk"}
            _q2 = _xp.risk_capped_qty(price, trail_pct, _netliq, qty)
            if _q2 <= 0:
                return {"ticker": ticker, "status": "skipped",
                        "reason": (f"atr_wide profile: trail {trail_pct:.1f}% on {ticker} @ ${price:.2f} "
                                   f"exceeds the {_xp.RISK_PCT_NETLIQ:.0f}% NetLiq risk cap")}
            if _q2 != qty:
                logger.info("  atr_wide risk cap: qty %d -> %d (trail %.1f%%, NetLiq $%.0f)", qty, _q2, trail_pct, _netliq)
                qty = _q2
            target = round(price * 1.6, 2)   # effectively no upside cap; trail + time exit manage the trade
            logger.info("  ATR-WIDE exit: trail %.1f%% (ATR %.1f%%), time exit %s", trail_pct,
                        _xp.atr_percent(atr_pct), target_date)

        # ── Aggregate legacy risk budget (2026-12-01; TRADE_LEGACY_RISK_BUDGET_PCT, 0 = off) ──
        try:
            from core.trading import risk_budget as _rb
            if _rb.budget_pct() > 0:
                try:
                    _nl_b = float(self.client.get_net_liquidation() or 0)
                except Exception:
                    _nl_b = 0.0
                _q3, _rem, _why = _rb.capped_qty(price, trail_pct, _nl_b, self.tracker.get_open_positions_strict(), qty)
                if _q3 != qty:
                    if _q3 <= 0:
                        logger.info("SKIP %s: %s", ticker, _why)
                        return {"ticker": ticker, "status": "skipped", "reason": _why}
                    from core.trading.policy import notional_floor_reason as _nfr
                    _fr = _nfr(_q3, price, float(getattr(self.cfg, "min_position_notional_usd", 0.0) or 0.0))
                    if _fr:
                        logger.info("SKIP %s: %s (after %s)", ticker, _fr, _why)
                        return {"ticker": ticker, "status": "skipped", "reason": f"{_fr}; {_why}"}
                    logger.info("  legacy risk budget: qty %d -> %d (%s)", qty, _q3, _why)
                    qty = _q3
        except Exception as _rb_exc:  # the budget is a limiter, never a reason to crash a buy path
            logger.warning("risk budget check failed (%s) — continuing without it", _rb_exc)

        # Execute as OCA bracket: buy + trailing stop + limit sell (linked).
        # 2026-05-29: pass a marketable LIMIT price = reference price ×
        # (1 + buffer). `price` here is the live-refreshed quote (or scan
        # fallback). The limit caps entry slippage; if the stock has run
        # above it the order won't fill and _execute_single skips the trade
        # — exactly what we want for the ANDG/SOLS illiquid-chase case that
        # cost 5-6% slippage. buffer is configurable (default 0.3%).
        _buf = float(getattr(self.cfg, "entry_limit_buffer_pct", 0.3)) / 100.0
        _use_limit = bool(getattr(self.cfg, "entry_use_limit", True))
        _limit_price = round(price * (1.0 + _buf), 2) if (_use_limit and price > 0) else 0.0
        if _limit_price > 0:
            logger.info(
                "  Entry as marketable LIMIT $%.2f (ref $%.2f + %.2f%% buffer)",
                _limit_price, price, _buf * 100,
            )
        bracket = self.client.buy_with_bracket(
            ticker=ticker,
            qty=qty,
            trail_pct=trail_pct,
            target_price=target,
            limit_price=_limit_price,
        )

        buy_result = bracket["buy"]

        # BUG FIX 2026-07-17: DRY_RUN was still writing to tracker + firing
        # notify_buy, leaving a phantom position that fooled the pipeline
        # into thinking a slot was used. Incident: manual DRY_RUN verify
        # added MRX to tracker with order_ids={buy:0, trail:0, limit:0},
        # blocking a real slot until manual tracker reset.
        # Under DRY_RUN, exit early — no tracker write, no user-facing
        # BUY alert (the [DRY] tag added elsewhere covers verify visibility).
        if getattr(self.cfg, "dry_run", False) or buy_result.status == "DRY_RUN":
            _sim_fill = buy_result.filled_price if buy_result.filled_price else price
            logger.info(
                "[DRY_RUN] would BUY %d x %s @ ~$%.2f — no tracker write, no notify",
                qty, ticker, _sim_fill,
            )
            return {"ticker": ticker, "status": "dry_run",
                    "entry_price": _sim_fill, "quantity": qty}

        if buy_result.status in ("Error",):
            # Buy didn't fill (status="Error" from bracket_order's hard-reject
            # path means: timeout, rejection, or zero-quantity fill). Skip
            # add_position so we don't create a phantom OPEN entry that
            # later gets reconciled with a fake P&L.
            logger.warning(
                "Buy unfilled for %s — skipping tracker write: %s",
                ticker, buy_result.error,
            )
            try:
                # 2026-09-29: the old text always guessed "cash<$2k rule / buying power /
                # account restriction", even for the ordinary no-chase case (limit
                # cancelled because the price ran away) — misleading. State the recorded
                # facts and only name a restriction when IB actually said so.
                _err = str(buy_result.error or "")
                if "status=Cancelled" in _err and "filled_qty=0" in _err:
                    _why = ("Limit order cancelled unfilled (price moved above the "
                            "entry limit — no-chase). This is normal, not an account problem.")
                elif "cancel NOT confirmed" in _err or "cancel_unconfirmed" in _err:
                    _why = "Cancel not confirmed by IB — verify positions/orders manually."
                else:
                    _why = "Check the IB log line above (rejection code) for the cause."
                notify.notify_error(
                    "Buy unfilled",
                    f"⚠️ {ticker} ${price:.2f} buy did not fill: {_err}. "
                    f"No position recorded; no protective orders placed (correct for a zero fill). "
                    f"{_why}"
                )
            except Exception:
                pass
            return {"ticker": ticker, "status": "error",
                    "error": buy_result.error}

        # Use the ACTUAL filled quantity (in case of partial fill — bracket_order
        # already truncated the protective qty to match).
        actual_qty = buy_result.quantity or qty
        if actual_qty != qty:
            logger.warning(
                "%s partial fill: ordered %d, filled %d — recording %d in tracker",
                ticker, qty, actual_qty, actual_qty,
            )
        qty = actual_qty

        filled_price = buy_result.filled_price or price
        if filled_price <= 0:
            # Defensive — shouldn't happen given the bracket_order hard-reject,
            # but if it slips through, refusing to record is safer than recording
            # a $0 cost basis that breaks all P&L math downstream.
            logger.error(
                "%s: filled_price <= 0 (%.2f) despite Filled status — refusing add_position",
                ticker, filled_price,
            )
            return {"ticker": ticker, "status": "error",
                    "error": "zero filled_price"}

        # Slippage — actual vs scan-expected price. A consistent positive
        # slippage across many trades means we're getting worse fills than
        # the scan suggested; useful signal for tuning order type (MKT vs LMT)
        # or pre-trade gap protection.
        if filled_price > 0 and price > 0:
            slip_abs = filled_price - price
            slip_pct = slip_abs / price * 100
            if abs(slip_pct) >= 0.10:  # log only meaningful slippage (≥10bps)
                direction = "worse" if slip_abs > 0 else "better"
                logger.info(
                    "SLIPPAGE %s: expected $%.2f, filled $%.2f "
                    "(${%+.3f}, %+.2f%%, %s than expected)",
                    ticker, price, filled_price, slip_abs, slip_pct, direction,
                )
                # Notify only on ADVERSE slippage >50bps. Favorable slippage
                # (we got a BETTER price than expected) doesn't need a scary
                # "📉 ALERT" — the log line is sufficient. Fix 2026-07-23.
                if slip_abs > 0 and slip_pct >= 0.50:
                    try:
                        notify._send(
                            f"📉 <b>Slippage warning {ticker}</b>\n"
                            f"Expected: ${price:.2f}\n"
                            f"Filled: ${filled_price:.2f} "
                            f"({slip_pct:+.2f}%, worse than expected)"
                        )
                    except Exception:
                        pass

        # Validate protective orders — if rejected (margin etc), retry after fill
        trail_ok = bracket["trailing_stop"].status not in ("Error", "Cancelled", "Inactive")
        limit_ok = bracket["limit_sell"].status not in ("Error", "Cancelled", "Inactive")

        if not trail_ok or not limit_ok:
            logger.warning("Protective orders rejected for %s (trail=%s, limit=%s) — "
                           "will retry via monitor after fill",
                           ticker, bracket["trailing_stop"].status,
                           bracket["limit_sell"].status)
            # sub-$2k tier reliably rejects the LMT sell leg — that's the
            # KNOWN behavior handled by the monitor (TRAIL-only fallback).
            # Downgrade "Error: Protection REJECTED" (scary) to informational
            # for the known-good path where TRAIL is still active. If BOTH
            # legs are inactive → keep the scary Error alert.
            _trail_active = bracket["trailing_stop"].status not in ("Error", "Cancelled", "Inactive")
            if _trail_active:
                # KNOWN sub-$2k pattern — TRAIL will resubmit, LMT is optional
                try:
                    notify._send(
                        f"ℹ️ <b>{ticker}: TRAIL-only mode</b>\n"
                        f"LMT sell rejected (sub-$2k tier). "
                        f"TRAIL active in OCA — monitor will finalize."
                    )
                except Exception:
                    pass
            else:
                notify.notify_error("Protection",
                    f"⚠️ {ticker}: Both protective legs REJECTED! "
                    f"Trail: {bracket['trailing_stop'].status}, "
                    f"Limit: {bracket['limit_sell'].status}. "
                    f"Monitor will auto-resubmit after fill.")

        order_ids = {
            "buy": buy_result.order_id,
            "trailing_stop": bracket["trailing_stop"].order_id,
            "limit_sell": bracket["limit_sell"].order_id,
            "oca_group": bracket.get("oca_group", ""),
        }

        # Step 4: Track position FIRST — before any user-facing notification.
        # Audit finding: previously notify_buy was sent BEFORE add_position.
        # If the tracker write failed, the user got "✅ BUY filled @ $X" in
        # Telegram with NO matching audit row — easy to miss the followup
        # error message and end up with a tracker/IB mismatch.
        # New ordering:
        #   1. add_position (tracker write)
        #   2. notify_buy (only on success — the message is ALWAYS backed
        #      by an audit row)
        #   3. on tracker failure: send a CRITICAL error notification
        #      instead of the routine BUY notification.
        # The position is still protected in IBKR by OCA either way; this
        # change only affects the Telegram message ordering/accuracy.
        ml_prob = float(row.get("ML_20d_Prob", row.get("ml_prob", 0)) or 0)
        _tracker_ok = False
        try:
            self.tracker.add_position(
                ticker=ticker,
                quantity=qty,
                entry_price=filled_price,
                stop_loss=stop,
                target_price=target,
                target_date=target_date if target_date else None,
                trailing_stop_pct=trail_pct,
                score=score,
                order_ids=order_ids,
                scan_price=scan_price,
                exit_profile=(_exit_prof if _exit_prof == _xp.PROFILE_ATR_WIDE else None),
                ref_price=(live_price if live_price else None),
                sleeve=(sleeve or None),
            )
            if sleeve == "v2":
                try:
                    _v2.record_entry(ticker, qty, filled_price)
                except Exception as _re:
                    logger.warning("v2 sleeve entry bookkeeping failed for %s: %s", ticker, _re)
            _tracker_ok = True
        except Exception as _tracker_err:
            logger.error(
                "CRITICAL: position tracker add failed for %s after buy filled: %s",
                ticker, _tracker_err,
            )
            try:
                notify.notify_error(
                    "TRACKER WRITE FAILED",
                    f"🚨 {ticker} BOUGHT {qty}@${filled_price:.2f} "
                    f"(OCA {order_ids.get('oca_group','?')}) but position "
                    f"could NOT be written to tracker: {_tracker_err}\n\n"
                    f"Monitor is BLIND to this position. "
                    f"Manually add to data/trades/open_positions.json ASAP."
                )
            except Exception:
                pass
            # Don't re-raise — the position is protected in IBKR by OCA,
            # and the user has been alerted. Continue returning success
            # so the caller sees the buy went through.

        # Step 5: Send the BUY notification — only after the audit row is
        # safely on disk. If the tracker write failed above, the user
        # already got a more important CRITICAL alert; don't pile on a
        # second routine notification that suggests everything's fine.
        if _tracker_ok:
            # Enhanced attribution — pull optional fields from the row
            _fund = float(row.get("Fundamental_Score", row.get("fundamental_score", 0)) or 0)
            _tech = float(row.get("TechScore_20d", row.get("Tech_Score", 0)) or 0)
            _vs = float(row.get("Volume_Surge", row.get("volume_surge", 0)) or 0)
            _regime = str(row.get("Market_Regime", "") or "")
            notify.notify_buy(
                ticker, qty, filled_price, stop, target, score,
                trail_pct=trail_pct, rr=(0.0 if sleeve == "v2" else rr), target_date=target_date,
                ml_prob=ml_prob, fund_score=_fund, tech_score=_tech,
                volume_surge=_vs, sector=sector, regime=_regime,
                prefix=("V2-SLEEVE BUY (vol+size tilt)" if sleeve == "v2" else "BUY"),
            )
        # Store extra data (sector, ml_prob) for monitor's exit logic
        try:
            _all = self.tracker.get_open_positions()
            for _p in _all:
                if _p["ticker"] == ticker:
                    _p["sector"] = sector
                    _p["entry_ml_prob"] = ml_prob
                    _p["entry_atr_pct"] = atr_pct
                    break
            self.tracker.merge_save(_all)
        except Exception:
            pass

        return {
            "ticker": ticker,
            "status": "success",
            "quantity": qty,
            "entry_price": filled_price,
            "target_price": target,
            "stop_loss": stop,
            "trailing_stop_pct": trail_pct,
            "order_ids": order_ids,
        }

    @staticmethod
    def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        """Find first matching column name."""
        for c in candidates:
            if c in df.columns:
                return c
        return None

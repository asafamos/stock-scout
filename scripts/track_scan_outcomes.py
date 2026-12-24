"""Scan Outcome Tracker — feedback loop for ML improvement.

For every scan snapshot, records the tickers we recommended + their scan-time
prices. Then, 20 trading days later, it looks up the actual outcome
(max/min/close) and writes (scan_row, actual_return, hit_target?, hit_stop?)
to `data/outcomes/scan_outcomes.jsonl` — append-only.

This labeled dataset is the TRUTH the model should be learning from. Much
more valuable than synthetic backtest labels because:
  - It reflects ACTUAL market conditions during your operating period.
  - It captures scan→execution latency effects.
  - Bad signals we didn't trade are still labeled (full coverage).

Usage:
  # Record today's scan (run after every scan):
  python -m scripts.track_scan_outcomes --record

  # Resolve mature outcomes (run nightly — looks for ≥20-trading-day-old):
  python -m scripts.track_scan_outcomes --resolve

Schedule (VPS cron or systemd timer):
  # After scan: piggyback on the scan workflow
  # Resolve nightly: 02:00 UTC

The resulting JSONL is the feed for the next retraining cycle.
"""

from __future__ import annotations

import argparse
import os
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
OUTCOMES_DIR = ROOT / "data" / "outcomes"
PENDING_PATH = OUTCOMES_DIR / "pending_scans.jsonl"    # scan snapshot awaiting outcome
RESOLVED_PATH = OUTCOMES_DIR / "scan_outcomes.jsonl"    # resolved outcomes (training data)
SCAN_PARQUET = ROOT / "data" / "scans" / "latest_scan.parquet"
SCAN_JSON = ROOT / "data" / "scans" / "latest_scan.json"
STALL_ALERT_DAYS = 5  # longer than a holiday weekend


def _ensure_dirs():
    OUTCOMES_DIR.mkdir(parents=True, exist_ok=True)
    for p in (PENDING_PATH, RESOLVED_PATH):
        if not p.exists():
            p.touch()


def _read_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    out = []
    corrupt = 0
    for line_num, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception as e:
            # 2026-09-28 fix: was silent `continue` — corrupt rows lost with
            # no counter, silently degrading ML training data. Now log first 3
            # per read + summary count so degradation surfaces.
            corrupt += 1
            if corrupt <= 3:
                logger.warning("JSONL row %d in %s corrupt (%s): skipping", line_num, path.name, e)
    if corrupt > 3:
        logger.warning("_read_jsonl: %d additional corrupt rows in %s (total corrupt=%d, kept=%d)",
                       corrupt - 3, path.name, corrupt, len(out))
    return out


def _append_jsonl(path: Path, records: List[Dict]):
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")


def _capture_market_context() -> Dict:
    """Snapshot market state at scan time — CRITICAL for regime-aware learning.

    Without this, we can't later segment outcomes by regime (which is the
    whole point of phase 3c multi-regime model). Capture once per scan and
    attach to every candidate from that scan.
    """
    ctx = {
        "spy_close": None,
        "spy_sma50_pct": None,   # SPY / SMA50 - 1, positive = above
        "spy_sma200_pct": None,
        "spy_ret_5d": None,
        "spy_ret_20d": None,
        "vix_proxy": None,       # SPY 20-day realized vol × √252
        "market_regime": None,
    }
    try:
        import yfinance as yf
        import numpy as np
        hist = yf.Ticker("SPY").history(period="250d", interval="1d")
        if hist is None or len(hist) < 200:
            return ctx
        closes = hist["Close"].dropna()
        if len(closes) < 200:
            return ctx
        spy = float(closes.iloc[-1])
        sma50 = float(closes.iloc[-50:].mean())
        sma200 = float(closes.iloc[-200:].mean())
        ret_5d = float(closes.iloc[-1] / closes.iloc[-6] - 1) if len(closes) >= 6 else 0
        ret_20d = float(closes.iloc[-1] / closes.iloc[-21] - 1) if len(closes) >= 21 else 0
        # 20-day realized vol annualized — VIX proxy
        returns = closes.pct_change().dropna()
        vix_proxy = float(returns.iloc[-20:].std() * (252 ** 0.5) * 100) if len(returns) >= 20 else None

        ctx["spy_close"] = round(spy, 2)
        ctx["spy_sma50_pct"] = round((spy / sma50 - 1) * 100, 2)
        ctx["spy_sma200_pct"] = round((spy / sma200 - 1) * 100, 2)
        ctx["spy_ret_5d"] = round(ret_5d * 100, 2)
        ctx["spy_ret_20d"] = round(ret_20d * 100, 2)
        ctx["vix_proxy"] = round(vix_proxy, 2) if vix_proxy else None

        # Regime classification (same logic used in scan pipeline)
        if spy > sma50 > sma200 and ret_20d > 0.02:
            ctx["market_regime"] = "STRONG_UPTREND"
        elif spy > sma200 and ret_20d > 0:
            ctx["market_regime"] = "UPTREND"
        elif abs(ret_20d) < 0.02 and abs(spy / sma50 - 1) < 0.03:
            ctx["market_regime"] = "RANGING"
        elif spy < sma200 and ret_20d < -0.03:
            ctx["market_regime"] = "DOWNTREND"
        elif ret_5d < -0.05:
            ctx["market_regime"] = "PANIC"
        else:
            ctx["market_regime"] = "NEUTRAL"
    except Exception as e:
        logger.warning("Market context capture failed: %s", e)
    return ctx


def _load_scan() -> List[Dict]:
    """Load the latest scan. ALWAYS prefer parquet when it exists — the
    JSON file is metadata-only after the GH Actions save_scan rewrite,
    and after `git checkout` both files share identical mtimes so the
    old `>` mtime comparison was an arbitrary tiebreak that frequently
    picked the wrong (metadata-only) file. (Audit finding #4.)
    """
    import pandas as pd
    if SCAN_PARQUET.exists():
        df = pd.read_parquet(SCAN_PARQUET)
    elif SCAN_JSON.exists():
        df = pd.read_json(SCAN_JSON)
    else:
        return []
    # Normalize — keep top-50 candidates by score (not just the top-3 bought)
    score_col = next(
        (c for c in ["FinalScore_20d", "Score", "final_score"] if c in df.columns),
        None,
    )
    if score_col is None:
        logger.warning("No score column found in scan")
        return []
    df = df.nlargest(50, score_col).reset_index(drop=True)
    return df.to_dict(orient="records")


def record_today():
    """Append today's top-50 scan candidates to the pending queue.

    Each record includes a snapshot of MARKET CONTEXT at scan time
    (SPY levels, regime, VIX proxy) — this is what makes the dataset
    useful for regime-aware learning later.
    """
    _ensure_dirs()
    rows = _load_scan()
    if not rows:
        logger.warning("No scan rows loaded — nothing to record")
        return 0
    today = date.today().isoformat()

    # Capture market context ONCE per record-run (cheap for the 50 tickers to share)
    ctx = _capture_market_context()

    # REGIME SSOT (fix 2026-08-28): the recorder was independently classifying
    # regime via its own SPY analysis, using a DIFFERENT taxonomy (STRONG_UPTREND,
    # UPTREND, RANGING, DOWNTREND, PANIC, NEUTRAL) than what the trader/scan
    # pipeline uses (SIDEWAYS, MODERATE_UP, TREND_UP, BULLISH, DISTRIBUTION,
    # CORRECTION, BEARISH, PANIC). Result: every scan_outcomes.jsonl record was
    # tagged with a label that didn't match what order_manager actually saw at
    # trade time — corrupting every regime-conditioned backtest we ran.
    # Fix: read the scan pipeline's regime directly from the scan rows (same
    # column order_manager reads), overriding the recorder's independent guess.
    # Keep the recorder's SPY levels (spy_close, spy_sma50_pct, etc) — those are
    # still useful numeric context, just not the regime label.
    _scan_regime = None
    for _regime_key in ("Market_Regime", "market_regime", "Regime"):
        for _row in rows:
            _v = _row.get(_regime_key)
            if _v:
                _scan_regime = str(_v).strip().upper()
                break
        if _scan_regime:
            break
    if _scan_regime:
        ctx["market_regime"] = _scan_regime
        ctx["market_regime_source"] = "scan_pipeline_ssot"
    else:
        ctx["market_regime_source"] = "recorder_fallback"

    logger.info(
        "Market context: regime=%s (source=%s) spy=%s sma50_gap=%s%% sma200_gap=%s%% vix=%s",
        ctx.get("market_regime"), ctx.get("market_regime_source"),
        ctx.get("spy_close"),
        ctx.get("spy_sma50_pct"), ctx.get("spy_sma200_pct"),
        ctx.get("vix_proxy"),
    )

    # Dedupe: don't record the same (date, ticker) twice
    existing = _read_jsonl(PENDING_PATH)
    existing_keys = {
        (r.get("scan_date"), r.get("ticker"))
        for r in existing if not r.get("resolved")
    }

    # Analyst PT fetch — cheap, cached in order_manager. Only for top-30 by
    # score so we don't blow yfinance rate limits. This CLOSES the historical
    # data gap: analyst PT was ONLY fetched at trade time and never saved,
    # so we couldn't backtest whether TRADE_ANALYST_VETO_OVERVALUED helps.
    # (Task #132 — 2026-07-21.)
    try:
        from core.trading.order_manager import _fetch_analyst_target
        _analyst_fetcher = _fetch_analyst_target
    except Exception as _e:
        logger.warning("Analyst PT fetcher unavailable: %s", _e)
        _analyst_fetcher = None

    # Rank rows by score to identify the top-30 (most likely to actually trade)
    def _sc(r):
        return float(r.get("FinalScore_20d", r.get("Score", 0)) or 0)
    ranked = sorted(rows, key=_sc, reverse=True)
    top_tickers = {(r.get("Ticker") or r.get("ticker") or "") for r in ranked[:30]}

    new_records = []
    for row in rows:
        ticker = row.get("Ticker") or row.get("ticker") or ""
        if not ticker or (today, ticker) in existing_keys:
            continue
        entry_price = float(row.get("Entry_Price", row.get("Close", 0)) or 0)

        # Fetch analyst PT for top-30 only (cost control). Returns (0,0,0)
        # if unavailable/timeout — recorded honestly rather than skipped.
        # 0.5s inter-request sleep because yfinance rate-limits after ~7
        # rapid .info calls (observed 2026-07-21: 6/13 top tickers came back
        # with n=0 without throttling).
        analyst_mean = analyst_high = 0.0
        n_analysts = 0
        analyst_veto = ""
        if _analyst_fetcher and ticker in top_tickers:
            try:
                import time as _t
                analyst_mean, analyst_high, n_analysts = _analyst_fetcher(ticker)
                _t.sleep(0.5)  # crude but effective yfinance-friendly cadence
                if n_analysts >= 3 and analyst_mean > 0 and entry_price > 0:
                    if analyst_mean < entry_price:
                        analyst_veto = "veto"
                    elif analyst_mean < entry_price * 1.06:
                        analyst_veto = "soft_cap"
                    else:
                        analyst_veto = "pass"
            except Exception as _e:
                logger.debug("Analyst PT fetch failed for %s: %s", ticker, _e)

        rec = {
            "scan_date": today,
            "ticker": ticker,
            "entry_price": entry_price,
            "stop_loss": float(row.get("Stop_Loss", row.get("stop_loss", 0)) or 0),
            "target_price": float(row.get("Target_Price", row.get("target_price", 0)) or 0),
            "score": float(row.get("FinalScore_20d", row.get("Score", 0)) or 0),
            "rr": float(row.get("RewardRisk", row.get("RR", 0)) or 0),
            "ml_prob": float(row.get("ML_20d_Prob", row.get("ML_Probability", 0)) or 0),
            "sector": row.get("Sector") or row.get("sector") or "",
            "atr_pct": float(row.get("ATR_Pct", row.get("atr_pct", 0)) or 0),
            "holding_days": int(row.get("HoldingDays", row.get("holding_days", 20)) or 20),
            # Additional scan-time features (when present) — enables richer learning
            "technical_score": float(row.get("TechScore_20d", row.get("TechScore", 0)) or 0),
            "fundamental_score": float(row.get("Fundamental_Score", 0) or 0),
            "reliability": float(row.get("Reliability_Score", 0) or 0),
            "volume_surge": float(row.get("VolumeSurge", row.get("Volume_Surge", 0)) or 0),
            "rsi": float(row.get("RSI", 0) or 0),
            # Analyst PT snapshot (NEW 2026-07-21 — closes data gap for backtest)
            "analyst_mean_pt": round(analyst_mean, 2),
            "analyst_high_pt": round(analyst_high, 2),
            "n_analysts": n_analysts,
            "analyst_pt_gap_pct": round((analyst_mean / entry_price - 1) * 100, 2) if (analyst_mean > 0 and entry_price > 0) else 0.0,
            "analyst_veto_status": analyst_veto,
            "recorded_at": datetime.utcnow().isoformat(),
            "resolved": False,
        }
        # Attach market context
        rec.update({f"mkt_{k}": v for k, v in ctx.items()})
        new_records.append(rec)

    _append_jsonl(PENDING_PATH, new_records)
    logger.info("Recorded %d new scan candidates for %s (regime: %s)",
                len(new_records), today, ctx.get("market_regime"))
    return len(new_records)


RESOLVER_VERSION = 2
# Round-trip trading cost assumed when reporting net returns (slippage + commissions), in %.
# Measured live slippage was ~1.8% mean before the real-time-quote fix; 0.5% is a deliberately
# modest post-fix estimate. Gross fields are kept untouched.
MODEL_COST_PCT = float(os.getenv("TRADE_MODEL_COST_PCT", "0.5"))


def _fetch_hist(ticker: str, start: date, end: date):
    """Daily bars on the CURRENT share basis, dividends NOT folded into prices."""
    import yfinance as yf
    return yf.Ticker(ticker).history(
        start=start.isoformat(), end=end.isoformat(), interval="1d",
        auto_adjust=False, actions=True,
    )


def _bars_after(hist, scan_date: date):
    """Bars strictly after `scan_date` (index may be tz-aware)."""
    import pandas as pd
    idx = hist.index
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    return hist[idx.normalize() > pd.Timestamp(scan_date)]


def _resolve_one(rec: Dict, hist=None) -> Dict:
    """Look up actual outcome for a pending scan record using yfinance.

    Success criteria:
      hit_target = high >= target_price within holding_days
      hit_stop   = low  <= stop_loss within holding_days
      (if both, whichever triggered first wins — approximated via day-level OHLC)

    2026-09-29 (measurement audit), resolver v2:
      * needs the FULL `holding_days` trading bars. v1 resolved at 20 CALENDAR days and
        silently used the ~14 bars that existed, labelling them "20d" outcomes;
      * yfinance history is on today's share basis, the recorded entry/stop/target are on the
        scan-day basis -> a split in the window (APH 2:1) fabricated a -50% "return". Levels
        are now rescaled by the splits that happened after the scan date;
      * dividends are no longer folded into prices (auto_adjust=False);
      * adds net_* fields (gross minus MODEL_COST_PCT) so cost is explicit, not implied.

    Adds fields: max_return_pct, min_return_pct, final_return_pct,
                 hit_target, hit_stop, resolved=True, resolved_at
    """
    ticker = rec["ticker"]
    scan_date = datetime.fromisoformat(rec["scan_date"]).date()
    holding_days = int(rec.get("holding_days", 20))
    try:
        entry = float(rec["entry_price"])
    except (KeyError, TypeError, ValueError):
        return {**rec, "resolved": False, "resolve_error": "no_entry_price"}
    # legacy rows may lack target/stop: 0 disables that leg (hit_target/hit_stop stay False)
    target = float(rec.get("target_price") or 0)
    stop = float(rec.get("stop_loss") or 0)
    end_date = scan_date + timedelta(days=int(holding_days * 1.6) + 5)  # buffer for weekends

    try:
        if hist is None:
            # +1 day start to skip the scan-close entry bar
            hist = _fetch_hist(ticker, scan_date + timedelta(days=1), end_date)
        else:
            hist = _bars_after(hist, scan_date)
        if hist is None or len(hist) == 0:
            return {**rec, "resolved": False, "resolve_error": "no_history"}

        # Truncate to N trading days — and require them all
        hist = hist.head(holding_days)
        if len(hist) < holding_days:
            return {**rec, "resolved": False,
                    "resolve_error": f"insufficient_bars({len(hist)}<{holding_days})"}
        highs = hist["High"].to_list()
        lows = hist["Low"].to_list()
        closes = hist["Close"].to_list()
        if not closes:
            return {**rec, "resolved": False, "resolve_error": "empty_ohlc"}

        # Rebase the scan-day levels onto today's share basis (post-scan splits only)
        split_factor = 1.0
        if "Stock Splits" in hist.columns:
            for ratio in hist["Stock Splits"].to_list():
                if ratio and ratio > 0:
                    split_factor *= float(ratio)
        if split_factor != 1.0:
            entry, target, stop = entry / split_factor, target / split_factor, stop / split_factor

        max_h = max(highs)
        min_l = min(lows)
        final_close = closes[-1]

        hit_target = (target > 0 and max_h >= target)
        hit_stop = (stop > 0 and min_l <= stop)

        max_ret_pct = (max_h / entry - 1) * 100 if entry > 0 else 0
        min_ret_pct = (min_l / entry - 1) * 100 if entry > 0 else 0
        final_ret_pct = (final_close / entry - 1) * 100 if entry > 0 else 0

        # Realized outcome: hit target → target return; hit stop → stop return;
        # otherwise final close return
        if hit_target and not hit_stop:
            realized_ret = (target / entry - 1) * 100
            outcome = "target_hit"
        elif hit_stop and not hit_target:
            realized_ret = (stop / entry - 1) * 100
            outcome = "stop_hit"
        elif hit_target and hit_stop:
            # Both — assume stop (conservative; a mid-day look would be ideal)
            realized_ret = (stop / entry - 1) * 100
            outcome = "both_(stop_assumed)"
        else:
            realized_ret = final_ret_pct
            outcome = "time_expired"

        return {
            **rec,
            "resolved": True,
            "resolved_at": datetime.utcnow().isoformat(),
            "resolver_version": RESOLVER_VERSION,
            "max_return_pct": round(max_ret_pct, 2),
            "min_return_pct": round(min_ret_pct, 2),
            "final_return_pct": round(final_ret_pct, 2),
            "realized_return_pct": round(realized_ret, 2),
            "net_final_return_pct": round(final_ret_pct - MODEL_COST_PCT, 2),
            "net_realized_return_pct": round(realized_ret - MODEL_COST_PCT, 2),
            "split_factor": split_factor,
            "outcome": outcome,
            "hit_target": hit_target,
            "hit_stop": hit_stop,
            "trading_days_data": len(closes),
        }
    except Exception as e:
        return {**rec, "resolved": False, "resolve_error": str(e)[:120]}


def _dedupe_exact(records: List[Dict]) -> List[Dict]:
    """Drop rows that are identical copies. Same-day re-records of a ticker differ and are kept."""
    seen, out = set(), []
    for r in records:
        k = json.dumps(r, sort_keys=True, default=str)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def _newest_resolved_at() -> str:
    newest = ""
    if RESOLVED_PATH.exists():
        with open(RESOLVED_PATH) as f:
            for line in f:
                try:
                    newest = max(newest, str(json.loads(line).get("resolved_at") or ""))
                except (ValueError, AttributeError):
                    continue
    return newest


def _alert_if_stalled(n_matured: int) -> None:
    """Telegram alert when results stopped arriving although records are waiting (2026-12: two silent weeks)."""
    newest = _newest_resolved_at()
    cutoff = (datetime.utcnow() - timedelta(days=STALL_ALERT_DAYS)).isoformat()
    if not n_matured or not newest or newest >= cutoff:
        return
    msg = (f"No candidate outcome resolved since {newest[:10]} although {n_matured} matured records "
           f"are waiting. Score evaluation (P1) is not collecting data.")
    logger.error(msg)
    try:
        from core.trading import notifications
        notifications.notify_error("Outcomes resolver", msg)
    except Exception as e:
        logger.warning("stall alert failed: %s", e)


def resolve_matured(min_age_days: int = 29, max_per_run: int = 200) -> int:
    """Find unresolved scan records ≥ min_age_days old and try to resolve them.

    Writes resolved records to scan_outcomes.jsonl. Records that fail stay in
    pending_scans.jsonl for retry, at the BACK of the queue: left at the front,
    delisted tickers filled the whole batch and nothing else was ever tried.
    """
    _ensure_dirs()
    pending = _dedupe_exact(_read_jsonl(PENDING_PATH))
    if not pending:
        logger.info("No pending records to resolve")
        return 0

    cutoff = date.today() - timedelta(days=min_age_days)
    matured = [
        r for r in pending
        if not r.get("resolved")
        and r.get("scan_date")
        and datetime.fromisoformat(r["scan_date"]).date() <= cutoff
    ]
    batch = matured[:max_per_run]

    if not batch:
        logger.info("No matured records yet (min_age=%dd)", min_age_days)
        return 0

    logger.info("Resolving %d of %d matured records", len(batch), len(matured))
    resolved = []
    failed = []
    for rec in batch:
        out = _resolve_one(rec)
        if out.get("resolved"):
            resolved.append(out)
        else:
            failed.append(rec)

    resolved_ids = {(r["scan_date"], r["ticker"]) for r in resolved}
    batch_rows = {id(r) for r in batch}
    keep_records = [r for r in pending
                    if id(r) not in batch_rows and (r.get("scan_date"), r.get("ticker")) not in resolved_ids]
    keep_records.extend(r for r in failed if (r.get("scan_date"), r.get("ticker")) not in resolved_ids)

    # Atomic rewrite
    tmp = PENDING_PATH.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in keep_records:
            f.write(json.dumps(r, default=str) + "\n")
    tmp.replace(PENDING_PATH)

    _append_jsonl(RESOLVED_PATH, resolved)
    logger.info("Resolved %d, still pending %d (total kept %d)",
                len(resolved), len(failed), len(keep_records))
    _alert_if_stalled(len(matured) - len(resolved))
    return len(resolved)


def reresolve_short(max_tickers: int = 150) -> int:
    """Re-resolve legacy outcomes whose window had fewer than `holding_days` bars (resolver v1).

    Grouped per ticker (one download each, bars sliced per record). Rewrites scan_outcomes.jsonl
    atomically; records that cannot be fully resolved yet are left exactly as they were.
    Idempotent: v2 records carry resolver_version and are skipped.
    """
    rows = _read_jsonl(RESOLVED_PATH)
    today = date.today()

    def _short(r):
        return (r.get("resolver_version", 1) < RESOLVER_VERSION
                and int(r.get("trading_days_data") or 0) < int(r.get("holding_days", 20))
                and r.get("scan_date")
                and (today - datetime.fromisoformat(r["scan_date"]).date()).days >= 29)

    by_ticker: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        if _short(r):
            by_ticker.setdefault(r["ticker"], []).append(i)
    if not by_ticker:
        logger.info("reresolve_short: nothing to do")
        return 0
    tickers = sorted(by_ticker)[:max_tickers]
    logger.info("reresolve_short: %d tickers pending, doing %d", len(by_ticker), len(tickers))
    changed = 0
    for tkr in tickers:
        idxs = by_ticker[tkr]
        dates = [datetime.fromisoformat(rows[i]["scan_date"]).date() for i in idxs]
        try:
            hist = _fetch_hist(tkr, min(dates) + timedelta(days=1), max(dates) + timedelta(days=40))
        except Exception as e:
            logger.warning("reresolve_short %s: fetch failed: %s", tkr, e)
            continue
        if hist is None or len(hist) == 0:
            continue
        for i in idxs:
            base = {k: v for k, v in rows[i].items() if k not in ("resolve_error",)}
            out = _resolve_one(base, hist=hist)
            if out.get("resolved"):
                rows[i] = out
                changed += 1
    if changed:
        tmp = RESOLVED_PATH.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        tmp.replace(RESOLVED_PATH)
    logger.info("reresolve_short: %d records rewritten", changed)
    return changed


def summarize():
    """Print a quick summary of the resolved outcomes file."""
    _ensure_dirs()
    pending = _read_jsonl(PENDING_PATH)
    outcomes = _read_jsonl(RESOLVED_PATH)

    print("═" * 60)
    print("SCAN OUTCOMES TRACKER")
    print("═" * 60)
    pending_unresolved = [r for r in pending if not r.get("resolved")]
    distinct_dates = len({r.get("scan_date") for r in pending_unresolved})
    print(f"Pending (awaiting 20d maturity): {len(pending_unresolved)} "
          f"across {distinct_dates} scan dates")
    if pending_unresolved:
        earliest = min((r.get("scan_date") for r in pending_unresolved), default="")
        latest   = max((r.get("scan_date") for r in pending_unresolved), default="")
        print(f"  Date range: {earliest} → {latest}")
        # Regime distribution of pending
        regime_counts: Dict[str, int] = {}
        for r in pending_unresolved:
            rg = r.get("mkt_market_regime") or "UNKNOWN"
            regime_counts[rg] = regime_counts.get(rg, 0) + 1
        print("  Regime dist:")
        for rg, n in sorted(regime_counts.items(), key=lambda x: -x[1]):
            print(f"    {rg:16s} n={n}")

    print(f"\nResolved outcomes: {len(outcomes)}")
    if not outcomes:
        print("  <need ≥20 trading days from scan → outcome>")
        return

    n = len(outcomes)
    hits_t = sum(1 for r in outcomes if r.get("hit_target"))
    hits_s = sum(1 for r in outcomes if r.get("hit_stop"))
    avg_realized = sum(r.get("realized_return_pct", 0) for r in outcomes) / n
    wins = [r for r in outcomes if r.get("realized_return_pct", 0) > 0]
    losses = [r for r in outcomes if r.get("realized_return_pct", 0) < 0]
    win_rate = len(wins) / n * 100 if n else 0
    avg_win = sum(r["realized_return_pct"] for r in wins) / len(wins) if wins else 0
    avg_loss = sum(r["realized_return_pct"] for r in losses) / len(losses) if losses else 0
    pf = (sum(r["realized_return_pct"] for r in wins)
          / abs(sum(r["realized_return_pct"] for r in losses))) if losses else float("inf")

    print(f"  Win rate:        {win_rate:.1f}%")
    print(f"  Target hit rate: {hits_t/n*100:.1f}%")
    print(f"  Stop hit rate:   {hits_s/n*100:.1f}%")
    print(f"  Avg realized:    {avg_realized:+.2f}%")
    print(f"  Avg win / loss:  {avg_win:+.2f}% / {avg_loss:+.2f}%")
    print(f"  Profit factor:   {pf:.2f}×")

    # By score tier
    print("\nBy score tier:")
    tiers = [("≥82", 82, 200), ("78-82", 78, 82), ("75-78", 75, 78), ("<75", 0, 75)]
    for label, lo, hi in tiers:
        subset = [r for r in outcomes if lo <= r.get("score", 0) < hi]
        if subset:
            w = sum(1 for r in subset if r.get("realized_return_pct", 0) > 0) / len(subset) * 100
            a = sum(r.get("realized_return_pct", 0) for r in subset) / len(subset)
            print(f"  Score {label:7s}: n={len(subset):3d}  win={w:5.1f}%  avg={a:+6.2f}%")

    # By ML probability tier
    print("\nBy ML probability tier:")
    ml_tiers = [("≥0.40", 0.40, 1.01), ("0.33-0.40", 0.33, 0.40),
                ("0.30-0.33", 0.30, 0.33), ("<0.30", 0, 0.30)]
    for label, lo, hi in ml_tiers:
        subset = [r for r in outcomes if lo <= r.get("ml_prob", 0) < hi]
        if subset:
            w = sum(1 for r in subset if r.get("realized_return_pct", 0) > 0) / len(subset) * 100
            a = sum(r.get("realized_return_pct", 0) for r in subset) / len(subset)
            print(f"  ML {label:11s}: n={len(subset):3d}  win={w:5.1f}%  avg={a:+6.2f}%")

    # By regime (the whole point of regime tagging!)
    print("\nBy market regime at scan time:")
    regimes: Dict[str, List] = {}
    for r in outcomes:
        rg = r.get("mkt_market_regime") or "UNKNOWN"
        regimes.setdefault(rg, []).append(r)
    for rg, subset in sorted(regimes.items(), key=lambda x: -len(x[1])):
        w = sum(1 for r in subset if r.get("realized_return_pct", 0) > 0) / len(subset) * 100
        a = sum(r.get("realized_return_pct", 0) for r in subset) / len(subset)
        print(f"  {rg:16s}: n={len(subset):3d}  win={w:5.1f}%  avg={a:+6.2f}%")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true", help="Record today's scan candidates")
    p.add_argument("--resolve", action="store_true", help="Resolve matured (≥20d) outcomes")
    p.add_argument("--summarize", action="store_true", help="Show outcome stats")
    p.add_argument("--min-age", type=int, default=29,
                   help="Min CALENDAR days before resolving (20 trading days ~ 28 calendar days)")
    p.add_argument("--reresolve-short", action="store_true",
                   help="Re-resolve legacy outcomes that used fewer than holding_days bars (v1 bug)")
    p.add_argument("--reresolve-limit", type=int, default=150, help="Max tickers per run for --reresolve-short")
    args = p.parse_args()

    if args.record:
        record_today()
    if args.resolve:
        resolve_matured(min_age_days=args.min_age)
    if args.reresolve_short:
        reresolve_short(max_tickers=args.reresolve_limit)
    if args.summarize or not (args.record or args.resolve or args.reresolve_short):
        summarize()


if __name__ == "__main__":
    main()

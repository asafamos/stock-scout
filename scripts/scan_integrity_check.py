"""Scan integrity check — fails the GH Actions step if the scan output
is broken in a way that would silently corrupt the pipeline.

Catches the failure modes we've actually seen in production:
- Empty parquet (0 rows) — caused 4 days of broken outcomes-record
- Missing critical columns — order_manager would crash later
- Wild score values (negative, > 100, NaN) — pipeline math breaks
- Market_Regime missing on most rows — regime-aware filters become useless
- JSON metadata corrupted with merge-conflict markers

Usage:
    python -m scripts.scan_integrity_check                # exit 0 if OK
    python -m scripts.scan_integrity_check --strict       # also fail on warnings

Run it AFTER the scan completes but BEFORE git commit + push, so a broken
scan never ends up on origin/main where the VPS would pull it.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "scans" / "latest_scan.parquet"
JSON_META = ROOT / "data" / "scans" / "latest_scan.json"

# Columns that order_manager / risk_manager actually read.
# Missing any of these → downstream KeyError or silent garbage.
REQUIRED_COLS = [
    "Ticker",
    "FinalScore_20d",
    "RewardRisk",
    "ML_20d_Prob",
    "Sector",
    "Market_Regime",
    "Entry_Price",
    "Stop_Loss",
    "Target_Price",
]

MIN_ROWS = 30           # Below this → suspicious; judged by coverage (see _row_count_verdict)
MIN_ROWS_QUIET = 5      # With full coverage, fewer survivors than this is still treated as broken
MIN_UNIVERSE = 1500     # Fewer scanned names → universe collapsed (e.g. the ~500-name S&P fallback of 2026-11-13..17)
MAX_SKIPPED_FRAC = 0.05  # More than 5 % of the universe dropped by scoring timeouts → truncated
MAX_ROWS = 5000         # Above this → universe filter broken
SCORE_MIN = 0.0
SCORE_MAX = 100.0
REGIME_MISSING_MAX_FRAC = 0.50  # >50% of rows with no regime → broadcast broken
PRICE_COLS = ("RS_63d", "Close")  # price-derived columns; both must be populated
PRICE_NAN_MAX_FRAC = 0.30        # healthy max 0.18 over 49 scans; degraded 0.22/0.49/0.96/1.0
SECTOR_UNKNOWN_MAX_FRAC = 0.20   # 90 scans: 87 at <= 11% (all with 100+ rows <= 8%), blocked ones 21/51/63%


def _scan_meta() -> dict:
    try:
        d = json.loads(JSON_META.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _row_count_verdict(n: int, meta: dict) -> Tuple[List[str], List[str]]:
    """(errors, warnings) for the survivor count. 2026-11-30: a full 2,000-name scan on a half-day ended with 29
    survivors and was rejected as "truncated" (30 floor), while the real truncation signals are the size of the
    universe actually scanned and the tickers dropped by scoring timeouts."""
    errors: List[str] = []
    warnings: List[str] = []
    universe = meta.get("universe_count")
    skipped = meta.get("scoring_skipped") or 0
    if isinstance(universe, (int, float)) and universe:
        if universe < MIN_UNIVERSE:
            errors.append(f"Universe collapsed: only {int(universe)} names scanned (< {MIN_UNIVERSE})")
        if skipped > universe * MAX_SKIPPED_FRAC:
            errors.append(f"Truncated: {int(skipped)} of {int(universe)} tickers dropped by scoring timeouts")
        if n < MIN_ROWS:
            if n < MIN_ROWS_QUIET:
                errors.append(f"Only {n} rows (< {MIN_ROWS_QUIET}) despite full coverage — pipeline likely broken")
            elif not errors:
                warnings.append(f"Few survivors: {n} rows from {int(universe)} names (full coverage — quiet market day)")
    elif n < MIN_ROWS:
        errors.append(f"Only {n} rows (< {MIN_ROWS} expected) and no coverage metadata — scan likely truncated")
    return errors, warnings


def check_parquet() -> Tuple[List[str], List[str]]:
    """Return (errors, warnings)."""
    import pandas as pd
    errors, warnings = [], []

    if not PARQUET.exists():
        errors.append(f"Scan parquet missing: {PARQUET}")
        return errors, warnings

    size_bytes = PARQUET.stat().st_size
    if size_bytes < 1000:
        errors.append(f"Parquet absurdly small ({size_bytes}B) — likely empty schema-only")

    try:
        df = pd.read_parquet(PARQUET)
    except Exception as e:
        errors.append(f"Parquet unreadable: {e}")
        return errors, warnings

    n = len(df)
    if n == 0:
        errors.append("Parquet has 0 rows")
        return errors, warnings
    _e, _w = _row_count_verdict(n, _scan_meta())
    errors.extend(_e)
    warnings.extend(_w)
    if n > MAX_ROWS:
        warnings.append(f"{n} rows (> {MAX_ROWS}) — universe filter may be broken")

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        errors.append(f"Required columns missing: {missing}")

    # Duplicate-ticker detection — the scan should produce one row per
    # unique ticker. If looping logic is broken, the same ticker could
    # appear 30× and pass the row-count check. (Audit finding #3.)
    if "Ticker" in df.columns:
        unique_tickers = df["Ticker"].dropna().nunique()
        if unique_tickers < n * 0.95:  # allow up to 5% dupes (rare edge case)
            errors.append(
                f"Duplicate tickers: only {unique_tickers} unique among {n} rows "
                f"(>5% duplication — scan loop likely broken)"
            )

    # Score sanity (broader: check NaN density, not just empty)
    if "FinalScore_20d" in df.columns:
        raw_scores = pd.to_numeric(df["FinalScore_20d"], errors="coerce")
        nan_frac = raw_scores.isna().sum() / max(n, 1)
        if nan_frac > 0.10:
            errors.append(
                f"FinalScore_20d NaN on {nan_frac*100:.0f}% of rows "
                f"(scoring engine likely failed)"
            )
        scores = raw_scores.dropna()
        if scores.empty:
            errors.append("FinalScore_20d column has no numeric values")
        else:
            if scores.min() < SCORE_MIN or scores.max() > SCORE_MAX:
                errors.append(
                    f"Scores out of range: min={scores.min():.1f}, max={scores.max():.1f} "
                    f"(expected [{SCORE_MIN}, {SCORE_MAX}])"
                )

    # Price-history shortfall (2026-10-10): the overnight scans (~00:00 UTC) repeatedly came out with
    # price-derived columns mostly empty (RS_63d / Close NaN on 22-100% of rows) because the price
    # download came back empty; the rows then carry only fundamentals and a default technical score.
    # Over 49 scans since the 2026-10-07 fixes, healthy scans never exceeded 18% NaN and the 4 degraded
    # ones were at 22% / 49% / 96-100%, so 30% blocks real damage without false positives.
    for _col in PRICE_COLS:
        if _col in df.columns:
            _nan = pd.to_numeric(df[_col], errors="coerce").isna().sum() / max(n, 1)
            if _nan > PRICE_NAN_MAX_FRAC:
                errors.append(
                    f"{_col} NaN on {_nan*100:.0f}% of rows (> {PRICE_NAN_MAX_FRAC*100:.0f}%) — "
                    f"price history missing for this scan; refusing to overwrite the last good scan"
                )

    # Regime broadcast (caused real bug 2026-04-22..27)
    if "Market_Regime" in df.columns:
        regime_str = df["Market_Regime"].astype(str)
        regime_missing = df["Market_Regime"].isna() | (regime_str == "") | (regime_str == "None")
        miss_frac = regime_missing.sum() / max(n, 1)
        if miss_frac > REGIME_MISSING_MAX_FRAC:
            errors.append(
                f"Market_Regime missing on {miss_frac*100:.0f}% of rows "
                f"(> {REGIME_MISSING_MAX_FRAC*100:.0f}% threshold) — "
                f"regime broadcast broken"
            )
        # Monoculture check: if EVERY row says NEUTRAL, the regime
        # classifier likely crashed and defaulted. Real scans always have
        # at least 1-2 distinct regimes. (Audit finding #3.)
        present = regime_str[~regime_missing]
        if not present.empty and present.nunique() == 1 and present.iloc[0] == "NEUTRAL":
            warnings.append(
                "Market_Regime is NEUTRAL on 100% of rows — classifier may be broken"
            )

    # Missing sector (2026-12-23): Yahoo refused the company-data requests ("Invalid Crumb" /
    # "Unauthorized"); the price columns were fine, but only 59 names survived and half had no
    # sector, so sector blocking and the per-sector cap had nothing to act on.
    if "Sector" in df.columns:
        _sec = df["Sector"].astype(str).str.strip().str.lower()
        _unknown = (df["Sector"].isna() | _sec.isin(["", "unknown", "none", "nan"])).sum() / max(n, 1)
        if _unknown > SECTOR_UNKNOWN_MAX_FRAC:
            errors.append(
                f"Sector unknown on {_unknown*100:.0f}% of rows (> {SECTOR_UNKNOWN_MAX_FRAC*100:.0f}%) — "
                f"company data missing for this scan; refusing to overwrite the last good scan"
            )

    # ML probability sanity (broader: dead-model detection)
    if "ML_20d_Prob" in df.columns:
        ml = pd.to_numeric(df["ML_20d_Prob"], errors="coerce").dropna()
        if not ml.empty:
            if ml.min() < 0 or ml.max() > 1:
                errors.append(
                    f"ML_20d_Prob out of [0,1]: min={ml.min():.3f}, max={ml.max():.3f}"
                )
            # Dead-model: if >50% of rows have ML=0, the model crashed
            # and is returning the default fallback. (Audit finding #3.)
            zero_frac = (ml == 0).sum() / len(ml)
            if zero_frac > 0.5:
                errors.append(
                    f"ML_20d_Prob is 0 on {zero_frac*100:.0f}% of rows "
                    f"(model likely crashed → returning default 0)"
                )

    # Price coherence — Stop must be < Entry < Target (long positions).
    # Wrong order means downstream RewardRisk math produces garbage.
    if all(c in df.columns for c in ("Entry_Price", "Stop_Loss", "Target_Price")):
        ep = pd.to_numeric(df["Entry_Price"], errors="coerce")
        sp = pd.to_numeric(df["Stop_Loss"], errors="coerce")
        tp = pd.to_numeric(df["Target_Price"], errors="coerce")
        valid = ep.notna() & sp.notna() & tp.notna() & (ep > 0) & (sp > 0) & (tp > 0)
        bad_order = valid & ((sp >= ep) | (tp <= ep))
        bad_frac = bad_order.sum() / max(valid.sum(), 1)
        if bad_frac > 0.05:
            errors.append(
                f"Price coherence broken on {bad_frac*100:.0f}% of valid-priced rows "
                f"(Stop>=Entry OR Target<=Entry) — RewardRisk math invalid"
            )

    logger.info(
        "Parquet: %d rows, %d cols, score [%.1f, %.1f]",
        n, len(df.columns),
        df["FinalScore_20d"].min() if "FinalScore_20d" in df.columns else -1,
        df["FinalScore_20d"].max() if "FinalScore_20d" in df.columns else -1,
    )
    return errors, warnings


def check_json() -> Tuple[List[str], List[str]]:
    errors, warnings = [], []
    if not JSON_META.exists():
        warnings.append(f"JSON metadata missing: {JSON_META}")
        return errors, warnings
    text = JSON_META.read_text()
    # Catch git merge markers — root cause of "outcomes-record" crash on 2026-04-27
    for marker in ("<<<<<<<", "=======", ">>>>>>>"):
        if marker in text:
            errors.append(f"JSON contains git conflict marker: {marker!r}")
    try:
        data = json.loads(text)
    except Exception as e:
        errors.append(f"JSON unparseable: {e}")
        return errors, warnings
    if not isinstance(data, dict):
        errors.append(f"JSON is not a dict (got {type(data).__name__})")
        return errors, warnings
    expected_keys = {"timestamp", "results_count", "columns"}
    missing_keys = expected_keys - set(data.keys())
    if missing_keys:
        warnings.append(f"JSON missing keys: {missing_keys}")
    return errors, warnings


def notify_telegram(errors: List[str], warnings: List[str]):
    """Best-effort Telegram alert if integrity check fails. Non-blocking."""
    try:
        import html

        from core.trading.notifications import _send
        msg_lines = ["⚠️ <b>SCAN INTEGRITY FAIL</b>"]
        if errors:
            msg_lines.append("\n<b>Errors:</b>")
            msg_lines.extend(f"  • {html.escape(e)}" for e in errors)
        if warnings:
            msg_lines.append("\n<b>Warnings:</b>")
            msg_lines.extend(f"  • {html.escape(w)}" for w in warnings)
        msg_lines.append("\nScan was NOT pushed to origin.")
        _send("\n".join(msg_lines))
    except Exception as e:
        logger.warning("Telegram notify failed: %s", e)


def main() -> int:
    strict = "--strict" in sys.argv
    p_errors, p_warns = check_parquet()
    j_errors, j_warns = check_json()

    errors = p_errors + j_errors
    warnings_ = p_warns + j_warns

    if warnings_:
        for w in warnings_:
            logger.warning("WARN: %s", w)
    if errors:
        for e in errors:
            logger.error("FAIL: %s", e)
        notify_telegram(errors, warnings_)
        print("\n[FAIL] scan integrity check failed")
        return 2
    if strict and warnings_:
        notify_telegram([], warnings_)
        print("\n[FAIL] strict mode: warnings count as errors")
        return 1
    print("[OK] scan integrity check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

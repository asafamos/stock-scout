"""Scan quality monitor (plan docs/plan_oct2026_costs_and_scan.md, P3/monitoring). Reads data/scans/latest_scan.parquet and records health
indicators that were silently drifting: ML-gate strictness (scale moves with every retrain), synthetic VIX, saturated/constant columns.

  python scripts/scan_quality_report.py [--no-telegram] [--no-write]
Appends one JSON line per run to data/scan_quality/history.jsonl; sends a Telegram message ONLY when the set of RED flags changes."""
import argparse, json, os, subprocess, sys, urllib.parse, urllib.request
try:  # FMP usage meter (core/fmp_meter.py) — counts calls/bytes only, no effect on results
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from core import fmp_meter as _fmp_meter; _fmp_meter.install()
except Exception:
    pass
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HIST = os.path.join(ROOT, "data", "scan_quality", "history.jsonl")
ML_MIN, ML_MAX = float(os.getenv("TRADE_MIN_ML_PROB", "0.40")), float(os.getenv("TRADE_MAX_ML_PROB", "0.60"))


def evaluate(df: pd.DataFrame, vix_real=None, now=None, scan_date=None) -> dict:
    """Pure function: returns {metrics..., flags:[(level, code, text)]} for a scan DataFrame."""
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(dtype=float)
    m, flags = {}, []
    m["rows"] = int(len(df))
    if len(df) < 20: flags.append(("RED", "FEW_ROWS", f"only {len(df)} rows in the latest scan"))
    ml = num("ML_20d_Prob")
    if len(ml.dropna()):
        pr = float(ml.between(ML_MIN, ML_MAX).mean()); m["ml_gate_pass_rate"] = round(pr, 4); m["ml_median"] = round(float(ml.median()), 3)
        if pr < 0.03 or pr > 0.60:
            # since 2026-10-07 ML is decoupled from the buy gates (TRADE_ML_GATE_ENABLED=0): the pass-rate is then informational only
            level = "RED" if os.getenv("TRADE_ML_GATE_ENABLED", "1").strip() != "0" else "INFO"
            flags.append((level, "ML_GATE_STRICTNESS", f"ML window [{ML_MIN},{ML_MAX}] would pass {pr*100:.1f}% (median ML {ml.median():.2f}); model scale drifted — expected ≈15–45%"))
        atr = num("ATR_Pct")
        if len(atr.dropna()) > 30: m["spearman_ml_atr"] = round(float(pd.concat([ml, atr], axis=1).corr(method="spearman").iloc[0, 1]), 2)
    vix = num("VIX_Value"); src = str(df["VIX_Source"].iloc[0]) if "VIX_Source" in df.columns and len(df) else "unknown"
    m["vix_value"] = None if not len(vix.dropna()) else round(float(vix.dropna().iloc[0]), 2); m["vix_source"] = src
    if "SYNTH" in src.upper() or "PROXY" in src.upper():
        flags.append(("RED", "VIX_PROXY", "VIX comes from the SPY realised-vol proxy, not a real VIX"))
    if vix_real is not None and m["vix_value"] is not None:
        m["vix_real"] = round(float(vix_real), 2)
        if abs(m["vix_value"] - float(vix_real)) > 3:
            flags.append(("RED", "VIX_MISMATCH", f"scan VIX {m['vix_value']} vs real {vix_real:.1f}"))
    # Silent-failure detectors (2026-10-07): two bugs hid for months because nothing looked at these —
    #  * RS_63d was 100% NaN (key mismatch + yfinance MultiIndex) so no relative-strength rule ever fired;
    #  * the RR term of the Score was the constant placeholder 2.0 (scored before the RR stage).
    if "RS_63d" in df.columns and len(df) >= 20:
        rs_nan = float(num("RS_63d").isna().mean()); m["rs63_nan_share"] = round(rs_nan, 2)
        # 2026-10-10: threshold 50% -> 20%. A 49%-empty overnight scan (74 rows, Close 47% NaN) slipped under 50%;
        # healthy scans never exceeded 18% over 49 scans, degraded ones were 22/49/96/100%.
        if rs_nan > 0.2: flags.append(("RED", "RS_COLUMN_EMPTY", f"RS_63d is {rs_nan*100:.0f}% NaN — relative-strength rules are not firing"))
    if "Close" in df.columns and len(df) >= 20:
        close_nan = float(num("Close").isna().mean()); m["close_nan_share"] = round(close_nan, 2)
        if close_nan > 0.2: flags.append(("RED", "PRICE_DATA_MISSING", f"Close is {close_nan*100:.0f}% NaN — price history missing for part of the scan (technical fields/RR unreliable)"))
    if "ScoreBreakdown" in df.columns and len(df) >= 20:
        try:
            _rr = {json.loads(x).get("rr_ratio") for x in df["ScoreBreakdown"] if isinstance(x, str)}
            m["score_rr_unique"] = len(_rr)
            if len(_rr) <= 1: flags.append(("RED", "RR_CONSTANT_IN_SCORE", f"the Score's RR input takes {len(_rr)} distinct value(s) — the RR term is a constant"))
        except Exception:
            pass
    rel = num("Reliability_Score")
    if len(rel.dropna()) and rel.nunique() <= 2: m["reliability_unique"] = int(rel.nunique()); flags.append(("INFO", "RELIABILITY_SATURATED", f"Reliability_Score has {rel.nunique()} distinct values (no information)"))
    fund = num("Fundamental_Score")
    if len(fund) and fund.isna().mean() > 0.30: flags.append(("YELLOW", "FUNDAMENTAL_MISSING", f"{fund.isna().mean()*100:.0f}% of Fundamental_Score missing"))
    if scan_date is not None and now is not None:
        age_h = (now - scan_date).total_seconds() / 3600; m["scan_age_hours"] = round(age_h, 1)
        if now.weekday() < 5 and age_h > 72: flags.append(("RED", "STALE_SCAN", f"latest scan is {age_h:.0f}h old"))
    m["flags"] = flags
    return m


def _vix_real():
    """Latest real ^VIX close from yfinance (FMP is reserved for the F1 collector since 2026-11-30)."""
    try:
        import yfinance as yf

        ser = yf.download("^VIX", period="7d", progress=False, auto_adjust=False)["Close"].squeeze().dropna()
        return float(ser.iloc[-1])
    except Exception:
        return None


def _telegram(text):
    tok, chat = os.getenv("TRADE_TELEGRAM_TOKEN") or os.getenv("TELEGRAM_TOKEN"), os.getenv("TRADE_TELEGRAM_CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not chat: return
    data = urllib.parse.urlencode({"chat_id": chat, "text": text, "parse_mode": "HTML"}).encode()
    try: urllib.request.urlopen(urllib.request.Request(f"https://api.telegram.org/bot{tok}/sendMessage", data=data), timeout=20)
    except Exception as e: print("telegram failed:", e, file=sys.stderr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--no-telegram", action="store_true"); ap.add_argument("--no-write", action="store_true"); a = ap.parse_args()
    path = os.path.join(ROOT, "data", "scans", "latest_scan.parquet"); df = pd.read_parquet(path)
    cd = subprocess.run(["git", "log", "-1", "--format=%cI", "--", "data/scans/latest_scan.parquet"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sd = datetime.fromisoformat(cd).astimezone(timezone.utc) if cd else None
    res = evaluate(df, _vix_real(), datetime.now(timezone.utc), sd)
    red = sorted(c for l, c, _ in res["flags"] if l == "RED")
    print(json.dumps({k: v for k, v in res.items() if k != "flags"}), "\nFLAGS:", [(l, c) for l, c, _ in res["flags"]])
    prev_red = []
    if os.path.exists(HIST):
        try: prev_red = json.loads(open(HIST).read().strip().splitlines()[-1]).get("red", [])
        except Exception: pass
    if not a.no_write:
        os.makedirs(os.path.dirname(HIST), exist_ok=True)
        with open(HIST, "a") as f: f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **{k: v for k, v in res.items() if k != "flags"}, "red": red, "flags": [c for _, c, _ in res["flags"]]}) + "\n")
    if red != prev_red and not a.no_telegram:
        body = "\n".join(f"• <b>{c}</b>: {t}" for l, c, t in res["flags"] if l == "RED") or "all RED flags cleared ✅"
        _telegram("🔬 <b>Scan quality</b>\n" + body)

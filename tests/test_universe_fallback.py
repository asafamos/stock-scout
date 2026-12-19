"""A rate-limited Yahoo screener must not collapse the universe; the integrity alert must be deliverable."""
import json
import time

import yfinance as yf

from core.pipeline import universe as u
from scripts import scan_integrity_check as sic


def _setup(monkeypatch, tmp_path, screen):
    monkeypatch.setattr(u, "UNIVERSE_CACHE", tmp_path / "universe.json")
    monkeypatch.setattr(u, "SCREENER_RETRY_WAITS", (0, 0))
    monkeypatch.setattr(u, "get_secret", lambda *a, **k: "")  # no FMP / EODHD keys, so no network
    monkeypatch.setattr(yf, "screen", screen)


def _page(q, offset=0, size=250, **kw):
    if offset >= 1500:
        return {"quotes": []}
    return {"quotes": [{"symbol": f"T{offset + i}", "quoteType": "EQUITY"} for i in range(size)]}


def _limited(*a, **k):
    raise RuntimeError("Too Many Requests")


def test_one_failed_request_is_retried(monkeypatch, tmp_path):
    calls = []

    def flaky(q, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("Too Many Requests")
        return _page(q, **kw)

    _setup(monkeypatch, tmp_path, flaky)
    assert len(u.fetch_top_us_tickers_by_market_cap(3000)) == 1500
    assert len(json.loads(u.UNIVERSE_CACHE.read_text())["symbols"]) == 1500


def test_blocked_screener_uses_last_good_list(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, _limited)
    u._save_universe([f"C{i}" for i in range(1800)])
    assert len(u.fetch_top_us_tickers_by_market_cap(3000)) == 1800
    assert u.LAST_UNIVERSE_PROVIDER == "YFINANCE_CACHED"


def test_old_list_is_not_used(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, _limited)
    u.UNIVERSE_CACHE.write_text(json.dumps({"saved_at": time.time() - 30 * 86400, "symbols": ["A"] * 1800}))
    u.fetch_top_us_tickers_by_market_cap(3000)
    assert u.LAST_UNIVERSE_PROVIDER != "YFINANCE_CACHED"


def test_integrity_alert_is_valid_telegram_html(monkeypatch):
    sent = []
    monkeypatch.setattr("core.trading.notifications._send", sent.append)
    sic.notify_telegram(["only 503 names scanned (< 1500)"], ["a & b"])
    assert "&lt; 1500" in sent[0] and "a &amp; b" in sent[0]

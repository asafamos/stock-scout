"""2026-11-30: FMP reserved for F1, truncation judged by coverage, routine Telegram folded into the daily summary."""
import json

import pytest

from scripts import scan_integrity_check as sic
from scripts.daily_summary import operations_digest


def test_quiet_day_with_full_coverage_is_a_warning_not_a_failure():
    errors, warnings = sic._row_count_verdict(29, {"universe_count": 1997, "scoring_skipped": 0})
    assert errors == [] and warnings and "quiet" in warnings[0]


@pytest.mark.parametrize("n,meta,needle", [
    (29, {"universe_count": 500}, "Universe collapsed"),                      # the S&P-500 fallback case
    (120, {"universe_count": 500}, "Universe collapsed"),                     # collapsed even with many rows
    (40, {"universe_count": 2000, "scoring_skipped": 400}, "Truncated"),      # batch timeouts
    (2, {"universe_count": 2000}, "despite full coverage"),
    (20, {}, "no coverage metadata"),
])
def test_real_truncation_still_fails(n, meta, needle):
    errors, _ = sic._row_count_verdict(n, meta)
    assert any(needle in e for e in errors), errors


def test_healthy_scan_passes():
    assert sic._row_count_verdict(170, {"universe_count": 2000, "scoring_skipped": 3}) == ([], [])


def test_operations_digest_summarises_the_day(tmp_path):
    d = tmp_path / "digest.log"
    d.write_text(
        "2026-11-30T14:30:00Z|pipeline|started|x\n"
        "2026-11-30T14:45:00Z|pipeline|landed|Regime: SIDEWAYS\n"
        "2026-11-30T14:45:10Z|pipeline|no_candidates|Momentum-vs-SPY dropped <all>\n"
        "2026-11-29T14:45:10Z|pipeline|no_buys|yesterday\n")
    f1 = tmp_path / "f1.json"
    f1.write_text(json.dumps({"skipping_since": "2026-11-13"}))
    txt = "\n".join(operations_digest("2026-11-30", d, f1))
    assert "1 started, 1 scans landed" in txt and "no candidates 1" in txt and "no buys" not in txt
    assert "&lt;all&gt;" in txt and "since 2026-11-13" in txt


def test_f1_quota_exhaustion_is_a_quiet_skip_other_errors_still_fail(tmp_path):
    import subprocess, sys, textwrap
    code = textwrap.dedent('''
        import os, sys, urllib.request, urllib.error
        os.environ["FMP_API_KEY"] = "x"
        def fake(*a, **k): raise urllib.error.HTTPError("u", int(os.environ["CODE"]), "no", {}, None)
        urllib.request.urlopen = fake
        import time; time.sleep = lambda s: None
        sys.argv = ["collect_forward.py", "--out", os.environ["OUT"]]
        import runpy; runpy.run_path("scripts/forward/collect_forward.py", run_name="__main__")
    ''')
    import os
    env = dict(os.environ, CODE="429", OUT=str(tmp_path / "a"), FMP_METER="0")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "::warning::F1 skipped" in r.stdout, r.stdout + r.stderr
    st = json.loads((tmp_path / "a" / "f1_status.json").read_text())
    assert st["skipped_runs"] == 1 and st["skipping_since"]
    env.update(CODE="500", OUT=str(tmp_path / "b"))
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "FMP failed" in r.stderr


def test_fundamentals_safe_without_fmp_key_uses_fallback(monkeypatch):
    from core import data_sources_v2 as ds
    monkeypatch.delenv("FMP_API_KEY", raising=False)
    monkeypatch.delenv("FMP_KEY", raising=False)
    monkeypatch.setattr(ds, "FMP_API_KEY", "")
    monkeypatch.setattr(ds, "get_secret", lambda k, d="": "")
    monkeypatch.setattr(ds, "_get_from_cache", lambda k: None)
    monkeypatch.setattr(ds, "_fundamentals_safe_fallback", lambda t, k: {"Sector": "Industrials"})
    assert ds.get_fundamentals_safe("CAT") == {"Sector": "Industrials"}


def test_live_quote_does_not_call_fmp_by_default(monkeypatch):
    from core.trading import live_quote as lq
    monkeypatch.setenv("FMP_API_KEY", "k")
    monkeypatch.delenv("LIVE_QUOTE_FMP", raising=False)
    monkeypatch.setattr(lq, "_get_json", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no FMP call")))
    assert lq._fmp("AAPL") is None


def test_supabase_off_switch_beats_configured_secrets(monkeypatch):
    from core.db import supabase_client as sc
    monkeypatch.setattr(sc, "_read_secret", lambda k: "https://x.supabase.co" if "URL" in k else "key")
    monkeypatch.setattr(sc, "_CLIENT_CACHE", object())          # even an already-built client is not returned
    monkeypatch.setenv("STOCKSCOUT_NO_SUPABASE", "1")
    assert sc.get_supabase_client() is None


def test_month_end_alert_says_when_it_is_live(monkeypatch, tmp_path):
    from scripts import coretrend_paper as cp
    monkeypatch.setattr(cp, "ROOT", tmp_path)
    monkeypatch.setenv("TRADE_CORETREND", "1")
    assert "LIVE" in cp._execution_note()
    (tmp_path / "data" / "state").mkdir(parents=True)
    (tmp_path / "data" / "state" / "coretrend_disabled.json").write_text("{}")
    assert "Paper only" in cp._execution_note()
    monkeypatch.setenv("TRADE_CORETREND", "0")
    assert "Paper only" in cp._execution_note()


def test_f1_plan_limit_is_visible_not_silent(tmp_path):
    import os, subprocess, sys, textwrap, io
    code = textwrap.dedent('''
        import os, sys, urllib.request, urllib.error
        os.environ["FMP_API_KEY"] = "x"
        def fake(*a, **k): raise urllib.error.HTTPError("u", 402, "premium", {}, None)
        urllib.request.urlopen = fake
        sys.argv = ["collect_forward.py", "--out", os.environ["OUT"]]
        import runpy; runpy.run_path("scripts/forward/collect_forward.py", run_name="__main__")
    ''')
    env = dict(os.environ, OUT=str(tmp_path / "p"), FMP_METER="0")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "::warning::F1 incomplete" in r.stdout, r.stdout + r.stderr
    st = json.loads((tmp_path / "p" / "f1_status.json").read_text())
    assert "senate-latest" in st["plan_limited"] and st["plan_limited_since"]
    txt = "\n".join(operations_digest("2026-12-01", tmp_path / "none.log", tmp_path / "p" / "f1_status.json"))
    assert "F1 incomplete" in txt

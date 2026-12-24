"""2026-12-24: unresolvable (delisted) records stayed at the head of the queue, were copied on every run and filled
the whole batch, so nothing was resolved from 12-09 to 12-24 and no alert fired."""
import json
from datetime import date, datetime, timedelta

import pytest

from scripts import track_scan_outcomes as t

OLD = (date.today() - timedelta(days=60)).isoformat()


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "OUTCOMES_DIR", tmp_path)
    monkeypatch.setattr(t, "PENDING_PATH", tmp_path / "pending.jsonl")
    monkeypatch.setattr(t, "RESOLVED_PATH", tmp_path / "resolved.jsonl")
    monkeypatch.setattr(t, "_resolve_one", lambda r: r if r["ticker"].startswith("DEAD") else
                        {**r, "resolved": True, "resolved_at": datetime.utcnow().isoformat()})
    alerts = []
    from core.trading import notifications
    monkeypatch.setattr(notifications, "notify_error", lambda ctx, msg: alerts.append(msg))

    def write(*tickers):
        t.PENDING_PATH.write_text("".join(json.dumps({"scan_date": OLD, "ticker": k}) + "\n" for k in tickers))

    def pending():
        return [r["ticker"] for r in t._read_jsonl(t.PENDING_PATH)]

    return write, pending, alerts


def test_dead_tickers_do_not_block_the_queue(queue):
    write, pending, _ = queue
    write("DEAD1", "DEAD2", "AAA", "BBB")
    assert t.resolve_matured(max_per_run=2) == 0
    assert pending() == ["AAA", "BBB", "DEAD1", "DEAD2"]  # failed go to the back, nothing copied
    assert t.resolve_matured(max_per_run=2) == 2
    assert pending() == ["DEAD1", "DEAD2"]


def test_identical_copies_are_removed_and_same_day_records_kept(queue):
    write, pending, _ = queue
    write("DEAD1", "DEAD1", "DEAD1")
    t.PENDING_PATH.open("a").write(json.dumps({"scan_date": OLD, "ticker": "DEAD1", "score": 80}) + "\n")
    t.resolve_matured()
    assert pending() == ["DEAD1", "DEAD1"]  # one copy of each distinct row


@pytest.mark.parametrize("last_result_days_ago,alerted", [(1, False), (4, False), (8, True)])
def test_alert_when_results_stop(queue, last_result_days_ago, alerted):
    write, _, alerts = queue
    when = (datetime.utcnow() - timedelta(days=last_result_days_ago)).isoformat()
    t.RESOLVED_PATH.write_text(json.dumps({"ticker": "X", "resolved_at": when}) + "\n")
    write("DEAD1")
    t.resolve_matured()
    assert bool(alerts) is alerted

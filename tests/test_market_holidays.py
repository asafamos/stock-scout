"""2026-12-25: the VPS pipeline waited two hours for a scan that GitHub never makes on a holiday and reported FAILED,
the health check warned about a stale scan, and the workflow holiday lists stopped at 2026."""
import re
from pathlib import Path

import pytest

from core.trading.market_hours import HOLIDAYS

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["auto_scan", "track_outcomes", "weekly-training", "pre_pipeline_health"])
def test_workflow_holiday_lists_match_the_shared_calendar(name):
    listed = re.findall(r'HOLIDAYS="([^"]*)"', (ROOT / ".github" / "workflows" / f"{name}.yml").read_text())
    assert [set(x.split()) for x in listed] == [{d.isoformat() for d in HOLIDAYS}]


def test_pipeline_ends_quietly_on_a_holiday_before_requesting_a_scan():
    script = (ROOT / "deploy" / "scan_and_trade.sh").read_text()
    branch = script.index("SKIP:market_holiday_or_weekend)")
    assert branch < script.index("SKIP:*)") < script.index("dispatches")
    assert "exit 0" in script[branch:script.index("SKIP:*)")]
    assert "SKIP:market_holiday_or_weekend" in (ROOT / "scripts" / "preflight_pipeline.py").read_text()

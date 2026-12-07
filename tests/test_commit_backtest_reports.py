"""The weekly report publisher must never commit or rebase in the trading checkout (stuck VPS repo, 2026-11/12)."""
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "commit_backtest_reports.sh"


def _git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout


def _write(repo, rel, text):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _clone(origin, dest):
    subprocess.run(["git", "clone", "-q", str(origin), str(dest)], check=True, capture_output=True)
    _git(dest, "config", "user.email", "t@example.com")
    _git(dest, "config", "user.name", "t")
    return dest


def test_publishes_only_reports_and_leaves_checkout_alone(tmp_path):
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    seed = _clone(origin, tmp_path / "seed")
    _write(seed, "reports/backtest_latest.json", '{"v": 1}\n')
    _write(seed, "reports/backtest_history.jsonl", '{"w": 1}\n')
    _write(seed, "core/code.py", "A = 1\n")
    _git(seed, "checkout", "-q", "-B", "main")
    _git(seed, "add", ".")
    _git(seed, "commit", "-qm", "seed")
    _git(seed, "push", "-q", "origin", "main")

    vps = _clone(origin, tmp_path / "vps")
    head_before = _git(vps, "rev-parse", "HEAD")

    # origin moves on (conflicting scan/code/history changes), the VPS has staged leftovers and new reports
    _write(seed, "core/code.py", "A = 2\n")
    _write(seed, "reports/backtest_history.jsonl", '{"w": 1}\n{"w": 2}\n')
    _git(seed, "commit", "-qam", "upstream")
    _git(seed, "push", "-q", "origin", "main")
    _write(vps, "core/code.py", "A = 999\n")
    _git(vps, "add", "core/code.py")
    _write(vps, "reports/backtest_latest.json", '{"v": 3}\n')
    _write(vps, "reports/backtest_history.jsonl", '{"w": 1}\n{"w": 3}\n')

    run = subprocess.run(["bash", str(SCRIPT)], env={**os.environ, "STOCKSCOUT_REPO": str(vps)},
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr

    _git(seed, "pull", "-q", "origin", "main")
    assert _git(seed, "show", "--name-only", "--format=", "HEAD").split() == [
        "reports/backtest_history.jsonl", "reports/backtest_latest.json"]
    assert (seed / "core/code.py").read_text() == "A = 2\n"
    assert (seed / "reports/backtest_history.jsonl").read_text() == '{"w": 1}\n{"w": 2}\n{"w": 3}\n'
    assert (seed / "reports/backtest_latest.json").read_text() == '{"v": 3}\n'

    assert _git(vps, "rev-parse", "HEAD") == head_before
    assert _git(vps, "symbolic-ref", "--short", "HEAD").strip() == "main"
    assert (vps / "core/code.py").read_text() == "A = 999\n"
    assert len(_git(vps, "worktree", "list").strip().splitlines()) == 1

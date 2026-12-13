"""The nightly state backup must produce a readable snapshot or fail - never "success" with nothing saved."""
import os
import subprocess
import tarfile
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "backup_state.sh"


def _repo(tmp_path, ledger='{"ticker": "AAA"}\n'):
    repo = tmp_path / "repo"
    (repo / "data" / "trades").mkdir(parents=True)
    (repo / "data" / "outcomes").mkdir()
    if ledger is not None:
        (repo / "data" / "trades" / "executions.jsonl").write_text(ledger)
    (repo / "data" / "outcomes" / "scan_outcomes.jsonl").write_text("{}\n")
    (repo / ".env.trading").write_text("SECRET=1\n")
    return repo


def _run(repo, dest, keep="14"):
    env = {**os.environ, "STOCKSCOUT_REPO": str(repo), "STOCKSCOUT_BACKUP_DIR": str(dest),
           "STOCKSCOUT_BACKUP_KEEP": keep}
    return subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)


def test_snapshot_holds_untracked_records_and_no_secrets(tmp_path):
    dest = tmp_path / "backups"
    run = _run(_repo(tmp_path), dest)  # not a git repository: the script must not depend on git
    assert run.returncode == 0, run.stderr
    [snap] = list(dest.glob("state_*.tgz"))
    names = tarfile.open(snap).getnames()
    assert "data/trades/executions.jsonl" in names and "data/outcomes/scan_outcomes.jsonl" in names
    assert not any(".env" in n for n in names)
    assert (dest.stat().st_mode & 0o077) == 0 and (snap.stat().st_mode & 0o077) == 0


def test_missing_or_broken_ledger_fails_and_leaves_nothing(tmp_path):
    for i, ledger in enumerate((None, "", "not json\n")):
        dest = tmp_path / f"b{i}"
        run = _run(_repo(tmp_path / str(i), ledger), dest)
        assert run.returncode != 0 and "BACKUP FAILED" in run.stderr
        assert not list(dest.glob("*"))


def test_keeps_only_the_newest(tmp_path):
    repo, dest = _repo(tmp_path), tmp_path / "backups"
    for _ in range(3):
        assert _run(repo, dest, keep="2").returncode == 0
        time.sleep(1.1)
    assert len(list(dest.glob("state_*.tgz"))) == 2


def _git(*args):
    return subprocess.run(["git", *map(str, args)], check=True, capture_output=True, text=True).stdout


def test_offsite_push_keeps_history_and_leaves_the_checkout_alone(tmp_path, monkeypatch):
    remote = tmp_path / "private.git"
    _git("init", "-q", "--bare", "-b", "main", remote)
    repo = _repo(tmp_path)
    _git("init", "-q", "-b", "main", repo)
    (repo / "code.py").write_text("x\n")
    _git("-C", repo, "add", "code.py")  # something staged in the trading checkout
    before = _git("-C", repo, "status", "--porcelain")
    monkeypatch.setenv("STOCKSCOUT_BACKUP_REMOTE", str(remote))

    assert _run(repo, tmp_path / "b").returncode == 0
    ledger = repo / "data" / "trades" / "executions.jsonl"
    ledger.write_text(ledger.read_text() + '{"ticker": "BBB"}\n')
    time.sleep(1.1)
    run = _run(repo, tmp_path / "b")
    assert run.returncode == 0, run.stderr

    assert len(_git("-C", remote, "log", "--oneline", "main").splitlines()) == 2
    assert "BBB" in _git("-C", remote, "show", "main:trades/executions.jsonl")
    [snap] = [b for b in _git("-C", remote, "branch", "--format=%(refname:short)").split() if b != "main"]
    assert snap.startswith("snapshot-") and len(_git("-C", remote, "log", "--oneline", snap).splitlines()) == 1
    assert (tmp_path / "b" / "offsite_ok").exists()
    assert _git("-C", repo, "status", "--porcelain").replace("?? data/\n", "") == before.replace("?? data/\n", "")

    # a truncated ledger must not overwrite the good copy
    ledger.write_text('{"ticker": "AAA"}\n')
    time.sleep(1.1)
    run = _run(repo, tmp_path / "b")
    assert run.returncode != 0 and "shrank" in run.stderr
    assert "BBB" in _git("-C", remote, "show", "main:trades/executions.jsonl")


def test_refuses_the_code_repository_as_destination(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    _git("init", "-q", repo)
    _git("-C", repo, "remote", "add", "origin", tmp_path / "code.git")
    monkeypatch.setenv("STOCKSCOUT_BACKUP_REMOTE", str(tmp_path / "code.git"))
    run = _run(repo, tmp_path / "b")
    assert run.returncode != 0 and "code repository" in run.stderr
    assert list((tmp_path / "b").glob("state_*.tgz"))  # the local snapshot is still made

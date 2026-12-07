#!/usr/bin/env bash
# Publish reports/backtest_{latest.json,history.jsonl} to main. Called from
# stockscout-weekly-backtest.service after the replay + summary run.
#
# 2026-12-07 rewrite: the commit is built in a throw-away worktree on top of origin/main, so this job never
# commits, rebases or switches the branch of the trading checkout. The old version ran `git commit` there, which
# also swept in whatever deploys / the pipeline had staged (code, scan files); the push was then rejected, the
# `pull --rebase` conflicted, and the VPS repo stayed in a half-finished rebase (stuck 2026-11-22..12-07).
set -euo pipefail

cd "${STOCKSCOUT_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"

LATEST=reports/backtest_latest.json
HISTORY=reports/backtest_history.jsonl

TMP=$(mktemp -d)
WT="$TMP/wt"
cleanup() {
  git worktree remove --force "$WT" >/dev/null 2>&1 || true
  rm -rf "$TMP"
  git worktree prune >/dev/null 2>&1 || true
}
trap cleanup EXIT

for attempt in 1 2 3; do
  git fetch -q origin main
  git worktree remove --force "$WT" >/dev/null 2>&1 || true
  git worktree add -q --detach "$WT" origin/main
  mkdir -p "$WT/reports"

  [ -f "$LATEST" ] && cp "$LATEST" "$WT/$LATEST"
  if [ -f "$HISTORY" ]; then
    # append-only log: keep everything on origin, add the local lines it does not have yet
    touch "$WT/$HISTORY"
    awk '!seen[$0]++' "$WT/$HISTORY" "$HISTORY" > "$TMP/history"
    cp "$TMP/history" "$WT/$HISTORY"
  fi

  git -C "$WT" add reports
  if git -C "$WT" diff --cached --quiet; then
    echo "commit_backtest_reports: no changes to commit"
    exit 0
  fi
  git -C "$WT" -c user.name="stockscout-vps[bot]" -c user.email="stockscout-vps@noreply.local" \
    commit -q -m "Weekly replay backtest results $(date -u +%Y-%m-%d) [skip ci]"

  if git -C "$WT" push -q origin HEAD:main; then
    echo "commit_backtest_reports: push OK on attempt $attempt"
    # bring the two report files (only them) in the trading checkout up to what was published
    git fetch -q origin main
    git checkout -q origin/main -- "$LATEST" "$HISTORY" || true
    exit 0
  fi
  echo "commit_backtest_reports: push rejected (attempt $attempt), retrying on a fresh origin/main"
done

echo "commit_backtest_reports: push failed after 3 attempts" >&2
exit 1

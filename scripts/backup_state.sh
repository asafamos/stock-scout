#!/usr/bin/env bash
# Nightly snapshot of the trade records (ledger, tracker, scan outcomes) on the VPS.
# Timer: stockscout-state-backup.timer, weekdays 23:00 UTC.
#
# 2026-12-13 rewrite. The old version committed these files and pushed them to a branch of this repository.
# It saved nothing from 2026-05-04 (the files stopped being tracked, so `git diff` never saw a change, and it
# still exited 0), and this repository is public: trade records must never be pushed to it. No git here.
#
# Snapshots stay on this machine (protects against deletion/corruption, NOT against losing the server).
# The off-server copy is pulled to the owner's computer.
set -euo pipefail
umask 077

REPO="${STOCKSCOUT_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
DEST="${STOCKSCOUT_BACKUP_DIR:-$HOME/backups}"
KEEP="${STOCKSCOUT_BACKUP_KEEP:-14}"

cd "$REPO"
fail() { echo "BACKUP FAILED: $*" >&2; exit 1; }

[ -s data/trades/executions.jsonl ] || fail "ledger data/trades/executions.jsonl missing or empty"

ITEMS=()
for p in data/trades data/outcomes data/state/weekly_nav.jsonl data/state/command_audit.jsonl \
         data/state/processed_command_ids.json; do
  if [ -e "$p" ]; then ITEMS+=("$p"); fi
done

mkdir -p "$DEST"
chmod 700 "$DEST"
OUT="$DEST/state_$(date -u +%Y-%m-%d_%H%M%S).tgz"
TMP="$OUT.partial"
trap 'rm -f "$TMP"' EXIT

# tar exits 1 when a file grew while being read; that is fine, the checks below decide
rc=0
tar czf "$TMP" "${ITEMS[@]}" || rc=$?
[ "$rc" -le 1 ] || fail "tar exit $rc"

LIST=$(tar tzf "$TMP") || fail "snapshot cannot be read back"
grep -qx "data/trades/executions.jsonl" <<<"$LIST" || fail "ledger not in the snapshot"
tar xzf "$TMP" -O data/trades/executions.jsonl |
  python3 -c 'import json,sys; rows=[json.loads(l) for l in sys.stdin if l.strip()]; assert rows' \
  || fail "ledger inside the snapshot does not parse"

mv "$TMP" "$OUT"
# shellcheck disable=SC2012  # names are our own timestamps
ls -1 "$DEST"/state_*.tgz | sort -r | tail -n +"$((KEEP + 1))" | while read -r old; do rm -f "$old"; done

echo "Backup OK: $OUT ($(du -h "$OUT" | cut -f1))"

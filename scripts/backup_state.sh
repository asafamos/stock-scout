#!/usr/bin/env bash
# Nightly snapshot of the trade records (ledger, tracker, scan outcomes) on the VPS.
# Timer: stockscout-state-backup.timer, weekdays 23:00 UTC.
#
# Trade records are private: they are never committed in, or pushed to, the code repository.
#
# 1. A verified snapshot stays on this machine (protects against deletion/corruption), keeps the newest 14.
# 2. If STOCKSCOUT_BACKUP_REMOTE is set (a PRIVATE repository), it is also pushed off the server:
#    branch main          the small record files, with history
#    branch snapshot-Mon..  the full snapshot, one commit each, overwritten weekly (bounded size)
#    All git work happens in a temporary directory, never in the trading checkout.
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

REMOTE="${STOCKSCOUT_BACKUP_REMOTE:-}"
[ -n "$REMOTE" ] || exit 0

# never send trade records to this (public) repository, or to a GitHub repository anyone can see
[ "$REMOTE" != "$(git -C "$REPO" remote get-url origin 2>/dev/null || true)" ] || fail "backup remote is the code repository"
if [[ "$REMOTE" =~ github\.com[:/]([^/]+/[^/]+)$ ]]; then
  slug="${BASH_REMATCH[1]%.git}"
  code=$(curl -s -o /dev/null -m 20 -w '%{http_code}' "https://api.github.com/repos/$slug" || true)
  [ "$code" = 404 ] || fail "cannot confirm $slug is private (HTTP $code); nothing pushed"
fi
[ -z "${STOCKSCOUT_BACKUP_KEY:-}" ] ||
  export GIT_SSH_COMMAND="ssh -i $STOCKSCOUT_BACKUP_KEY -o IdentitiesOnly=yes -o BatchMode=yes"

WORK=$(mktemp -d)
trap 'rm -rf "$WORK" "$TMP"' EXIT
who=(-c user.name=stockscout-backup -c user.email=backup@stockscout.local -c commit.gpgsign=false)

# 1. record files, with history
git clone -q "$REMOTE" "$WORK/records" 2>/dev/null || fail "cannot clone the backup repository"
R="$WORK/records"
git -C "$R" checkout -q -B main
old=0
[ ! -f "$R/trades/executions.jsonl" ] || old=$(wc -l < "$R/trades/executions.jsonl")
new=$(wc -l < data/trades/executions.jsonl)
[ "$new" -ge "$old" ] || fail "ledger shrank from $old to $new lines; the remote copy was left as it is"
mkdir -p "$R/trades" "$R/state"
cp data/trades/* "$R/trades/"
for f in data/state/weekly_nav.jsonl data/state/command_audit.jsonl data/state/processed_command_ids.json; do
  if [ -f "$f" ]; then cp "$f" "$R/state/"; fi
done
git -C "$R" add -A
if ! git -C "$R" diff --cached --quiet; then
  git -C "$R" "${who[@]}" commit -q -m "records $(date -u +%Y-%m-%d)"
fi
git -C "$R" push -q origin HEAD:main || fail "push of the record files failed"

# 2. full snapshot: a single commit on a weekday branch
S="$WORK/snapshot"
git init -q "$S"
cp "$OUT" "$S/state.tgz"
git -C "$S" add state.tgz
git -C "$S" "${who[@]}" commit -q -m "snapshot $(date -u +%Y-%m-%d)"
git -C "$S" push -q -f "$REMOTE" "HEAD:refs/heads/snapshot-$(LC_ALL=C date -u +%a)" || fail "push of the snapshot failed"

date -u +%Y-%m-%dT%H:%MZ > "$DEST/offsite_ok"
echo "Off-server backup OK"

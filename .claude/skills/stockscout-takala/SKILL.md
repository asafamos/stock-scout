---
name: stockscout-takala
description: StockScout incident runbook - "יש תקלה", a Telegram or GitHub failure alert, API down / 2FA, missing TRAIL, failed scan, failed systemd unit, stuck git on the VPS.
---

# StockScout incident

Start with a fresh snapshot (read-only):
`ssh -o ConnectTimeout=10 root@87.99.142.12 'bash -s' < ~/StockScout/stock-scout-2/scripts/vps_status.sh`

Order of concern: unprotected position > cannot trade or exit > wrong data > noisy job.

| Symptom | Look at | Known cause / action |
|---|---|---|
| API FAIL, "waiting for two-factor" | `docker logs --tail 25 ibgateway` | Weekly IB re-login. Owner sends `/login` to the Telegram bot and approves in IB Key (before 16:30 Israel). While it is waiting for 2FA the healthcheck does not restart it, so a new push needs `/login`. Do not restart repeatedly (read-only-mode trap). |
| TRAIL MISSING | `journalctl -u stockscout-monitor` | Corporate action cancels orders. Sub-$2k tier: only the TRAIL leg is accepted. Re-place with Telegram `/resubmit TICKER` - it places live orders, so ask the owner first. |
| Unit failed | `journalctl -u <unit> -n 60` | Find the first error, not the last line. |
| Git stuck / detached | `git status` as user stockscout | First, after approval: tar `data reports .env.trading`, `git diff HEAD > patch`, `git branch backup/head HEAD`, `git branch backup/main main`. Then `git rebase --quit && git checkout -f -B main origin/main` (-f drops tracked edits, which are in the patch; untracked runtime files stay). Jobs must not commit in the trading checkout. |
| Scan stale or tiny | pipeline digest, GitHub Actions run | A provider quota or a swallowed checkout error (`2>/dev/null \|\| true`). Check scan metadata universe_count. |
| Silent SELL / P&L mismatch | `data/trades/executions.jsonl` | The ledger is the truth, the tracker is annotation. |

Then: fix the cause, add a test or alert that would have caught it, ask before deploying, verify live. Never print keys or the IB username from logs.

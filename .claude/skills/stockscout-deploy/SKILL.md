---
name: stockscout-deploy
description: Ship a StockScout change to GitHub and the VPS safely - "תעלה לשרת", "deploy", "תעדכן את השרת", or after any code or config fix.
---

# StockScout deploy

**A push to main is already a deploy.** Each pipeline run with a new scan checks out `core/ scripts/ deploy/ ml/ models/` from origin/main on the VPS (deploy/scan_and_trade.sh). So get approval BEFORE pushing those folders, and roll back with a revert on origin/main (a VPS-only rollback gets overwritten). Gate thresholds are frozen: see stockscout-shinui.

1. Tests locally: `STOCKSCOUT_NO_SUPABASE=1 .venv/bin/python -m pytest -q <relevant tests>` (tests/conftest.py stubs Telegram). Outside pytest, blank Telegram env vars do NOT stop messages: core/trading/notifications.py falls back to .streamlit/secrets.toml. Afterwards check `git status` for changed data/ files.
2. Config value changed: update CLAUDE.md, `scripts/check_env_vs_docs.py` EXPECTED and VPS `.env.trading` (back it up) together.
3. Commit only your files; `git pull --rebase --autostash origin main`; push (after approval).
4. VPS, when `systemctl is-active stockscout-pipeline.service` prints `inactive` (`activating` means it is running):
   `cd /home/stockscout/stock-scout-2 && sudo -u stockscout git fetch origin main && sudo -u stockscout git merge --ff-only origin/main`
   It often refuses because the pipeline staged newer files without moving HEAD. Then, for code and scan paths only:
   `sudo -u stockscout git checkout origin/main -- core scripts deploy ml models data/scans` and merge again. Anything else refused: find out why first.
5. Restart long-running services (they keep old modules): core/ or .env.trading -> stockscout-monitor, stockscout-statusbot, stockscout-command-poller; one script only -> its service. Timer jobs pick up changes on the next run. Unit files live as heredocs in deploy/setup_vps.sh.
6. Avoid deploy/safe_pull_to_vps.sh unless needed: it runs `reset --hard` and restarts command-poller, which once replayed stale `pause` commands and halted trading. Before any poller restart check data/state/processed_command_ids.json is not empty, and afterwards check trading is not paused.
7. Verify: status script (every position has a live TRAIL, API OK, no failed units), the new behaviour in the journal, and note the rollback.

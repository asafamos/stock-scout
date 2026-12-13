#!/usr/bin/env bash
# Read-only StockScout health snapshot. Runs ON the VPS:  ssh root@87.99.142.12 'bash -s' < this_file
# Never restarts or trades (its only write is a git fetch). IB is queried with a read-only connection.
cd /home/stockscout/stock-scout-2 || { echo "FAIL: repo not found"; exit 1; }
G="sudo -u stockscout git"

echo "## time";        date -u "+%Y-%m-%d %H:%M UTC (%a)"; TZ=Asia/Jerusalem date "+Israel: %a %H:%M"
echo "## services";    for s in monitor statusbot command-poller; do echo "  $s: $(systemctl is-active stockscout-$s)"; done
echo "failed units:";  systemctl --failed --no-legend | awk '{print "  "$2}' | grep . || echo "  none"
[ -f /var/run/reboot-required ] && echo "reboot required: yes"
df -h / | awk 'NR==2{print "disk used: "$5}'
echo "gateway started: $(docker inspect -f '{{.State.StartedAt}}' ibgateway 2>/dev/null | cut -c1-19)"

B=$(ls -1 /home/stockscout/backups/state_*.tgz 2>/dev/null | sort | tail -1)
if [ -z "$B" ]; then echo "PROBLEM: no state snapshot"; else
  echo "last state snapshot: $(( ($(date +%s) - $(stat -c %Y "$B")) / 3600 ))h ago (runs weekdays 23:00 UTC; >80h is a problem)"; fi

echo "off-server backup: $(cat /home/stockscout/backups/offsite_ok 2>/dev/null || echo never)"

echo "## repo"
$G fetch -q origin main </dev/null 2>/dev/null
[ -d .git/rebase-merge ] && echo "PROBLEM: rebase stuck"
echo "branch: $($G symbolic-ref --short -q HEAD || echo 'DETACHED (problem)')"
echo "code differs from origin/main: $($G diff --name-only origin/main -- core scripts deploy | wc -l | tr -d ' ') files"

echo "## ib (read-only)"
timeout 60 sudo -u stockscout .venv/bin/python - <<'PY' 2>&1 | grep -v -E "ib_insync|^$"
import random
from ib_insync import IB
ib = IB()
try:
    ib.connect("127.0.0.1", 7496, clientId=random.randint(200, 899), timeout=20, readonly=True)
    vals = {r.tag: r.value for r in ib.accountSummary() if r.tag in ("NetLiquidation", "TotalCashValue")}
    print("API OK | NetLiq %s | cash %s" % (vals.get("NetLiquidation"), vals.get("TotalCashValue")))
    ib.reqAllOpenOrders(); ib.sleep(2)
    # only a live SELL trail counts (openTrades also keeps Inactive orders)
    live = [t for t in ib.openTrades() if t.order.orderType == "TRAIL" and t.order.action == "SELL"
            and t.orderStatus.status in ("Submitted", "PreSubmitted")]
    stops = {t.contract.symbol: (t.order.trailingPercent, t.order.totalQuantity) for t in live}
    px = {p.contract.symbol: p for p in ib.portfolio()}
    for p in ib.positions():
        s = p.contract.symbol
        it = px.get(s)
        pnl = "" if not it or not p.avgCost else " %+.1f%%" % ((it.marketPrice / p.avgCost - 1) * 100)
        st = stops.get(s)
        txt = "MISSING" if not st else "%g%%" % st[0] + ("" if st[1] >= p.position else " ONLY %g SHARES" % st[1])
        print("  %-5s x%-3g%s | TRAIL %s" % (s, p.position, pnl, txt))
    ib.disconnect()
except Exception as e:
    print("API FAIL (%s) - run again once; if it repeats, check `docker logs ibgateway` (waiting for 2FA -> owner sends /login)" % type(e).__name__)
PY

echo "## pipeline (last 4)"; tail -4 data/state/pipeline_digest.log 2>/dev/null | cut -c1-200
echo "## coretrend";  cat data/state/coretrend_last_ok.json 2>/dev/null; echo
[ -f data/state/coretrend_disabled.json ] && echo "PROBLEM: coretrend kill file present"
echo "## fills (last 3)"
tail -3 data/trades/executions.jsonl 2>/dev/null | python3 -c 'import sys,json
for l in sys.stdin:
    r=json.loads(l); print("  %s %s %s x%g @%s pnl %s" % (r["time"][:10], r["side"], r["ticker"], r["shares"], r["price"], r.get("realized_pnl")))'
echo "## weekly nav"; tail -3 data/state/weekly_nav.jsonl 2>/dev/null

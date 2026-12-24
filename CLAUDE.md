# StockScout - Project Memory

## Owner
Asaf Amos (asafamos)

## What This Project Does
AI-powered stock recommendation system that scans 3,000+ US stocks using technical analysis (20+ indicators), fundamental scoring, and ML (XGBoost ensemble). Deployed on Streamlit Cloud.

## Live URLs
- **Streamlit App**: https://stock-scout-fm4iuuknxjwjbcg95inbcj.streamlit.app
- **GitHub**: https://github.com/asafamos/stock-scout

## Auto-Trading (IBKR) - Setup Complete as of April 12, 2026
- **Account**: Interactive Brokers, live (account number deliberately not written here: this repository is public)
- **Balance**: ~$977.50 (initial deposit)
- **IB Gateway**: 10.37 on Mac (VPS Docker container upgraded to 10.52.1c on 2026-11-08; 2FA push needs a manual OK click on "IB Key" in the device dialog, see docs/checkpoints_tracker.md), configured with IB API, port 7496 (live)
- **ib_insync**: Installed locally (not in requirements.txt to avoid breaking Streamlit Cloud)
- **Connection tested**: Successfully connects from Mac to IB Gateway

### Trading Config (RECALIBRATED 2026-06-06 on 18,709 Supabase production trades)
**Position sizing (adjusted for ~$867 balance, revised 2026-07-17):**
- Max position size: **$450** (was $400; env `TRADE_MAX_POSITION_SIZE=450` — accommodates $600+ stocks in 1-share bites)
- Max open positions: **3** | Max daily buys: **3** | Max portfolio exposure: **$1350**
  - 2026-07-17 drift fix: `.env.trading` on VPS had `MAX_OPEN_POSITIONS=2` / `MAX_DAILY_BUYS=2` / `MAX_PORTFOLIO_EXPOSURE=900` (silent drift from setup_vps.sh defaults). Restored to 3/3/1350 after 2 days of 0-buy cycles left cash idle. See memory `throughput-drift-jul17.md`.
- min_viable_position_usd: $30 (early-exit candidate loop when cash exhausted)
- **LEGACY RISK BUDGET (2026-12-01, owner-delegated): `TRADE_LEGACY_RISK_BUDGET_PCT=6`.** The sum of `qty × entry × trail%` over open legacy positions must stay ≤ 6 % of NetLiq (`core/trading/risk_budget.py`); a new buy is shrunk to the remaining budget or skipped (notional floor re-applied), and the preflight runs SCAN_ONLY when nothing fits. It only limits NEW buys — existing positions are never touched. Why: after CoreTrend sold QQQM on 2026-12-01 the legacy bot used 69 % of the account on 3 small caps (all stops hit = −11.5 % of NetLiq) although the design assumed CoreTrend ≈ 75 %; evidence for the legacy channel is the weakest (31 closes, PF 0.51, mean −1.09 %/trade, CI −4.0…+1.8 %) and real legacy trades add nothing to P1 (it measures scan outcomes). The 6 % is a default chosen by the assistant on the owner's delegation — the owner can change it (env + EXPECTED + this line together). Rollback `TRADE_LEGACY_RISK_BUDGET_PCT=0`.
- **Cost-aware notional floor (2026-10-06, owner-approved): `TRADE_MIN_POSITION_NOTIONAL_USD=150`.** IBKR caps commission at 1% of trade value, so dust positions ($13–$98) paid ~1%/leg (HNGE/PACS/PATH, Oct 2026). A buy whose `qty×price` (after ALL risk reductions) is below the floor is SKIPPED (`policy.notional_floor_reason`); risk reductions (drawdown half-size, vol, regime) are never overridden upward. `CONFIG.effective_min_position_usd = max(min_viable_position_usd, floor)` is the single definition used by the candidate-loop early stop, the DryCycle alert and `preflight_pipeline.py`. Consequence at ~$827 NetLiq with CoreTrend ≈75%: about ONE legacy position at a time. Rollback `TRADE_MIN_POSITION_NOTIONAL_USD=0`; update the drift EXPECTED together. Plan/evidence: docs/plan_oct2026_costs_and_scan.md.

**⚠️ 2026-07-09 FREEZE: gates below are FROZEN until we have 10-20 new trade closes under this config. See memory `feedback_no_flipflop.md` for framework. Do NOT retune based on more simulated data — that's the anti-pattern that caused MAX_SCORE to flip 4× in a week.**

**Trade GATES (RECALIBRATED 2026-07-09 evening — final freeze state):**
- **SCORE CAP 85 → 99 (2026-10-07, owner-approved, scale-shift fix — NOT a retune):** after the ML decoupling + real-RR scoring the Score scale moved (median 56.6 → 88.7: 40 old scans vs the first fixed scan). On the OLD scale 73–85 held percentiles 93.5–99.5 (the cap only trimmed the extreme ~0.5% tail); on the new scale 85 blocked 79% of rows → 0 eligible of 195 (cap 95: 3, cap 99: 5, no cap: 6; the real binding gate is Confidence=High, 173/195 fail). `TRADE_MAX_SCORE=99` (env + code default + drift EXPECTED). Floor 73 unchanged (non-binding now). Rollback `TRADE_MAX_SCORE=85` + EXPECTED. Caveat: 1 scan on the new scale; revalidate after 10–20 closes. The "85-89 = −0.38%" evidence below is on the OLD scale and does not map.
- Score (OLD-scale history): **73-85** in CONFIG. **2026-07-03 (a9c6645):** runtime uses `max(REGIME_MIN_SCORE+5, CONFIG.min_score)` so CONFIG.min_score_to_trade is the HARD floor. **MAX_SCORE=85** confirmed on 2026-07-09 (commit 75d987b) after brief flip to 97 based on simulated (n=2588). REAL portfolio (n=402) says 85-89=-0.38%, 90-94=-0.48%. Framework: when sim vs real disagree, TRUST REAL. Only revisit when real n≥100 in 85+ range. 2026-09-14 revalidated on Supabase n=402: score 73-80 mean +3.05% WR 67.3%, score 80-85 mean +4.46% WR 70.8% — SWEET SPOT confirmed.
- Fundamental_Score: **≥ 45** (2026-07-09 commit 3f92573, was 40). Fund 40-45=-0.04% (dead zone), 45-50=+5.67% (BEST). Both sim + real agree on monotonic direction.
- ML probability: **0.40-0.60** (was 0.55; raised because bucket 0.55-0.60 = +4.93% mean vs in-window +3.0%). **⚠️ 2026-09-14 drift-restore:** env had silently drifted to `MIN_ML=0.30, MAX_ML=0.45` — 4 of 6 post-freeze losing buys (AAL/FRSH/FTNT/CGAU, all ML 0.36-0.39) passed only because MIN was 0.30 instead of 0.40. Restored to 0.40-0.60 same day. See `deep-investigation-sep14`.
- R:R: **2.5-5.0** (2026-07-09 commit 9ea1174 restored max=5.0 after fresh backtest: RR 5-7 = -3.49% mean, WR 0% (n=18) — DISASTER ZONE). Floor 2.5 stable. **⚠️ 2026-09-14 drift-restore:** env `TRADE_MAX_RR=0` (uncapped) had silently drifted from 5.0 — CGAU rr=3.7 wasn't affected but the drift itself was a spec violation. Restored to 5.0. n=42K sim disagreed (RR 5-7 = +2.40%) but n=13 real inconclusive (p=0.76) — per no-flipflop stays 5.0 until n≥50 real bucket evidence.
- ATR_Pct: **≥ 0.03** (lowered from 0.04 on 2026-06-12; bucket 0.03-0.04 = +2.0% mean, was being excluded. ATR=0 treated as missing data pass-through.)
- **ML DECOUPLED (2026-10-07, owner-approved plan P2-A2): the ML window above is NO LONGER ENFORCED.** `TRADE_ML_GATE_ENABLED=0` (policy.evaluate_static_gates + order_manager pre-filter; risk_manager/dashboard reuse policy) and `ML_IN_DECISIONS=0` (code default in `core/scoring_config.py`: no `ml_delta`/`ML_GATES` penalty-bonus in the Score, no ML bypass of the min-score filter, no ML weight in swing strength / SignalQuality reasons). Why: the ML score's scale shifts with every retrain (monthly median 0.59→0.35→0.45→0.34; gate pass-rate 62% Feb / 47% May / 0.7% Aug) and it adds nothing beyond ATR (Spearman 0.84; walk-forward IC ≤ 0.04). The explicit ATR floor (`ATR_Pct ≥ 0.03`) stays. ML_20d_Prob is still computed/stored for research and the scan-quality monitor. Replay on 40 scans: eligible candidates/scan 0.33 → 0.78 (docs/plan_oct2026_costs_and_scan.md). Rollback: `TRADE_ML_GATE_ENABLED=1` (VPS env) and `ML_IN_DECISIONS=1` (scan env) + drift EXPECTED. The ranker still uses ML as a 20% rank weight (scale-invariant within the pool).
- **P3 data-correctness fixes (2026-10-07, owner-approved "בצע את כל 4"):** (a) the Score now uses the REAL reward/risk — the first scoring pass ran before the RR stage with a placeholder RR=2.0 for every row (25% RR weight was a constant 17.5 pts); `core/pipeline/runner._rescore_with_real_rr` re-scores right after the RR stage (rows with missing/non-positive RR keep their first-pass score; `RR_REAL_IN_SCORE=0` restores the old behaviour); (b) `RS_63d` was 100% NaN (key `RS_63d` vs the function's `rs_63d`, `advanced_filters.py`) — fixed, and `core/pipeline/helpers.py` converts the return DIFFERENCE to a ratio (1+diff) for the dynamic-RR momentum adjustment whose thresholds (1.2/1.0/0.8) are ratio-style; (c) sector synonyms (`core/trading/sector_labels.py`): `blocked_sectors_list` is expanded with unambiguous provider synonyms (Consumer Staples=Consumer Defensive, Materials=Basic Materials, Financial=Financial Services, ...) and the per-sector cap compares canonical sectors — `Communication` vs `Communication Services` is deliberately NOT unified (owner policy decision pending); (d) yfinance `debtToEquity` is a percent → divided by 100 at ingestion (fundamental scoring expects a ratio; 77% of scan rows carried a percent-like value, mean Fundamental_Score +7.6 pts after the fix). Before/after replay on the 6 latest scans with all fixes: eligible set VG,ZM stable (one scan lost SLDE, another gained UMC). Evidence: docs/plan_oct2026_costs_and_scan.md.
- Min confidence: High. 2026-07-03 FIX (commit 281b74c) — CONFIG is now HARD floor. Regime relax (High→Medium in bullish) is opt-in via `TRADE_CONFIDENCE_REGIME_RELAX=1`. Default disabled. Note: gate reads `SignalQuality` field, NOT `ML_Confidence_Status` — separate metrics, latter shown in status but not enforced.
- Min reliability: 50

**Blocked sectors (6, REVISED 2026-07-17 — real data trumps sim):**
- BLOCKED: Consumer Defensive (-3.13% p=0.006, n=22), Utilities (+0.88% borderline, kept), Communication (no real data, kept as precaution), Materials (-1.23% n=8, weak), **Basic Materials** (-0.80% n=28, weak), Real Estate (+1.08% n=15, borderline).
- **⚠️ 2026-09-14 drift-restore:** Basic Materials had silently drifted OUT of `TRADE_BLOCKED_SECTORS` env, letting CGAU (Basic Materials, sector-blocked here) pass gates and lose -$16 on Sep 8. Restored to env same day. See `deep-investigation-sep14`. The `Materials` and `Basic Materials` labels are BOTH kept in the block list because Yahoo/FMP/Finviz label the same GICS sector differently across sources.
- **UNBLOCKED 2026-07-17: Energy (+3.07% p<0.001 n=70)** — was blocked from stale sim (-1.59% n=304). Real data flips: 402 REAL Supabase positions Mar-Jun 2026 show Energy = 65.7% win rate. Per no-flipflop framework: TRUST REAL when sim disagrees.
- **UNBLOCKED 2026-07-17: Financial (+3.05% p=0.062 n=6)** — small n but positive; previously blocked as ambiguous.
- Previous unblocks kept: Consumer Cyclical, Financial Services.
- Top real performers (n=402 Supabase): **Energy +3.07% (NEW)**, Industrials +2.53% (n=53), Technology +1.95% (n=46), Communication Services +2.25% (n=26).

**Drawdown breaker (2-stage, 2026-09-29, owner decision):** realized DD (ledger, vs equity at peak) ≥ `MAX_DRAWDOWN_PCT`=10% → new buys at half size (`DRAWDOWN_SIZE_MULT`=0.5); ≥ `MAX_DRAWDOWN_HALT_PCT`=25% → no new buys. Was a single hard 10% stop that could never release (dead code until 2026-09-29, then revived and blocked everything at DD 16%). A deposit shrinks the DD % automatically.

**Blocked regimes: PANIC only** (CORRECTION removed — data showed +5.48%/55% WR, mean-reversion edge)
**Reduce_regimes: DISTRIBUTION** (half-size)

**Trail (RECALIBRATED 2026-06-10 on real-OHLC simulation of 512 trades — FROZEN per memory `calibration-freeze` + `data-driven-gates-jun24`):**
- **Initial trail: 9.0%** (was 5.5%) — absorbs intraday noise during days 1-7
- **At day 7: tightens automatically to 5.5%** via `_time_tighten_stops` in monitor
- 3.0% defensive (CORRECTION/BEARISH/PANIC/DISTRIBUTION)
- ATR floor 0.9×, regime mult (UP=1.20, SIDEWAYS=1.00, DISTRIBUTION=0.85, defensive=0.70)
- Then standard RATCHET tightens further as profit accumulates (T0 +10% → 5%, T1 +14% → 4.5%, T2 +22% → 3.5%, T3 +30% → 2.5%)
- Ratchet is idempotent (only tightens, never loosens — enforced by N4 guard in `modify_trailing_pct`)
- **DEFERRED (do NOT deploy without freeze exit)**: T-early tier at +5% peak, and T0 threshold drop to +7% (pipeline-deep-dive-jun26 suggestion). Both require 15-20 new closes as validation before deployment.
- **⚠️ 2026-09-14 drift-restore:** env had silently deployed `TRADE_RATCHET_T0_GAIN=7.0` — the exact "DO NOT DEPLOY without freeze exit" change above. Restored to 10.0. See `deep-investigation-sep14`.
- Reasoning: postmortem on 12 trail-fired losers showed 9/12 (75%) recovered above ENTRY within 14 days. The 5.5% trail was firing on natural intraday noise. Real-OHLC backtest: 5.5%+0d=-1.73%/trade OOS; 9%+0d=+0.42%; 9%→5.5% at day 7=+1.26% (chosen).
- Env: TRADE_MIN_INITIAL_TRAIL_PCT, TRADE_TIME_TIGHTEN_ENABLED, TRADE_TIME_TIGHTEN_DAYS, TRADE_TIME_TIGHTEN_TARGET_PCT

**EXIT PROFILE CANARY (2026-09-29, owner-approved): `TRADE_EXIT_PROFILE=atr_wide` (code default `legacy`).** New buys only: initial trail = clip(4×ATR%, 8, 20)% (the legacy trail was pinned at 9% and its ATR term was inert — scan `ATR_Pct` is a fraction), size shrunk so a full initial-trail loss ≤ 4% of NetLiq, LMT target pushed to +60% (no cap), time exit 42 calendar days (earnings-aware cap still applies), and the monitor's day-7 tighten / profit ratchet / partial-profit skip these positions (`exit_profile` field in the tracker). Evidence: offline paired study vs the legacy exit (+1.45pp/trade, CI lo +0.95, worse-in-every-year for legacy) — see `core/trading/exit_profile.py`, `core/trading/exit_sim.py`, `docs/shadow_selector_prereg.md` Addendum B. Forward check = shadow exit report; roll back with `TRADE_EXIT_PROFILE=legacy` (existing positions keep whatever they were opened with). Update the drift-detector EXPECTED together with this line.

**V2 SLEEVE — PAUSED 2026-09-30 (kill-switch file `data/state/v2_sleeve_disabled.json` on the VPS; env flag still `TRADE_V2_SLEEVE=1` so the drift-detector stays quiet). WHY: a survivorship-reduced backtest (5,129 point-in-time symbols incl. delisted, `scripts/research/`) shows S3 is no better than random (CAGR −0.4% vs −0.3%; −12% with the live earnings rules; SPY +15.8%); the earlier +17–22% was survivorship/path noise. Re-enable only by deleting the file after the owner decides. Original description (owner-approved, went live 2026-09-30):**: a separate, bounded channel that trades the volatility + small-size tilt (rule S3_v1, `core/trading/v2_selector.py`) — the only signal that beat SPY offline (+3.7% excess, t 2.1, survivorship-inflated, negative in 2021-22). Runs at 09:31 ET (`stockscout-v2-sleeve.timer` → `deploy/v2_sleeve.sh`) from the PRIOR close's scan read from origin/main (next-open protocol, no 55-min scan lag); max 1 open sleeve position; always the atr_wide exit + 4%-of-NetLiq risk cap; skips the legacy Score/ML/RR/fund windows but keeps every safety gate (`can_open_position(sleeve="v2")`); ±6% gap/slippage guard vs the signal close; self-stops (`data/state/v2_sleeve_disabled.json`) at cumulative realized loss ≥ $100 (n≥3) or mean < −2% after 15 closes (loosened 2026-09-30 from $60/10: the tighter stop fired in ~25% of historical starts and cut off the rare big winners). Legacy gates/pipelines are untouched (no tuning). Forward measurement = shadow arm S3 (prereg Addendum C). Rollback = `TRADE_V2_SLEEVE=0` in VPS `.env.trading` AND flip the drift EXPECTED value + this line together (an open sleeve position keeps its exit profile).

**CORETREND (2026-10-02, LIVE since the owner set `TRADE_CORETREND=1` on the VPS; code default OFF; first buy 2 QQQM @ $309.715 on 2026-10-02 13:45 UTC with a 30% TRAIL, LMT leg rejected by the sub-$2k tier as expected; drift EXPECTED updated together):** the strategy the evidence supports — hold QQQM (Nasdaq-100) while QQQ's month-end close > its 10-month SMA of month-end closes, else IEF (bond ETF); decided on the last trading day of each month, executed from the next session (09:45 ET timer `stockscout-coretrend.timer`, idempotent daily reconcile, one phase per run: SELL the wrong instrument via TRAIL-modify, BUY the right one on a later run after settlement). 2-3 trades/year. Evidence: `scripts/research/beat_spy_search.py` — beat SPY in BOTH 2005-15 and 2016-26 (QQQ 10m-trend→IEF: 8.1% vs 7.0%, 15.2% vs 14.8%, maxDD −22.6% vs −23.9%) but 20 strategies were tried and QQQ is a mega-cap-growth bet: moderate confidence, edge over SPY small, expect ≈ market-like returns with its own drawdowns. Safety: whole shares, cash-bounded (no margin), 25$ reserve, wide 30% protective TRAIL on every buy (also the exit handle), trade lock, no open-BUY dup, kill file `data/state/coretrend_disabled.json`. Month-end alert: `stockscout-coretrend-alert.timer`. **Same-day retry (2026-10-19):** `stockscout-coretrend-retry.timer` at 11:45 ET runs `scripts.run_coretrend --retry`, which exits at once if today's first run completed cleanly (marker `data/state/coretrend_last_ok.json`, written only after a live no-op or fully successful actions), so it never repeats a phase (SELL today / BUY after settlement); it exists because the IB weekly 2FA outage made the 09:45 run fail (Oct 19: gateway waited for approval 04:00-13:48 UTC). ETFs are in the ignore-list so the legacy bot does not count them. Code: `core/trading/coretrend.py`, `coretrend_exec.py`, `scripts/run_coretrend.py`, `scripts/coretrend_paper.py`.

**BREAK_EVEN: DISABLED** (backtest showed net -$74.81/$1k/trade — was a bad anecdote-based feature)

**DAY-N MOMENTUM KILL: DISABLED** (2026-08-13, `TRADE_DAY_N_KILL_ENABLED=0`)
- Was enabled 2026-07-17 (see below); disabled 2026-08-13 due to spam / conflict with sub-$2k tier standalone-SELL rejection (Error 201).
- Reactivation gated on: NetLiq ≥ $2000 (sub-$2k tier lifts standalone-SELL restriction) AND revalidation on ≥10 fresh closes.
- Design rule (kept for reference — was): if position age ≥ 2 days AND peak_gain_pct < 5% → force sell.
- Simulated on 16 real closed trades with Polygon 1-min bars: baseline -$50 → with kill +$30 (delta +$80). Real ledger was -$95 → sim projects +$30 (delta +$125).
- Fires ONCE per position (marks `day_n_kill_fired_at`)
- Rationale: losers mean hold 5.2d vs winners 8.9d; 7/10 real losers exited by day 4 with peaks +0-4%. No trail can catch these — momentum-selection layer needed.
- Small sample (n=16) → env kill-switch: `TRADE_DAY_N_KILL_ENABLED=0` to disable, `TRADE_DAY_N_KILL_CUTOFF_DAYS=X`, `TRADE_DAY_N_KILL_MIN_GAIN_PCT=X` to tune.

**ANALYST PT VETO (HARD, current default):**
- Rule: if analyst_mean_PT < current_price AND n_analysts ≥ 3 → SKIP the trade (in `order_manager._cap_target_with_analysts`)
- Env: `TRADE_ANALYST_VETO_OVERVALUED=1` (default). Set to 0 for SOFT mode (still buys, caps target at max(analyst_high, current × 1.06))
- **Data gap**: analyst PT NOT saved to scan_outcomes — impossible to backtest currently. yfinance query at scan time is too slow for full backtest (200+ tickers → 2min+ timeout).
- Code author's own note (order_manager.py:141-147): "systematically rejects the strongest MOMENTUM names — they often run ABOVE slow-to-update analyst targets, and we VALIDATED (out-of-time corr +0.22) that our score predicts returns regardless of analyst PT."
- **Real observed impact 2026-07-17**: 3 straight zero-buy scan cycles due to this + volume_surge gates. Not a bug — the system rejecting overvalued names is by design. If we want to unblock, flip env flag (reversible in seconds). NOT flipped as of 2026-07-17 (no historical evidence either way).
- **TODO to fix data gap**: modify `scripts/track_scan_outcomes.py` to fetch + save analyst PT with each recorded candidate. Then after 1-2 months of collection, backtest whether veto helps or hurts. NOT yet done.

**Selection ranking weights (REBALANCED 2026-06-26 + ELITE + SPEC + CHAMPION bonus):**
- **Fundamental: 25%** (NEW 2026-06-26 — corr +0.117 SIG, top-3 by fund alone = +8.98%)
- **RR: 30%** (was 40%, then 30% after 26/6)
- **ML: 20%** (was 25%)
- **ATR: 10%** (was 15%)
- **Technical: 5%** (NEW 2026-06-26 — top-3 by tech alone = +6.72%)
- **ELITE bonus: 5%** (NEW 2026-07-03 — mask ×1 if fund≥45 AND tech≥60 AND vs<1.0. ELITE cohort in backtest = +10.69% mean, WR 85%)
- **SPEC bonus: 5%** (NEW 2026-07-17 — mask ×1 if Risk_Level=speculative. Real Supabase n=80: +3.98% p<0.001 vs core +0.33% p=0.426. Delta +$3.65/trade. Env kill: TRADE_SPEC_BONUS_WEIGHT=0)
- **SECTOR CHAMPION bonus: 5%** (NEW 2026-07-21 — mask ×1 if (sector, score) matches a strong cohort. Real Supabase n=402: Energy 70-85 (n=49, WR 74-79%, mean +2.9 to +5.2%), Technology 70-85 (n=25, WR 70-75%, mean +3.9 to +6.0%), Healthcare 70-75 (n=13, WR 84.6%, mean +2.69%). Env kill: TRADE_SECTOR_CHAMPION_WEIGHT=0. See core/trading/sector_champion.py.)
- Score: 0% (was 5%, anti-predictive at ranker level even though it's the gate floor)
- Volume_surge INVERTED: 5% (2026-07-03 — corr -0.117 SIG within window)
- Sector momentum: 5% | Insider boost: 5% | SPY momentum: 5% when available

**BUY ALERT ENHANCEMENT (NEW 2026-07-21):**
- Header shows 🏆 CHAMPION / 💎 ELITE / 💎🏆 ELITE+CHAMPION when cohorts match
- New `Cohort:` line displays historical n/WR/mean from real Supabase closes
- ML deadzone warning downgraded to `(mid)` when in Champion cohort
- Motivation: prior alerts over-emphasized weaknesses (e.g. "ML deadzone") without showing empirical STRENGTH from historical cohort match. VG buy (2026-07-21) triggered this — 91% WR cohort was invisible while ML flag was prominent.

### Trading Architecture
- `core/trading/policy.py` - **Single source of truth for buy gates + execution preview.**
  Both `risk_manager.can_open_position` (production) and `streamlit_components.evaluate_scan_row_for_buy` (dashboard preview) call into `evaluate_static_gates()`. Also `compute_execution_preview()` mirrors `_execute_single`'s price/stop/target/trail derivation.
- `core/trading/ibkr_client.py` - IB connection + OCA bracket orders. All Stock contracts routed through `_ib_symbol()` → `policy.normalize_ticker_for_ib()` (BRK.B → BRK B).
- `core/trading/order_manager.py` - Scan → filter → risk check → execute → track. **Tracker write BEFORE notify_buy** (Telegram BUY always backed by audit row). Pre-filter parity with SSOT (added 2026-06-06: ML window, RR window, ATR floor).
- `core/trading/position_tracker.py` - JSON-backed position tracking. `drop_metadata()` is the ledger-mode close path (no P&L fabrication).
- `core/trading/risk_manager.py` - Pre-trade validation. Calls policy.evaluate_static_gates as defense-in-depth.
- `core/trading/notifications.py` - Telegram alerts
- `core/trading/config.py` - All settings (override via TRADE_* env vars). All gate thresholds read FROM here — never hardcoded.
- **`core/trading/ledger.py` (NEW 2026-06-04)** - Event-sourced ledger. `executions.jsonl` idempotent by IB execId. Realized P&L from `commissionReport.realizedPNL` (net of fees, reconciles to NetLiq by construction). **THE source of truth** for closed-trade accounting — replaced the buggy trade_log-based path.
- `scripts/run_auto_trade.py` - CLI entry point
- `scripts/monitor_positions.py` - Position monitoring daemon (ingests ledger fills each cycle in ledger mode)
- `scripts/migrate_ledger.py` - ONE-TIME baseline anchor. Run after deploying ledger code; sets `pre_ledger_realized` so `/pnl` reconciliation reads Δ≈0.

### CRITICAL ARCHITECTURE LAYERS (do NOT confuse)
- **IB is the source of truth** for: positions, NetLiq, executions, realized P&L (via ledger)
- **The ledger (executions.jsonl)** is the source of truth for: per-execution realized P&L, win/loss record
- **The tracker (open_positions.json)** is the metadata annotation layer — NO P&L authority
- **The legacy trade_log.json** has pre-cutover history with phantom data. Do NOT compute lifetime P&L from it.
- **Lifetime realized = NetLiq − starting_capital − open_unrealized** (account-truth identity)
- See `docs/architecture_ledger.md` for full spec.

### Safety: DRY_RUN=True by default, requires explicit override for live trading
**Reversibility of recent changes:** all gates env-overridable (TRADE_MIN_SCORE, TRADE_MIN_ML_PROB, TRADE_MAX_ML_PROB, TRADE_MIN_RR, TRADE_MAX_RR, TRADE_MIN_ATR_PCT, TRADE_BLOCKED_SECTORS, TRADE_BLOCKED_REGIMES, TRADE_BREAK_EVEN_ENABLED, TRADE_LEDGER_ENABLED, TRADE_DAY_N_KILL_ENABLED, TRADE_SPEC_BONUS_WEIGHT, TRADE_ANALYST_VETO_OVERVALUED). Selection weights live in `order_manager.py` (need code change to revert).

### Env vars discovered in the 2026-09-14 drift audit (documented here so drift-detector is authoritative)
- `TRADE_ADAPTIVE_EDGES_APPLY=1` — turns on `sector_champion.py`'s adaptive-cohort overlay on the ranker bonus. Not a gate bypass — see the "Adaptive Edges overlay" section above.
- `TRADE_ADAPTIVE_ML_ENABLED=1` — turns on the adaptive-ML gate relaxation (streak-based auto-loosen of `min_ml_prob` after N dry cycles, then reset on buy). Freeze-safe: relaxation floor is bounded by `adaptive_ml_relaxed_floor`.
- `TRADE_MAX_SECTOR_POSITIONS=2` — cap of concurrent positions per sector (portfolio-level diversification guard).
- `TRADE_MAX_VOLUME_SURGE=1.5` — cap the volume_surge feature at scoring time (prevents extreme squeezes from over-weighting the ranker).
- `TRADE_THROTTLE_MODE=expectancy` — LEGACY, no longer read (the rolling-window throttle was replaced 2026-09-29 by `core/trading/performance_guard.py`; kept in `.env.trading` so the drift-detector stays quiet).
- `TRADE_PERF_GUARD_MODE=alert|size|off` (default alert) — performance guard: 30-trade window (min 20), `degraded` only when mean + 1.645·SE < 0; NEVER halts; `size` mode halves size while degraded; Telegram on level change. Replaced the throttle because on 402 real closes it tripped by chance ~15%/window, had no predictive power at decision time, and could lock trading permanently.
- `TRADE_STARTING_CAPITAL=977.50` — persisted starting NetLiq for the "lifetime realized = NetLiq − starting_capital − open_unrealized" identity in `/pnl`.
- `TRADE_MAX_DAILY_LOSS_PCT=5.0`, `TRADE_MAX_SLIPPAGE_PCT=3.0`, `TRADE_LEDGER_ENABLED=1`, `TRADE_PAPER_MODE=0`, `TRADE_AUTO_CONFIRM=1` — operational knobs. Documented in [[deep-investigation-sep14]] Phase 7.

**Drift detector** (`scripts/check_env_vs_docs.py`, systemd timer `stockscout-drift-check.timer` daily 06:15 UTC): compares `.env.trading` against an `EXPECTED` dict at top of the script. **When you change any of the values above intentionally, update BOTH this doc AND the EXPECTED dict together** — otherwise the drift-detector will Telegram-alert until reconciled.

**DRY_RUN safety (fixed 2026-07-17):**
- `_execute_single` returns early on DRY_RUN → no tracker write, no notify_buy (prevents phantom positions blocking real slots)
- `notify_buy` prepends `[DRY] ` tag when TRADE_DRY_RUN=1 (prevents Telegram confusion)
- Incident that triggered these fixes: verify-only DRY_RUN added MRX to tracker with order_ids=0, blocked a real trading slot until manual reset.

**Healthcheck auto-heal (fixed 2026-07-17):**
- `deploy/healthcheck.sh` detects stuck monitor (snapshot > 660s old) and Telegram-alerts "Auto-recovered: pkill -KILL + systemctl restart".
- **PRIOR BUG**: alert said "Auto-recovered" but sudo commands SILENTLY FAILED — `stockscout` user was not in sudoers. Real behavior: monitor stayed stuck; only 0-position luck prevented incident.
- Fixed by adding `/etc/sudoers.d/stockscout` with NOPASSWD for exactly: `pkill -KILL -u stockscout -f monitor_positions`, `systemctl restart stockscout-monitor{,.service}`, `systemctl restart stockscout-statusbot{,.service}`. Verified live: systemctl restart worked without password.
- Incident that revealed this: 2026-07-17 17:30 STALE alert during quiet 0-position window (safe, but auto-heal fake).

### Data Collection Status (as of 2026-07-17)
**Collected (backtestable):**
- `data/trades/executions.jsonl` — IB fills, ledger source of truth (34 fills through 2026-07-17)
- `data/trades/open_positions.json` — tracker (currently cleaned to match IB; may drift if monitor's reconcile misses a sale — historical drift observed with TEO 7/16)
- `data/outcomes/scan_outcomes.jsonl` — 2990 scan candidates with market context, scores, ML prob, fund/tech, RSI, ATR, volume_surge, sector. Resolved with return_5/10/20d.
- Supabase `portfolio_positions` — 402 closed positions with realized return, peak, exit_reason, sector, final_score, risk_class (but recommendation_id + scan_id fields are EMPTY — can't join to features)
- Supabase `scan_recommendations` — has full feature set but historical coverage very sparse (only 2 of our 16 recent trades matched)
- Local `data/scans/*.parquet` — 111 scan snapshots (each ~130 columns of features)
- Local `data/stockscout.duckdb` — 334 recs+outcomes rows but mostly early test data

**Data GAPS (would improve future backtests):**
- Analyst PT snapshot at scan/trade time — currently fetched live from yfinance, never persisted. Blocks `TRADE_ANALYST_VETO_OVERVALUED` backtest.
- Intraday peak per closed position — currently reconstructed on-demand via Polygon 1-min bars (rate-limited 5/min = ~4min per 20 tickers). Blocks fast peak-giveback tuning.
- Peak timing (hours from entry to peak) — has to be pulled fresh each analysis.
- Supabase `portfolio_positions.recommendation_id` + `.scan_id` fields are empty for all rows — breaks joins to feature-rich `scan_recommendations`.

### API Keys (for reference)
Local `.env` has all 10 provider keys (FMP, POLYGON, FINNHUB, TIINGO, ALPHA_VANTAGE, EODHD, SIMFIN, NASDAQ, MARKETSTACK, OPENAI). Same keys in GH secrets for CI scans. VPS `.env.trading` has ONLY `FMP_API_KEY` + `FINNHUB_API_KEY` (added 2026-09-29 for real-time pre-buy/exit quotes; the VPS still does NOT scan). FMP legacy `/api/v3/historical-chart/1min` deprecated 2026-07 → use `/stable/historical-chart/1min?symbol=X`. Polygon 1-min via `/v2/aggs/ticker/X/range/1/minute/from/to`.

## Telegram Bot
- Bot name: StockScout Alerts (@stockscout_asaf_bot)
- Token & Chat ID: stored in GitHub Secrets + .streamlit/secrets.toml (NEVER in code)
- Connected and working since April 8, 2026
- Sends: buy alerts, sell alerts, errors, scan summaries, daily summaries
- Config via: TRADE_TELEGRAM_TOKEN and TRADE_TELEGRAM_CHAT_ID env vars

## Automation
- **GitHub Actions**: scans are dispatched by the VPS pipeline (3x weekday) plus one timed scan (13:30 UTC cron, GitHub often delays it by hours), nightly outcome tracking, weekly ML retraining + backtest
- **10AM scan** triggers auto-trade DRY RUN → sends Telegram alerts showing what it WOULD buy
- **Both scans (GH Actions + Streamlit)** save to Supabase with user_id=stockscout_owner
- **VPS deploy script**: `deploy/setup_vps.sh` for Ubuntu VPS (~$5/month) - NOT YET DEPLOYED
- **Next step**: Run first LIVE trade from Mac → then move to VPS for 24/7 operation
- **Scan loading**: order_manager auto-picks the most recent scan file (GH Actions parquet or Streamlit JSON) by modification time

### Data providers + notifications (2026-12-01)
- **FMP: no further spend until there is evidence of an edge** (plan limit exhausted 2026-11-13, now free-tier restrictions). Its former exclusive consumer, the F1 collector, was CLOSED on 2026-12-01 together with F2. Scans: universe from the yfinance screener, fundamentals Finnhub + yfinance, ETF/VIX from yfinance; alpha/eodhd/simfin fundamentals off (`FUND_DISABLED_DEFAULT`). VPS quotes: Finnhub (`LIVE_QUOTE_FMP=1` to add FMP). CoreTrend: FMP then yfinance.
- **Local test runs MUST set `STOCKSCOUT_NO_SUPABASE=1`** — overriding SUPABASE_URL is not enough (secrets.toml wins).
- Telegram: routine pipeline messages are digested into the end-of-day summary; `TELEGRAM_VERBOSE=1` restores per-step messages.
- Provider health: `python -m scripts.provider_benchmark`; FMP usage: `python -m scripts.fmp_usage_report`.

### VPS Pipeline schedule (3x weekday, documented rationale in stockscout-pipeline.timer)
- **13:30 UTC / 09:30 ET / 16:30 IL** — Pipeline #1 (MARKET OPEN, overnight news reactions)
- **15:00 UTC / 11:00 ET / 18:00 IL** — Pipeline #2 (OPENING RANGE BREAKOUT, highest-edge swing window)
- **13:30 ET (18:30 UTC winter / 17:30 summer; 20:30 IL)** — Pipeline #3 (AFTERNOON; **moved 2026-11-13 from 15:15 ET**: a ~50-56 min scan finished after the 16:00 close, so that slot could never buy. The timers are in America/New_York time, so the UTC clock times above are the summer ones; winter = +1 h).
- Each pipeline: (1) preflight capacity check → (2) trigger GH Actions scan via repository_dispatch → (3) poll for new parquet (30s cadence, 150min max) → (4) run auto-trade → (5) record outcomes.

### Pipeline efficiency + smart-retry (NEW 2026-07-23)
- **Preflight skip (task #143)**: `scripts/preflight_pipeline.py` runs BEFORE GH Actions dispatch. If `n_positions >= MAX_OPEN_POSITIONS` OR `cash < min_viable_position_usd` → skip entire scan (saves ~45min compute × wasted-empty run). Kill switch: `TRADE_SKIP_WHEN_FULL=0`. If IB unreachable → PROCEED conservatively.
- **Immediate re-eval after adaptive activation (task #144)**: when `_record_adaptive_outcome` newly-activates a relax flag (confidence or analyst_pt), the current run recursively retries `execute_recommendations(_adaptive_retry=True)` on the SAME scan_df. This catches candidates the just-relaxed gate would allow WITHOUT waiting 1-4h for the next pipeline. Max 1 retry per invocation (loop protection). See `core/trading/order_manager.py:execute_recommendations`.

### Adaptive Edges overlay (2026-09-14 documented — feature was silent before)
- **`scripts/compute_adaptive_edges.py`** runs nightly 04:00 UTC, reads
  `data/outcomes/scan_outcomes.jsonl` (rolling 90d, ~42K records post-recovery)
  and produces `data/adaptive/current_edges.json` with: (a) **champions**
  (score×sector cohorts WR≥55%, mean≥2%, p<0.05), (b) **sector auto-blocks**
  (mean_ret<-1%, n≥100), (c) **optimal ML window**, (d) **recommended RR cap**.
- **`sector_champion.py`** loads this file when `TRADE_ADAPTIVE_EDGES_APPLY=1`
  and overlays the champion bonus in the ranker.
- **⚠️ NOT AUTHORITATIVE**: adaptive edges are a *ranking signal* and
  *watchlist for CONFIG* — they do NOT override CONFIG gates. Blocked sectors
  in CONFIG stay blocked even if the adaptive block list is shorter. RR cap
  in CONFIG stays enforced even if adaptive recommends higher. Champion bonus
  is additive to ranker weight, not a gate bypass.
- **2026-09-14 fix (deep-investigation-sep14 Phase 1)**: `_load_records`
  now treats an empty active file as missing so the recovered-file fallback
  activates (previously silent-zeroed after Aug 24 recovery). Also fixed the
  same pattern in `weekly_followup_audit.py`.
- **2026-09-14 drift-detection installed**: `scripts/check_env_vs_docs.py`
  compares `.env.trading` against the frozen values documented above; run
  daily by a systemd timer, alerts on divergence via Telegram.

### Adaptive RR gate (NEW 2026-07-23 EOD, task #145)
- Extends adaptive to the RR gate — same pattern as Confidence/Analyst PT.
- After N=3 consecutive dry cycles blocked by RR filter, relax `min_rr_to_trade` from 2.5 to 2.0 for the next cycle.
- Env: `ADAPTIVE_GATES_RR_THRESHOLD=3`, `ADAPTIVE_RR_RELAXED_FLOOR=2.0`.
- **PATCHED 3 RR CHECK SITES** (critical for consistency): pre-filter in `_filter_candidates`, SSOT `policy.evaluate_static_gates`, defense-in-depth `risk_manager.can_open_position`. Missing any one → silent asymmetry.
- Motivation: 2026-07-23 all 3 pipelines dry (Confidence + then RR blocked). MODERATE_UP + VIX 12 produces candidates with RR 1.7-2.2 — all rejected by 2.5 floor. Adaptive RR closed the gap. **Same day it deployed → 2 LIVE buys (DELL, PACS)** in the closing 5 min.

## How to Run Auto-Trade (Manual from Mac)
```bash
# 1. Open IB Gateway 10.37 → Log in (Live Trading, IB API)
# 2. DRY RUN first:
cd ~/StockScout/stock-scout-2
.venv/bin/python -m scripts.run_auto_trade
# 3. LIVE (requires typed "CONFIRM LIVE"):
TRADE_DRY_RUN=0 .venv/bin/python -m scripts.run_auto_trade
# 4. Monitor positions:
.venv/bin/python -m scripts.monitor_positions --daemon
```

## Important Notes
- OCA bracket orders (trailing stop + limit sell) live on IB servers - no Mac dependency
- Target date exits require monitor_positions daemon (Mac or VPS must be running)
- System correctly abstains from buying when market regime is NEUTRAL (lower scores)
- Scans and auto-trade are identical between GH Actions and Streamlit (same pipeline, same save)
- Streamlit Cloud scans can get stuck on long runs (Streamlit reruns kill them) - GH Actions is more reliable

## Known Issues (Fixed on April 12, 2026)
- Streamlit scan freezing at 30-80%: added timeouts to as_completed() loops
- Streamlit scan completes but results not saved: moved Supabase save to immediately after pipeline completion (was 400 lines later, Streamlit rerun killed it before reaching save)
- Streamlit scan crash on Python 3.13: added .python-version=3.11 (KeyError: 'core.indicators')
- GitHub Actions scans cancelled at 45min: increased timeout to 90min
- GitHub Actions missing 5 API keys: added EODHD, SIMFIN, NASDAQ, MARKETSTACK, Telegram
- GitHub Actions overlapping scans: added concurrency group
- Telegram token exposed in CLAUDE.md: removed, token revoked and replaced
- ib_insync removed from requirements.txt to not break Streamlit Cloud deployment
- Git pushes during Streamlit scan kill the scan: avoid pushing while scan runs
- GitHub Actions scan not saving to Supabase: switched to core.scan_io.save_scan (same as Streamlit)
- GitHub Actions final save crash on Fundamental_Breakdown column: added object-to-string conversion
- GitHub Actions scanned 3000 instead of 2000: fixed default in core/config.py

## Tech Stack
- Python 3.11, Streamlit, XGBoost, scikit-learn, pandas
- 10 data providers with fallback (Yahoo, Alpha Vantage, Finnhub, Polygon, Tiingo, FMP, etc.)
- DuckDB for analytics, JSON for position tracking

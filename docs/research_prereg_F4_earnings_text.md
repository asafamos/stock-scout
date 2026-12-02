# PREREG F4 — Does an LLM reading the TEXT of earnings releases predict drift that numbers alone do not? (APPROVED by the owner 2026-10-29, committed before the first event is collected; every event it uses occurs AFTER this commit)

Why this and not another numeric signal: H1–H6 and the small-cap/PEAD scan (docs/what_we_tried.md) show that public numeric signals are priced or untradable at our size. The one information channel not yet tested is
unstructured text read at scale: guidance wording, tone, risk language, one-off items in an earnings release. A language model can do that for hundreds of releases per season; a numeric rule cannot.
Why event-level and forward-only: F2 gives ~15 picks per week (verdict ~Apr 2027). One earnings season yields >1,000 qualifying releases, so the question can be answered in weeks. A backtest is NOT possible: the
model has seen how past releases turned out (look-ahead leakage), so only text scored BEFORE its outcome exists counts.

## Event definition (fixed)
- Source: SEC 8-K filings with Item 2.02 and an EX-99.1 press release. Timestamp = SEC acceptance datetime (point-in-time). The collector stores `accepted_utc` and `first_seen_utc`; an event counts only if it was scored and committed to git BEFORE its entry open.
- Universe U_F4 at the prior close: US common stock, Close ≥ $5, 20-day ADV$ ≥ $1M, marketCap $300M–$10B. (Mega/large caps are priced fast; the hypothesis is slow pricing in the smaller band.)
- Dedupe: one event per (ticker, quarter).

## Timing / tradability (fixed; this is what a retail account can really do)
- Scoring batch each trading day at 08:20 America/New_York: all qualifying filings accepted after the previous batch cut-off up to 08:20 ET. Entry = **Open of that day's session (09:30 ET)**; filings accepted 08:20–16:00 ET are scored in the next batch and enter the following open (a delay of up to ~24h is the realistic cost of a non-HFT process, and it is part of the test).
- Exit = Open 20 trading days after entry (secondary horizon: 5 days). Return gross; costs reported separately (5/10/25 bp spread by cap band + $0.35 or $1.00/leg on $270 + 0.15% slippage).
- Excess = event return − SPY return over the same open-to-open dates. Information-content diagnostic: event return − equal-weight mean of all scored events entering the same open.

## The scorer (fixed)
- A fresh subagent per batch of ≤ 10 releases, no tools, no web. Input per release: the EX-99.1 text (first 12,000 characters) with the company name and ticker masked, plus consensus EPS and revenue from the earnings calendar (FMP `earnings-calendar`) if present. NO price, volume or reaction data.
- Output: integer score −5…+5 (expected 20-day relative performance), one line of reason. Prompt and its sha256 are fixed in `scripts/forward/f4_prompt.txt` before the first batch; releases are scored in random order; scored files are committed with hashes before the entry open.
- Reference baseline (not an arm, same events): numeric surprise = (EPS actual − estimate) / |estimate|, rank-based.

## Primary test (ONE hypothesis, K = 1)
Rank-IC (Spearman) between the LLM score and the 20-day excess return vs SPY, pooled over events, inference by permutation within entry-week (events in the same week share market conditions), one-sided, alpha = 0.05.
**Success needs ALL of:**
1. IC ≥ 0.05 and one-sided p < 0.05;
2. Mean excess of events with score ≥ +3 minus mean of all scored events ≥ +1.0 pp at 20 days;
3. Net of the cost model above, mean excess vs SPY of events with score ≥ +3 > 0 with the one-sided 95% lower bound > 0 (week-clustered);
4. Positive in both halves of the sample (by entry date) and the result is not dominated by one week (report without the best week).
Otherwise **DEAD** (no re-tuning, no new prompt on the same events).

## Stopping rule (single look, blind until then)
No return statistic is computed until ≥ **1,000** resolved events across ≥ 30 distinct entry dates. Before that only counts are shown. Evaluate once. Minimum detectable effect at n = 1,000 is IC ≈ 0.07 (a smaller true effect will usually read inconclusive; a DEAD verdict means "none large enough to matter after costs", not "none").
Secondary, reported but never decisions: 5-day horizon; partial IC of the score after controlling for numeric EPS/revenue surprise and the day-1 gap (does text add beyond numbers?); by cap band; by sector; score-bucket monotonicity.

## What would change the live system
Nothing automatically. A pass is a recommendation to the owner for a small, capped, kill-switched sleeve (cost plan Tiered strongly preferred). A fail closes the idea. The live gates stay frozen (no-flipflop).

## Operations (to be built after approval)
- Collector `scripts/forward/f4_collect.py` (deterministic: Finnhub 8-K list → SEC item/text fetch → universe filter → `data/forward_text/events.jsonl`), scorer session via the scheduled-task pattern of docs/f2_round_runbook.md (08:20 ET, Mon–Fri) with a GitHub watchdog, resolver `f4_resolve.py` (prints counts only until the stopping rule is met).
- sec.gov requires a declared contact in the User-Agent: the owner approved using his regular address on 2026-10-29. It lives ONLY in the untracked `.env` as `F4_SEC_CONTACT` (never committed).

## Disclosed limits
Masking names does not remove all priors (the model may recognise a company from its products). Consensus data may be missing for many small caps. One earnings season = one market regime and clustered events. Token cost is real (≈ 1.5–3M input tokens per 1,000 events).

## Addendum A1 (2026-10-29, before the first event) — novelty check against our own history
Asked by the owner: make sure this was not already done. Checked docs/, scripts/, core/ and memory:
- **Numeric earnings surprise** (EPS/revenue vs consensus, small-cap scan `small_cap_signals`): TESTED — rank-IC 0.04–0.05 (t≈4.2–4.3) but top-decile net of costs vs SPY ≤ 0 in every cell. It is therefore used here only as the reference baseline on the SAME events, and the score is given the consensus numbers as context.
- **LLM + headlines** (F2R arm B, F3 arm D, retro rounds): TESTED — "no sign of skill". Headlines are thin and are not the release text.
- **LLM reading of the earnings-release / 8-K text itself**: NEVER tested. Recorded on 2026-10-02 as "10-K/8-K text (Lazy Prices) — heavy, low prior" and as an open idea ("OpenAI credit to test LLM scoring of 8-K/10-K text"; docs/investigation_summary_oct2026.md). Earnings-call transcripts are NOT available on our data plans (FMP returns 402).
- Prior stays modest, as noted then. What is new is the design: forward-only, event-level (>1,000 events per season instead of ~15 picks per week), masked names, and a numeric-surprise baseline on the same events.

## Addendum A2 (2026-10-29, before the first event) — operational definitions of the evaluator
Implemented in `scripts/forward/f4_eval.py` and fixed here so that nothing is chosen after seeing returns: return = Open(entry) → Open(entry + 20 trading days); excess vs SPY on the same two dates; IC = pooled Spearman, one-sided permutation p with scores shuffled within ISO entry-week (5,000 draws); top bucket = score ≥ +3; cost = spread (25 bp mcap < $1B, 10 bp $1–5B, 5 bp above) + round-trip commission on $270 + 0.15% slippage, **primary = IB Fixed $1.00/leg** (the account's actual plan), Tiered $0.35/leg reported alongside; net-of-cost lower bound = 5th percentile of a week-cluster bootstrap (5,000 resamples). Criterion 4 = IC and top-minus-all difference > 0 in both halves (entry dates split at the median) and the difference stays > 0 after dropping the single best entry-week. Labels: SUCCESS (all four), NOT TRADABLE AT FIXED COSTS (criteria 1, 2, 4 pass and the Tiered version of 3 passes, Fixed fails), else DEAD.
Calibration by simulation (n = 1,000 events, 30 entry-weeks, shared weekly shocks): under H0 the IC test rejects 4.0% (nominal 5%) and SUCCESS occurs 0.0% (150 runs). Power is LOW by design: IC ≈ 0.064 → IC test passes 62%, SUCCESS 3%; IC ≈ 0.12 → IC test 100%, SUCCESS 28% (the Fixed-cost net criterion is the binding one). Plainly: only a large effect can produce SUCCESS; a modest real effect will usually read DEAD or NOT TRADABLE, and the report will show the IC and p separately so that "information exists but costs eat it" is visible.


## Addendum A3 (2026-10-31, before any event was scored) — the first batch was missed; start of the window moved
The scheduled first batch (Fri 2026-10-30, 14:20 Israel) stalled on a tool-permission prompt and did not run; nothing was scored or committed, and the helper correctly refuses to write after the 09:30 ET open. The window start `FIRST_CUTOFF_UTC` therefore moves from 2026-10-29 19:05:35 UTC to **2026-10-30 12:20 UTC (Fri 08:20 ET)**, so the first batch (entry Mon 2026-11-02 open) covers filings accepted Fri 08:20 ET → Mon 08:20 ET, which is exactly what the protocol would have produced for Monday had Friday's batch contained nothing. Filings accepted before Fri 08:20 ET are excluded; the exclusion is by clock, not by outcome, and no return has been looked at. Also added: the collector records `feed_reached_start` (whether the SEC feed reached the window start) in the batch stats. Nothing else in the design changes.

## Addendum A4 (2026-11-06) — batches missed 10-30 and 11-02…11-06; nothing scored so far
All scheduled sessions stalled on tool-permission prompts from 2026-10-30; no batch was scored or committed for any entry date up to and including 2026-11-06 (watchdog alerts confirm). The 2026-11-06 collection finished at 14:31 UTC (it took >3 h because of network errors/timeouts), one minute after the 09:30 ET entry open, so the helper's rule applies and those events are NOT scored and NOT part of the study (the file `2026-11-06_events.json` stays unscored; no text was read, no return looked at). The window start is now 2026-11-06 11:03 UTC (state.json written by the collector); the next batch (entry Mon 2026-11-09) covers filings accepted after that instant up to Mon 08:20 ET. All exclusions are by clock, never by outcome. Consequence for the stopping rule: with ~10 entry dates left in this earnings season the ≥30-date condition cannot be met before the next season (late Jan–Feb 2027); the single look stays at ≥1,000 resolved events over ≥30 entry dates, whenever that happens.

## Closing addendum (2026-12-02) — study CLOSED by owner decision

The study is stopped before its stopping rule (>= 1,000 resolved events over >= 30 entry dates). **No verdict is claimed**: no batch was ever scored, so no outcome exists and none was looked at.

Reasons: every scheduled batch between 2026-10-30 and 2026-11-06 was missed (unattended-session permission stalls, one collection that finished after the open), the study was paused on 2026-11-06, and its data path depends on FMP, whose plan limits now block it; the owner decided (2026-12-01/02) to spend no further money or maintenance on new studies until the main test (P1) gives an answer. Collected files are kept. Restarting requires a new pre-registration.


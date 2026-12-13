---
name: stockscout-shinui
description: Before changing StockScout strategy, gates, ranking, sizing or exits, or reviewing performance - "מה אפשר לשפר", "למה הוא לא קונה", "תבדוק את הביצועים", "שדרוג".
---

# Improve StockScout without fooling ourselves

This repeatedly went wrong: tuning on simulations and small samples (one threshold flipped 4 times in a week; a cohort veto and a "premium" that vanished out of sample).

1. Read CLAUDE.md, memory `project_dec1_restructure.md` and `feedback_no_flipflop.md`, and docs/checkpoints_tracker.md.
2. Bug or spec violation (code differs from the documented rule, silent failure, wrong data): fix it. This is not tuning.
3. Strategy change: needs a written hypothesis, the metric, the sample size and date BEFORE looking; real closes over simulation; out-of-sample and survivorship-reduced data; compare with QQQ/SPY after costs. Under ~20 real closes in the relevant bucket: record it and wait.
4. Performance numbers come from the ledger and existing reports on the VPS (weekly_vs_spy, weekly_retro, reconcile_audit, shadow_report), not from a new ad-hoc script.
5. Studies and spend: none new without evidence of an edge (owner decision). P1 final look >= 2027-03-31; shadow arms ~mid-January 2027.
6. Have the `skeptic` agent attack any "this helps" result before reporting it.
7. Report in Hebrew with counts and uncertainty. No personal investment advice.

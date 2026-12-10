# Extended Leduc evaluation

## Local tournament

Five fixed agents played 20 matches of 1,000 hands for each of the ten unique pairings (200 matches, 200,000 hands). Every pairing used the same seeds, 95001–95020. Each initial deal was played twice with seats swapped. Treat each seed's match as a replicate for pairwise 95% t intervals. For overall standings, average over the four opponents within each seed before computing the interval across seeds.

The first 20 match summaries were reused after a replay on the frozen checkout exactly matched the saved chip totals and decision counts. The remaining 180 were new. Latency for the reused matches comes from the verification replays. This paired-deal experiment is separate from the 36-hand comparison, which used independent deals. Seeds and configurations are recorded in the local plan; source provenance is in the match journal.

| Agent | Chips per hand | 95% CI |
| --- | ---: | --- |
| Bayesian | +0.734 | [0.687, 0.780] |
| Supervised | +0.344 | [0.319, 0.368] |
| CFR | +0.336 | [0.312, 0.361] |
| Q-learning | +0.153 | [0.118, 0.188] |
| Random | −1.567 | [−1.603, −1.530] |

Bayesian retained the highest mean against this field. Supervised was essentially even with CFR head-to-head (+0.001 chips per hand, 95% CI [−0.035, +0.038]). The +1.28 observed in the earlier 36-hand comparison did not carry over to the larger sample. These results apply to the agents and opponent set tested.

See [pairwise estimates](local/pairwise.csv), [standings](local/standings.csv), [per-match summaries](local/matches.jsonl), and the [paired-deal plan](local/plan.json).

[Matchup figure](local/matchup-matrix.png) · [Standings figure](local/standings.png)

## Preliminary hosted LLM comparison

Five of 12 planned matches were finalized before the run was paused. Seven remain. The saved snapshot has 168 charged tournament attempts under the 720-attempt cap. See the [hosted report](hosted-report.md) for scores, sample sizes, and the matched comparison.

# Hosted LLM evaluation

5 of 12 planned 12-hand matches finalized. All completed matches used model responses for every LLM move. 168 of 720 tournament attempts charged, including 84 historical attempts.

The same frozen Groq model and fresh deal seeds were used for both variants. Each match balanced blind positions. Results are from the LLM’s perspective.

| Opponent | LLM | Matches | Hands | Chips per hand | 95% CI | Mean API latency (ms) | Tokens | Fallbacks |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Random | Without memory | 2 | 24 | +3.92 | [+0.74, +7.09] | 951 | 23,621 | 0 |
| Random | With memory | 1 | 12 | +3.08 | — | 1108 | 55,269 | 0 |
| Bayesian | Without memory | 1 | 12 | +3.92 | — | 1042 | 18,619 | 0 |
| Bayesian | With memory | 1 | 12 | +2.42 | — | 1454 | 84,888 | 0 |

## Matched memory comparison

- **Random** — 1 shared deal seed(s), memory minus no memory -1.08 chips per hand.
- **Bayesian** — 1 shared deal seed(s), memory minus no memory -1.50 chips per hand.

Treat incomplete matchups as preliminary. A single matched block gives a descriptive difference without an uncertainty estimate. Report both the planned and observed sample sizes.

See [verified matches](hosted/matches.jsonl), [pairwise evidence](hosted/partial-results.json), and [run status](hosted/run-status.json).

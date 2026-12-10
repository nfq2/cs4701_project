# CS 4701 Leduc Hold’em agents

Seven agents play heads-up Leduc Hold’em against one another and against human participants. The roster is Random, fixed Bayesian, Q-learning, supervised CFR imitation, LLM without memory, LLM with memory, and the pretrained CFR reference.

## Setup

From the repository root, create a Python 3.10+ environment and install the project.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

## The 36-hand comparison

Each machine pairing has three matches of 12 fresh hands. All pairings use the same deal seeds and seat order. Each agent plays six hands in each blind per match. The memory agent starts fresh each match and can use the previous 11 hands on hand 12. Each human participant plays 12 hands against each of seven opponents, or 84 hands in total. Three participants supply 36 hands per human matchup. Humans receive fresh deals and alternate seats.

The [matched matrix](experiments/matched/matrix/matchup-matrix.html) reports net chips per hand from the row player's perspective. Each cell shows completed and planned hands. Confidence intervals use independent matches or participants and appear once two are available. The [deal manifest](experiments/matched/tournament/plan.json) records the seeds and agent configurations.

### Run the human study

Put the study machine's `GROQ_API_KEY` in the shell environment or in the repository's local `.env`. Double-click **Start Human Study.command** on macOS, or run the following command.

```sh
.venv/bin/python -m leduc.ui --study --open-browser
```

Participants play at [the study table](http://127.0.0.1:8001). The [live matrix](http://127.0.0.1:8001/results) shows sample sizes, intervals and LLM fallback counts. Keep the terminal open while people play. Each finished opponent block saves automatically to `results/study-matched/`. Returning participants can resume from the intake screen.

When collecting on separate laptops, assign each person a distinct number before play. For example, use the command below on the second participant’s laptop and substitute `3` on the third participant’s laptop. Copy their finalized `human-P02-*.jsonl` and `human-P03-*.jsonl` files into the main laptop’s `results/study-matched/` for analysis. Keep participant numbers unique when combining files.

```sh
.venv/bin/python -m leduc.ui --study --first-participant 2 --open-browser
```

Alternatively, after someone finishes on their own laptop, pull the latest `experiments/matched/human.json` there and run the command below. It adds that laptop's finalized blocks to `human.json` and rebuilds the matrix, so the results can be committed. Blocks already saved are not counted twice, and a participant code that conflicts with saved data is rejected.

```sh
.venv/bin/python -m leduc.merge_study
```

### Run automated evaluations

The default pipeline runs all ten local pairings into a new results directory. The hosted stage resumes the eleven LLM pairings from its saved journal. It respects the run-wide 720-attempt budget, including rate-limited requests. A completed hosted block contains a model response for every LLM decision.

```sh
python -m leduc.evaluate --output results/matched-evaluation
python -m leduc.evaluate --stages hosted --env-file .env --output experiments/matched
```

The [learning experiments](experiments/learning) track Q-learning checkpoints and supervised training-set size. The [Bayesian calibration results](experiments/bayesian/calibration.json) describe held-out forecasts. To rerun these experiments:

```sh
python -m leduc.evaluate --stages qlearning supervised bayesian --output results/supplemental --workers 3
```

### Regenerate MATLAB figures

After saving new study blocks or finishing more machine matches, run the following command from the repository root. It reads the matched results, study logs, learning experiments and Bayesian calibration data from disk.

```sh
python -m leduc.plot_results
```

All chart-generation scripts live in `src/leduc/plot_results/`. The command also generates three agent-response charts and their decision counts from completed automated logs. These exclude LLM fallback actions. Extended local standings and matchup charts are regenerated when their tables are available. All figures share the same output directory.

With MATLAB installed, the command writes editable `.fig` files and PNGs to `results/matlab-figures/`. With GNU Octave it runs the same renderer and writes PNG previews. For an environment with Conda, you can install the optional Octave backend with `conda create -p .venv/octave -c conda-forge octave`. To prepare the tables and script for a different computer, copy the output directory after running the command below.

```sh
python -m leduc.plot_results --prepare-only
```

In MATLAB, open the export directory and run `render_leduc_figures(pwd, pwd)`. Use `--matlab /path/to/matlab` to select a local MATLAB executable. Use `--secondary-dir results/supplemental` to chart a new learning or calibration run. See `python -m leduc.plot_results --help` for the other directory overrides.

## Play in your browser

```sh
source .venv/bin/activate
python -m leduc.ui
```

Open **http://127.0.0.1:8000**. Keep the terminal running; press Ctrl+C to stop.
If that port is busy, use `python -m leduc.ui --port 8001` and open that port.
No additional dependencies or frontend build are required. After reinstalling
the editable package, `leduc-play` is also available as a shortcut.

By default, play against the random agent using Fold, Check, Call, and Raise.
Use `--opponent llm --llm-model MODEL_ID` to play against the LLM (setup below). The interface
shows your private card, the shared card, the pot, legal actions, action history,
and cumulative net chips. Opponent cards are sent to the browser only at showdown,
and stay hidden after folds. Click **Deal next hand** after each result. **How to
play** explains the rules. This is a local single-session UI: multiple tabs share
the same game, and restarting the server starts a fresh score.

Human sessions use independent deals, alternate player seats, and save decisions
and outcomes to unique `results/human-*.jsonl` files. These research logs contain
both players' observations and are not served to the browser. Add `--seed 123`
to reproduce a session with the same human choices. The human interface and the primary matched tournament both use fresh deals.

## LLM agents

Both variants use Groq’s `openai/gpt-oss-120b` in the matched study, with low reasoning effort and a 2,048-token completion limit. The model receives the rules, its private card, public game state, betting history and legal actions. The adapter validates the returned action. The memory variant also receives its own observations and revealed outcomes from earlier hands in the same match. Memory resets between opponents and replicates.

The hosted tournament records successful model decisions and waits when Groq rate-limits the run. In human sessions the agent uses a seeded random legal fallback if the request fails. The matrix and human chart report how often this happened for each opponent.

For individual practice matches, the CLI accepts Groq or OpenAI and a model supporting structured action output. Set the corresponding provider key in your shell, then run, for example:

```sh
python -m leduc.ui --opponent llm --llm-provider groq --llm-model openai/gpt-oss-120b
python -m leduc.runner --agent-a llm --agent-b random --llm-provider openai --llm-model MODEL_ID --hands 12 --llm-max-calls 48 --deal-policy independent
```

## Fixed game rules

Use **RLCard 1.2.0's `leduc-holdem`**: two players, six cards (two each of J, Q, K),
one private card each, one public card, and two betting rounds. Small/big blinds
are 1/2 chips; raises are 2 chips before the public card and 4 afterward, with at
most two raises per round. A matching pair beats a high card; equal ranks split
the pot. This is RLCard's blind-based variant, with fresh contributions each hand
and no persistent bankroll or stack limit. Alternate decks/stacks are deferred.

The adapter converts RLCard's big-blind-normalized payoff to **net chips**.
See the [RLCard documentation](https://rlcard.org/games.html#leduc-hold-em) and the
pinned implementation for environment details.

## Adding an agent

Subclass `Agent` in `src/leduc/interface.py` and implement
`select_action(observation)`, returning one of its legal action strings:
`call`, `raise`, `fold`, or `check`. The runner rejects illegal actions.

Immutable observations contain the acting player's card and public information:
public card, seat, small-blind seat, round (0 or 1), contributions by seat, pot,
amount to call, legal actions, and betting history. No environment object,
opponent card, deal seed, or future card is exposed. Seat indexes and agent
indexes differ: assignments swap each hand.

Lifecycle hooks:

- `on_match_start(seed=...)`: reset opponent memory and seed a local RNG.
- `on_hand_start(hand_index=..., seat=...)`: clear hand-local state, preserving
  opponent memory and learned model parameters.
- `on_hand_end(result)`: receive own card, public card, complete public action
  history, own chip payoff, and the opponent card **only at showdown**. Training
  agents can retain their own observations to form learning trajectories.

Use separate agent instances, even for self-play:

```python
from leduc.agents import RandomAgent
from leduc.runner import run_match

summary = run_match(
    (RandomAgent(), RandomAgent()),
    names=("random_a", "random_b"), hands=1000, seed=42,
)
```

## Individual match logging

The 36-hand comparison deals fresh cards every hand. For individual matches,
pass `--deal-policy independent` to use fresh deals. This is automatic for the
full-memory agent. The standalone runner also supports paired deals for training
diagnostics, where agents switch seats and replay each initial deal. Both modes
take a positive even hand count. Agent RNGs are independent of the environment
RNG. A fixed seed reproduces deals and seat assignments.

JSONL records contain match metadata, hand/deal seeds, seat assignments, each
decision's observation/action/latency, hand outcomes, and the summary. These are
**offline research logs** containing observations from both players; never feed
the combined log to an agent or human opponent during play.

Summaries report total chips, chips per hand, and mean decision time per agent.
The tournament aggregates independently seeded matches for confidence intervals.

## Layout

```text
src/leduc/interface.py           Observations, feedback, agent contract
src/leduc/agents/random_agent.py Uniform legal-action baseline
src/leduc/agents/llm_agent.py    LLM prompt, API adapter, validation and limits
src/leduc/agents/factory.py      Shared CLI agent selection
src/leduc/agents/reinforcement_learning/  Self-play Q-learning agent, trainer, frozen Q-table
src/leduc/runner.py              RLCard adapter, independent and paired deals, JSONL
src/leduc/ui.py                  Local human-versus-agent server
src/leduc/web/                   Browser interface (HTML, CSS, JavaScript)
tests/test_runner.py             Integration and information-boundary checks
tests/test_ui.py                 Human gameplay, scoring, and card privacy
tests/test_qlearning.py          Q-learning updates, persistence, and match legality
src/leduc/plot_results/          Saved results to MATLAB charts
```

## Fixed Bayesian agent

Select **Bayesian agent** in the browser to start playing against it immediately.
Changing opponents starts a fresh session. Restart creates a new agent instance;
card beliefs also reset every hand. No opponent tendencies are learned across hands.

The agent enumerates the five other physical cards, conditions on the public
card, and applies Bayes' rule to the opponent's observed actions. It reconstructs
beliefs from the public history each turn so no action is counted twice. Its
fixed action-likelihood model is fitted from simulated tight, aggressive,
bluff-heavy, calling-heavy, and balanced opponents. These are synthetic policies,
not human data. The deployed agent reads frozen action counts; it does not call
the style policies or fit anything during play.

It searches the remaining betting tree with the two-raise cap, marginalizes over
future public cards and opponent responses, and maximizes expected net chips.
Future decisions use updated card distributions, not knowledge of a sampled
opponent card. The model follows RLCard 1.2.0's fixed blind/raise rules.
Performance depends on the assumed opponent policy; this is not an equilibrium
solver or the adaptive Bayesian agent. The bundled snapshot lives in
`src/leduc/agents/bayesian/models/bayesian-v1.json` and is included in installed packages.

### Reproducing Bayesian likelihood estimation

```sh
python -m leduc.agents.bayesian.train --hands-per-style 5000 --heldout-hands-per-style 1000 --seed 4701 --heldout-seed 94701 --data results/bayesian-training-rerun.jsonl --output results/bayesian-model-rerun.json
```

This generates 25,000 independent training hands (5,000 per focal style),
alternates focal seats, and rotates opponents among the five styles and random.
Each record contains the focal player's own card, public context, chosen action,
and game ID. These are offline research records and are never exposed to live
players. Existing datasets are preserved; use a new `--data` path for each run.

The model estimates `P(action | private rank, public rank, legal actions,
amount to call, raises this round)` from counts with Laplace smoothing (alpha 1).
Sparse/unseen contexts back off to card/public/legal, then legal-action counts,
then uniform legal actions. Suits are equivalent for hand strength. Counts pool
decisions from equal hands per style, so styles producing longer hands contribute
more decisions; this is a fixed empirical mixture, not online style inference.
The model omits richer history and position features; it is an approximation.

Training uses seed 4701; held-out scoring uses independent games with seed 94701.
The snapshot records generator settings, style parameters, decision counts, and
held-out metrics. Log loss measures action-probability quality; it is separate
from chip payoff. Neither generated style parameters nor the snapshot are tuned
on final human evaluation. Synthetic policies remain assumptions, and performance
against these styles does not establish performance against humans.

`BayesianAgent(model_path="...")` can load another frozen snapshot. Change the
bundled snapshot only through an explicit offline training run, and freeze it
before final evaluation. Model metadata is included in match/session logs.

## CFR reference and supervised training data

The **CFR reference agent** uses RLCard’s pretrained Leduc policy. Use
`--agent-a cfr` in the match runner. Its action logs include
the teacher’s probability for each move.

Generate a small labeled sample with independent self-play deals:

```sh
python -m leduc.agents.supervised.generate_data --hands 20 --seed 4701 --split train --output results/cfr-sample.jsonl
```

Each row contains an acting-player observation, the sampled move, and the four
teacher probabilities. Use separate seeds and output files for training,
validation, and test. The seed and hand index together identify a hand.

### Play and evaluate the supervised agent

Select **Supervised agent** in the browser, start with `python -m leduc.ui
--opponent supervised`, or use `--agent-a supervised` in the runner. The bundled
32-unit network samples legal moves from predicted CFR probabilities and keeps
its weights fixed during play.

To reproduce training and the data-size experiment, generate independent splits
and send the new checkpoint to `results/`:

```sh
python -m leduc.agents.supervised.generate_data --hands 6000 --seed 47010 --split train --output results/cfr-imitation/train.jsonl
python -m leduc.agents.supervised.generate_data --hands 1000 --seed 47011 --split validation --output results/cfr-imitation/validation.jsonl
python -m leduc.agents.supervised.generate_data --hands 1000 --seed 47012 --split test --output results/cfr-imitation/test.jsonl
python -m leduc.agents.supervised.train \
  --train results/cfr-imitation/train.jsonl --validation results/cfr-imitation/validation.jsonl \
  --test results/cfr-imitation/test.jsonl --output results/cfr-imitation/checkpoint.json \
  --report results/cfr-imitation/evaluation.json --experiment-seeds 4701 4702 4703
```

The report compares the network with a probability lookup table, using
cross-entropy and top-action agreement on held-out decisions. It also records
net chips per hand against Random, CFR, and Bayesian. The data-size experiment
uses nested whole-hand subsets within each seed.

## Q-learning agent

Select **Q-learning agent** in the browser, or use `--agent-a qlearning` with the
runner. The agent has no built-in strategy rules. It learned only through self-play:
two copies sharing one Q-table play each other through the standard runner,
explore legal actions epsilon-greedily, and are rewarded with net chips at
the end of each hand (0 for intermediate decisions, discount 1). The update is the
standard tabular rule `Q(s,a) += alpha * (r + gamma * max Q(s',a') - Q(s,a))`,
where `s'` is the agent's next decision in the same hand.

The state is `own rank | public rank | position | betting sequence per round`,
for example `K|J|bb|rc/k`. The deployed agent loads the frozen table from
`src/leduc/agents/reinforcement_learning/models/qlearning-v1.json` and plays greedily. 
It does not learn during matches or human play.

### Reproducing training

```sh
python -m leduc.agents.reinforcement_learning.train --hands 200000 --alpha 0.01 --epsilon-start 0.3 --epsilon-end 0.02 --seed 4701 --eval-seed 94701 --output results/qlearning-rerun.json
```

This trains for about a minute. To evaluate the model's progress, every 10,000 hands, a 
copy of the model plays 2,000 hands against the random agent (evaluation seed 94701). These held-out results are recorded for analysis.

`QLearningAgent(model_path="...")` loads another snapshot.

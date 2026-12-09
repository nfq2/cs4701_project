"""Compare Q-learning rates, discounts, and training checkpoints on seeded matches.

Run with python -m leduc.agents.reinforcement_learning.experiment --output FILE.
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

from leduc.agents import AGENTS
from leduc.agents.reinforcement_learning.train import evaluate, self_play_chunks


GRID = tuple(itertools.product((0.01, 0.05), (0.9, 1.0)))
REFERENCE = (0.01, 1.0)  # Hyperparameters in the deployed 200,000-hand model
OPPONENTS = ('random', 'cfr')
CHECKPOINTS = (1_000, 5_000, 10_000, 20_000)
CHUNK = 1_000
MATCH_HANDS = 1_000
DEVELOPMENT = ((51001, 61001), (51002, 61002), (51003, 61003))
HELD_OUT = ((71001, 81001), (71002, 81002), (71003, 81003))


def run_trial(job):
    (alpha, gamma), (training_seed, match_seed), checkpoints = job
    opponents = {name: AGENTS[name]['factory']() for name in OPPONENTS}
    scores = []
    training_seconds = 0.0
    last_step = perf_counter()
    for step, epsilon, table in self_play_chunks(
        hands=CHECKPOINTS[-1], chunk=CHUNK, alpha=alpha, gamma=gamma,
        epsilon_start=0.30, epsilon_end=0.02, seed=training_seed,
    ):
        training_seconds += perf_counter() - last_step
        hands = step * CHUNK
        if hands in checkpoints:
            scores.append({
                'training_hands': hands, 'states': len(table), 'epsilon': epsilon,
                'cumulative_training_seconds': training_seconds,
                'chips_per_hand': {
                    name: evaluate(table, agent, MATCH_HANDS, match_seed)
                    for name, agent in opponents.items()
                },
            })
        last_step = perf_counter()
    return {'alpha': alpha, 'gamma': gamma, 'training_seed': training_seed,
            'match_seed': match_seed, 'checkpoints': scores}


def run_trials(run_jobs):
    development = list(run_jobs(itertools.product(GRID, DEVELOPMENT, [CHECKPOINTS])))
    ranking = []
    for alpha, gamma in GRID:
        final_scores = [
            score for trial in development if (trial['alpha'], trial['gamma']) == (alpha, gamma)
            for score in trial['checkpoints'][-1]['chips_per_hand'].values()
        ]
        ranking.append({'alpha': alpha, 'gamma': gamma, 'mean_chips_per_hand': mean(final_scores)})
    winner = max(ranking, key=lambda entry: entry['mean_chips_per_hand'])
    selected = (winner['alpha'], winner['gamma'])
    settings = tuple(dict.fromkeys((REFERENCE, selected)))
    held_out = list(run_jobs(itertools.product(settings, HELD_OUT, [(CHECKPOINTS[-1],)])))
    return {
        'rlcard_version': version('rlcard'), 'hands_per_evaluation_match': MATCH_HANDS,
        'self_play_deals': 'independent', 'evaluation_deals': 'paired',
        'epsilon_schedule': {'start': 0.30, 'end': 0.02, 'chunk_hands': CHUNK},
        'opponents': OPPONENTS, 'development': development,
        'selection_metric': 'Equal-weight mean chips per hand over opponents and replicates at 20000 training hands; first grid setting wins a tie.',
        'development_scores': ranking, 'selected': selected, 'deployed_hyperparameters': REFERENCE,
        'held_out': held_out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error('Use at least one worker and a new output path')
    if args.workers == 1:
        results = run_trials(lambda jobs: map(run_trial, jobs))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            results = run_trials(lambda jobs: pool.map(run_trial, jobs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(results, out, indent=2)
        out.write('\n')
    print(f'Wrote Q-learning experiment to {args.output}')


if __name__ == '__main__':
    main()

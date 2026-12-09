"""Score action likelihoods and private-rank forecasts on independent synthetic hands."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
import json
import math
from pathlib import Path
import random

from leduc.agents.bayesian.agent import BayesianAgent, CARDS
from leduc.agents.bayesian.opponent_model import OpponentModel
from leduc.agents.bayesian.train import STYLES, features, generate_records, style_action
from leduc.interface import Agent
from leduc.runner import run_match


class Scores:
    """Proper scoring rules and ten-bin top-label reliability."""

    def __init__(self):
        self.log_loss = self.brier = 0.0
        self.bins = [[0, 0.0, 0] for _ in range(10)]

    def add(self, probabilities, label):
        self.log_loss -= math.log(probabilities[label])
        self.brier += sum((p - (key == label)) ** 2 for key, p in probabilities.items())
        predicted = max(sorted(probabilities), key=probabilities.get)
        confidence = probabilities[predicted]
        bucket = self.bins[min(int(confidence * 10), 9)]
        bucket[0] += 1
        bucket[1] += confidence
        bucket[2] += predicted == label

    def summary(self):
        n = sum(count for count, _, _ in self.bins)
        return {
            'decisions': n, 'mean_log_loss': self.log_loss / n, 'mean_brier': self.brier / n,
            'top_label_accuracy': sum(hits for _, _, hits in self.bins) / n,
            'top_label_ece': sum(abs(conf - hits) for _, conf, hits in self.bins) / n,
            'reliability': [
                {'bin': index, 'count': count, 'mean_confidence': conf / count, 'accuracy': hits / count}
                for index, (count, conf, hits) in enumerate(self.bins) if count
            ],
        }


def action_scores(records, models, *, stratify):
    groups = defaultdict(lambda: defaultdict(Scores))
    for record in records:
        args = features(record)
        legal = args[2]
        predictions = {name: model.probabilities(*args) for name, model in models.items()}
        predictions['uniform_legal'] = dict.fromkeys(legal, 1 / len(legal))
        for group in ('all', record['style']) if stratify else ('all',):
            for name, probabilities in predictions.items():
                groups[group][name].add(probabilities, record['action'])
    return {group: {name: score.summary() for name, score in methods.items()}
            for group, methods in groups.items()}


def rank_distribution(weighted_cards):
    ranks = dict.fromkeys('JQK', 0.0)
    for card, weight in weighted_cards:
        ranks[card[1]] += weight
    total = sum(ranks.values())
    return {rank: weight / total for rank, weight in ranks.items()}


class ForecastRecorder(BayesianAgent):
    def __init__(self):
        super().__init__()
        self.forecasts = []

    def select_action(self, observation):
        action = super().select_action(observation)
        possible = (card for card in CARDS if card not in (observation.private_card, observation.public_card))
        self.forecasts.append((observation.hand_index, rank_distribution(self.posterior.items()),
                               rank_distribution((card, 1) for card in possible)))
        return action


class StyleOpponent(Agent):
    def __init__(self, style):
        self.style = style
        self.rng = random.Random()
        self.outcomes = {}

    def on_match_start(self, *, seed):
        self.rng.seed(seed)

    def select_action(self, observation):
        return style_action(self.style, observation, self.rng)

    def on_hand_end(self, result):
        ending = 'fold' if result.history[-1].action == 'fold' else 'showdown'
        self.outcomes[result.hand_index] = (result.private_card[1], ending)


def card_scores(hands, first_seed):
    groups = defaultdict(lambda: defaultdict(Scores))
    matches = []
    for offset, style in enumerate(STYLES):
        seed = first_seed + offset
        bayesian, opponent = ForecastRecorder(), StyleOpponent(style)
        run_match((bayesian, opponent), names=('bayesian', style), hands=hands,
                  seed=seed, deal_policy='independent')
        # Only the offline evaluator joins each forecast with the other player's own card.
        for index, posterior, prior in bayesian.forecasts:
            rank, ending = opponent.outcomes[index]
            for group in ('all', style, ending):
                groups[group]['action_conditioned'].add(posterior, rank)
                groups[group]['card_removal_prior'].add(prior, rank)
        endings = Counter(ending for _, ending in opponent.outcomes.values())
        matches.append({'style': style, 'seed': seed, 'hands': hands,
                        'hands_by_ending': dict(endings), 'bayesian_decisions': len(bayesian.forecasts)})
    return {'matches': matches,
            'scores': {group: {name: score.summary() for name, score in methods.items()}
                       for group, methods in groups.items()}}


def run_experiment(hands):
    source = files('leduc.agents.bayesian').joinpath('models/bayesian-v1.json').read_bytes()
    payload = json.loads(source)
    alphas = (0.1, 1.0, 10.0, 100.0)
    models = {str(alpha): OpponentModel({**payload, 'alpha': alpha}) for alpha in alphas}
    deployed = str(float(payload['alpha']))
    development_seed, held_out_seed, card_seed = 241031, 251031, 261031
    dev = action_scores(generate_records(hands, development_seed), models, stratify=False)['all']
    selected = min(models, key=lambda alpha: dev[alpha]['mean_log_loss'])
    final_models = {alpha: models[alpha] for alpha in dict.fromkeys((deployed, selected))}
    final = action_scores(generate_records(hands, held_out_seed), final_models, stratify=True)
    return {
        'rlcard_version': version('rlcard'), 'snapshot': 'bayesian-v1.json',
        'snapshot_sha256': sha256(source).hexdigest(), 'training_seed': payload['metadata']['training_seed'],
        'hands_per_style_per_split': hands, 'styles': STYLES,
        'score_unit': 'decision', 'brier': 'sum of squared one-hot label errors across classes',
        'top_label_tie_rule': 'alphabetical', 'reliability_bin': 'min(floor(10 * confidence), 9)',
        'action_forecast': {
            'development_seed': development_seed, 'held_out_seed': held_out_seed,
            'development': dev, 'alpha_grid': alphas, 'selected_alpha': float(selected),
            'selection_metric': 'pooled development mean log loss', 'deployed_alpha': float(deployed),
            'held_out': final,
        },
        'opponent_rank_forecast': {
            'alpha': float(deployed), 'deal_policy': 'independent, alternating seats',
            **card_scores(hands, card_seed),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hands-per-style', type=int, default=2000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.hands_per_style <= 0 or args.hands_per_style % 2 or args.output.exists():
        parser.error('Provide a positive even number of hands and a new output path')
    report = run_experiment(args.hands_per_style)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(report, out, indent=2)
        out.write('\n')
    print(f'Wrote Bayesian calibration to {args.output}')


if __name__ == '__main__':
    main()

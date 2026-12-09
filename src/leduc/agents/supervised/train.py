"""Train and evaluate CFR imitation on held-out Leduc hands."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from leduc.agents import AGENTS
from leduc.agents.supervised.agent import (
    ACTIONS, FEATURE_COUNT, SCHEMA_VERSION, SupervisedAgent, encode, legal_mask, probabilities,
)
from leduc.interface import ActionEvent, Agent, Observation
from leduc.runner import run_match


@dataclass
class Dataset:
    features: np.ndarray
    legal: np.ndarray
    targets: np.ndarray
    hands: np.ndarray
    seeds: set[int]
    sampled: np.ndarray

    def select(self, rows):
        return Dataset(self.features[rows], self.legal[rows], self.targets[rows], self.hands[rows],
                       self.seeds, self.sampled[rows])


def load_dataset(path, split):
    features, legal, targets, hands, sampled = [], [], [], [], []
    hand_ids = {}
    seeds = set()
    with path.open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            if row['split'] != split:
                raise ValueError(f'Expected {split} rows in {path}')
            seed = row['seed']
            seeds.add(seed)
            hand = (seed, row['hand_index'])
            hands.append(hand_ids.setdefault(hand, len(hand_ids)))
            raw = row['observation']
            observation = Observation(**{
                **raw, 'hand_index': row['hand_index'],
                'history': tuple(ActionEvent(**event) for event in raw['history']),
            })
            mask = legal_mask(observation)
            action = row.get('sampled_action')
            if action is not None and action not in observation.legal_actions:
                raise ValueError(f'Illegal sampled action in {path} for hand {hand}')
            sampled.append(ACTIONS.index(action) if action is not None else -1)
            target = np.array([row['action_probabilities'][action] for action in ACTIONS])
            if not mask.any() or not np.isfinite(target).all() or (target < 0).any() or (
                target[~mask] != 0
            ).any() or not np.isclose(target.sum(), 1):
                raise ValueError(f'Invalid CFR action probabilities in {path} for hand {hand}')
            features.append(encode(observation))
            legal.append(mask)
            targets.append(target)
    if not hands:
        raise ValueError(f'No labeled decisions in {path}')
    return Dataset(np.array(features), np.array(legal), np.array(targets), np.array(hands), seeds,
                   np.array(sampled))


def cross_entropy(targets, predicted):
    return float(-np.sum(targets * np.log(np.maximum(predicted, 1e-12)), axis=1).mean())


def fit(train, validation, *, seed, epochs, hidden_units=32, learning_rate=0.15):
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0, np.sqrt(2 / FEATURE_COUNT), (FEATURE_COUNT, hidden_units)),
               np.zeros(hidden_units), rng.normal(0, np.sqrt(2 / hidden_units), (hidden_units, len(ACTIONS))),
               np.zeros(len(ACTIONS))]
    best_loss = float('inf')
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(train.hands))
        for start in range(0, len(order), 128):
            indexes = order[start:start + 128]
            features = train.features[indexes]
            hidden, predicted = probabilities(features, train.legal[indexes], weights)
            output_gradient = (predicted - train.targets[indexes]) / len(indexes)
            hidden_gradient = (output_gradient @ weights[2].T) * (hidden > 0)
            gradients = (features.T @ hidden_gradient, hidden_gradient.sum(axis=0),
                         hidden.T @ output_gradient, output_gradient.sum(axis=0))
            for weight, gradient in zip(weights, gradients):
                weight -= learning_rate * gradient
        _, predicted = probabilities(validation.features, validation.legal, weights)
        loss = cross_entropy(validation.targets, predicted)
        if loss < best_loss - 1e-5:
            best_loss, best_epoch = loss, epoch
            best_weights = tuple(weight.copy() for weight in weights)
        elif epoch - best_epoch >= 12:
            break
    return best_weights, {'validation_cross_entropy': best_loss, 'epoch': best_epoch}


def situation_key(features, legal):
    return features.tobytes(), legal.tobytes()


class LookupBaseline(Agent):
    def __init__(self, train):
        totals = defaultdict(lambda: np.zeros(len(ACTIONS)))
        for features, legal, target in zip(train.features, train.legal, train.targets):
            totals[situation_key(features, legal)] += target
        self.table = {key: total / total.sum() for key, total in totals.items()}
        self._rng = random.Random(0)

    def predict(self, features, legal):
        key = situation_key(features, legal)
        return self.table[key] if key in self.table else legal / legal.sum()

    def on_match_start(self, *, seed):
        self._rng.seed(seed)

    def select_action(self, observation):
        predicted = self.predict(encode(observation), legal_mask(observation))
        return self._rng.choices(ACTIONS, weights=predicted)[0]


def save_model(output, weights, metadata):
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {'schema_version': SCHEMA_VERSION, 'actions': ACTIONS, 'metadata': metadata,
               'weights': [weight.tolist() for weight in weights]}
    output.write_text(json.dumps(payload, indent=1) + '\n', encoding='utf-8')


def imitation_scores(test, predicted):
    top_action = predicted.argmax(axis=1)
    teacher_top = test.targets.max(axis=1)
    agreement = np.isclose(test.targets[np.arange(len(top_action)), top_action], teacher_top)
    observed = test.sampled >= 0
    sampled_accuracy = float(np.mean(top_action[observed] == test.sampled[observed])) if observed.any() else None
    return {'cross_entropy': cross_entropy(test.targets, predicted), 'top_action_agreement': float(agreement.mean()),
            'sampled_action_accuracy': sampled_accuracy}


def match_scores(agent, hands, seed):
    scores = {}
    for name in ('random', 'cfr', 'bayesian'):
        opponent = AGENTS[name]['factory']()
        summary = run_match((agent, opponent), hands=hands, seed=seed,
                            names=('imitation', name), deal_policy='paired')
        scores[name] = summary['agents']['imitation']['chips_per_hand']
    return scores


def experiment(train, validation, test, *, seeds, epochs, match_hands, match_seed, folder):
    results = []
    unique_hands = np.unique(train.hands)
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(unique_hands)
        for fraction in (0.01, 0.05, 0.10, 0.25, 0.50, 1.0):
            count = max(1, round(len(order) * fraction))
            subset = train.select(np.isin(train.hands, order[:count]))
            start = perf_counter()
            weights, metadata = fit(subset, validation, seed=seed, epochs=epochs)
            fit_seconds = perf_counter() - start
            # Load through the same interface used in the game for evaluation.
            checkpoint = folder / 'experiment-checkpoint.json'
            save_model(checkpoint, weights, metadata)
            model = SupervisedAgent(checkpoint)
            baseline = LookupBaseline(subset)
            _, predicted = probabilities(test.features, test.legal, weights)
            lookup = np.array([baseline.predict(x, legal) for x, legal in zip(test.features, test.legal)])
            unseen = np.mean([situation_key(x, legal) not in baseline.table for x, legal in zip(test.features, test.legal)])
            row = {'seed': seed, 'fraction': fraction, 'training_hands': count,
                   'training_decisions': len(subset.hands), 'fit_seconds': fit_seconds,
                   'match_seed': match_seed + seed,
                   'unseen_test_decisions': float(unseen), 'fit': metadata,
                   'mlp': imitation_scores(test, predicted), 'lookup': imitation_scores(test, lookup)}
            for name, agent in (('mlp', model), ('lookup', baseline)):
                row[name]['chips_per_hand'] = match_scores(agent, match_hands, match_seed + seed)
            results.append(row)
            print(f'{seed=} {count=} test loss={row["mlp"]["cross_entropy"]:.3f}', flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ('train', 'validation', 'test'):
        parser.add_argument(f'--{split}', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=4701)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--match-hands', type=int, default=1000)
    parser.add_argument('--match-seed', type=int, default=85000)
    parser.add_argument('--experiment-seeds', type=int, nargs='+')
    parser.add_argument('--validation-learning-rates', type=float, nargs='+',
                        help='Score additional learning rates on validation hands only')
    args = parser.parse_args()
    if args.epochs <= 0 or args.match_hands <= 0 or args.match_hands % 2:
        parser.error('Use positive epochs and a positive even number of match hands')
    if any(not np.isfinite(rate) or rate <= 0 for rate in args.validation_learning_rates or ()):
        parser.error('Learning rates must be positive finite numbers')
    train, validation, test = (load_dataset(getattr(args, split), split)
                               for split in ('train', 'validation', 'test'))
    if train.seeds & validation.seeds or train.seeds & test.seeds or validation.seeds & test.seeds:
        parser.error('Dataset splits must use distinct seeds')
    start = perf_counter()
    weights, metadata = fit(train, validation, seed=args.seed, epochs=args.epochs)
    fit_seconds = perf_counter() - start
    comparison = []
    for rate in dict.fromkeys(args.validation_learning_rates or ()):
        trial = metadata
        if rate != 0.15:
            _, trial = fit(train, validation, seed=args.seed, epochs=args.epochs, learning_rate=rate)
        comparison.append({'learning_rate': rate, 'epoch': trial['epoch'],
                           'validation_cross_entropy': trial['validation_cross_entropy']})
    metadata.update({'seed': args.seed, 'training_hands': len(np.unique(train.hands)),
                     'training_decisions': len(train.hands), 'dataset_seeds': {
                         'train': sorted(train.seeds), 'validation': sorted(validation.seeds), 'test': sorted(test.seeds),
                     }})
    save_model(args.output, weights, metadata)
    baseline = LookupBaseline(train)
    _, predicted = probabilities(test.features, test.legal, weights)
    lookup = np.array([baseline.predict(x, mask) for x, mask in zip(test.features, test.legal)])
    unseen = np.mean([situation_key(x, mask) not in baseline.table for x, mask in zip(test.features, test.legal)])
    report = {'model': metadata, 'match_hands': args.match_hands, 'match_seed': args.match_seed,
              'model_learning_rate': 0.15, 'max_epochs': args.epochs, 'fit_seconds': fit_seconds,
              'rlcard_version': version('rlcard'), 'numpy_version': np.__version__,
              'split_sizes': {name: {'hands': len(np.unique(data.hands)), 'decisions': len(data.hands)}
                              for name, data in (('train', train), ('validation', validation), ('test', test))},
              'unseen_test_decisions': float(unseen),
              'mlp': imitation_scores(test, predicted), 'lookup': imitation_scores(test, lookup)}
    if comparison:
        report['validation_learning_rate_comparison'] = comparison
    for name, agent in (('mlp', SupervisedAgent(args.output)), ('lookup', baseline)):
        report[name]['chips_per_hand'] = match_scores(agent, args.match_hands, args.match_seed)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.experiment_seeds:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as folder:
            report['data_size_experiment'] = experiment(
                train, validation, test, seeds=args.experiment_seeds, epochs=args.epochs,
                match_hands=args.match_hands, match_seed=args.match_seed, folder=Path(folder),
            )
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote checkpoint to {args.output} and evaluation to {args.report}')


if __name__ == '__main__':
    main()

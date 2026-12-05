"""Frozen CFR imitation policy with legal-action masking."""

import json
import random
from importlib.resources import files
from pathlib import Path

import numpy as np

from leduc.interface import Action, Agent, Observation

ACTIONS = ('fold', 'check', 'call', 'raise')
SCHEMA_VERSION = 1
HISTORY_SLOTS = 4  # A check, two raises, and a call is the longest round.
FEATURE_COUNT = 12 + 2 * HISTORY_SLOTS * len(ACTIONS)


def encode(observation: Observation) -> np.ndarray:
    features = np.zeros(FEATURE_COUNT)
    features['JQK'.index(observation.private_card[1])] = 1
    public = observation.public_card[1] if observation.public_card else '-'
    features[3 + '-JQK'.index(public)] = 1
    features[7] = observation.seat == observation.small_blind_seat
    features[8] = observation.round_index
    features[9:12] = (observation.contributions[observation.seat] / 15,
                      observation.contributions[1 - observation.seat] / 15,
                      observation.to_call / 4)
    positions = [0, 0]
    for event in observation.history:
        position = event.round_index * HISTORY_SLOTS + positions[event.round_index]
        features[12 + position * len(ACTIONS) + ACTIONS.index(event.action)] = 1
        positions[event.round_index] += 1
    return features


def legal_mask(observation: Observation) -> np.ndarray:
    return np.array([action in observation.legal_actions for action in ACTIONS])


def probabilities(features, legal, weights):
    hidden_weights, hidden_bias, output_weights, output_bias = weights
    hidden = np.maximum(features @ hidden_weights + hidden_bias, 0)
    logits = hidden @ output_weights + output_bias
    logits = np.where(legal, logits, -np.inf)
    exp_logits = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return hidden, exp_logits / exp_logits.sum(axis=-1, keepdims=True)


class SupervisedAgent(Agent):
    def __init__(self, model_path=None):
        source = Path(model_path) if model_path else files(__package__).joinpath('models/cfr-imitation-v1.json')
        try:
            payload = json.loads(source.read_text(encoding='utf-8'))
            if payload['schema_version'] != SCHEMA_VERSION or tuple(payload['actions']) != ACTIONS:
                raise ValueError('Unsupported supervised model schema')
            weights = tuple(np.asarray(value, dtype=float) for value in payload['weights'])
            hidden_units = weights[1].size
            shapes = ((FEATURE_COUNT, hidden_units), (hidden_units,), (hidden_units, len(ACTIONS)), (len(ACTIONS),))
            if not hidden_units or tuple(weight.shape for weight in weights) != shapes:
                raise ValueError('Invalid supervised model weight shapes')
            if not all(np.isfinite(weight).all() for weight in weights):
                raise ValueError('Supervised model contains non-finite weights')
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise ValueError(f'Could not load the supervised model at {source} ({exc}). '
                             'Restore the checkpoint or select another opponent.') from exc
        self._weights = weights
        self._metadata = payload.get('metadata', {})
        self._rng = random.Random(0)
        self._last_probabilities = {}

    def on_match_start(self, *, seed: int) -> None:
        self._rng.seed(seed)
        self._last_probabilities = {}

    def action_probabilities(self, observation: Observation) -> dict[Action, float]:
        if not observation.legal_actions:
            raise ValueError('Cannot choose an action from a terminal observation')
        _, scores = probabilities(encode(observation), legal_mask(observation), self._weights)
        return dict(zip(ACTIONS, map(float, scores)))

    def select_action(self, observation: Observation) -> Action:
        self._last_probabilities = self.action_probabilities(observation)
        return self._rng.choices(
            observation.legal_actions,
            weights=[self._last_probabilities[action] for action in observation.legal_actions],
        )[0]

    def decision_metadata(self) -> dict:
        return {'action_probabilities': self._last_probabilities.copy()}

    def configuration(self) -> dict:
        return {**super().configuration(), 'model': self._metadata.copy()}

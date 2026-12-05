import io
import json
import pickle
from importlib.resources import files

import numpy as np
import pytest
import rlcard
from rlcard.utils import remove_illegal

from leduc.agents.cfr_reference import CFRReferenceAgent
from leduc.agents.supervised.generate_data import generate_dataset
from leduc.interface import ActionEvent
from leduc.runner import make_observation


def test_cfr_probabilities_match_rlcard_in_both_rounds():
    source = files('rlcard').joinpath('models/pretrained/leduc_holdem_cfr/average_policy.pkl')
    with source.open('rb') as model:
        native_policy = pickle.load(model)
    adapter = CFRReferenceAgent()
    env = rlcard.make('leduc-holdem', config={'seed': 123})
    rounds_seen = set()
    policy_hits = 0
    for _ in range(8):
        state, seat = env.reset()
        history = []
        while not env.is_over():
            observation = make_observation(state, hand_index=0, seat=seat,
                                           small_blind_seat=0, history=history)
            policy_key = state['obs'].tobytes()
            policy_hits += policy_key in native_policy
            weights = native_policy.get(policy_key, np.ones(env.num_actions))
            expected = remove_illegal(weights, list(state['legal_actions']))
            probs = adapter.action_probabilities(observation)
            assert probs == pytest.approx(dict(zip(env.actions, expected)))
            assert adapter.select_action(observation) in observation.legal_actions
            assert adapter.decision_metadata()['action_probabilities'] == probs
            rounds_seen.add(observation.round_index)
            action = 'check' if 'check' in observation.legal_actions else 'call'
            history.append(ActionEvent(seat, observation.round_index, action))
            state, seat = env.step(action, raw_action=True)
    assert rounds_seen == {0, 1}
    assert policy_hits > 0


def test_dataset_has_reproducible_player_visible_labels():
    outputs = [io.StringIO(), io.StringIO()]
    for output in outputs:
        assert generate_dataset(output, hands=8, seed=42, split='train') > 0
    assert outputs[0].getvalue() == outputs[1].getvalue()
    rows = [json.loads(line) for line in outputs[0].getvalue().splitlines()]
    assert {row['hand_index'] for row in rows} == set(range(8))
    for row in rows:
        observation = row['observation']
        probs = row['action_probabilities']
        assert row['split'] == 'train' and row['seed'] == 42
        assert 'hand_index' not in observation
        assert 'opponent_card' not in observation
        assert sum(probs.values()) == pytest.approx(1.0)
        assert row['sampled_action'] in observation['legal_actions']
        assert all(prob == 0 for action, prob in probs.items() if action not in observation['legal_actions'])

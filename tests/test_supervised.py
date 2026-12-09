import pytest
import rlcard
import numpy as np

from leduc.agents import AGENTS, SupervisedAgent
from leduc.agents.supervised.train import Dataset, imitation_scores
from leduc.runner import make_observation, run_match
from leduc.ui import HumanGame


def test_teacher_agreement_and_sampled_accuracy_differ_for_stochastic_labels():
    targets = np.array([[0.5, 0., 0., 0.5], [0., 0., 0.1, 0.9]])
    sample = Dataset(np.zeros((2, 1)), targets > 0, targets, np.array([0, 1]),
                     {123}, np.array([3, 3]))
    predicted = np.array([[0.6, 0., 0., 0.4], [0., 0., 0.2, 0.8]])
    scores = imitation_scores(sample, predicted)
    assert scores['top_action_agreement'] == 1
    assert scores['sampled_action_accuracy'] == 0.5
    assert sample.select([1]).sampled.tolist() == [3]


def test_packaged_checkpoint_replays_legal_actions():
    env = rlcard.make('leduc-holdem', config={'seed': 42})
    state, seat = env.reset()
    observation = make_observation(state, hand_index=0, seat=seat, small_blind_seat=0, history=())
    agents = [SupervisedAgent(), AGENTS['supervised']['factory']()]
    for agent in agents:
        agent.on_match_start(seed=123)
    scores = agents[0].action_probabilities(observation)
    assert sum(scores.values()) == pytest.approx(1)
    assert {action for action, probability in scores.items() if probability > 0} == set(observation.legal_actions)
    assert scores == agents[1].action_probabilities(observation)
    first, second = ([agent.select_action(observation) for _ in range(20)] for agent in agents)
    assert first == second
    assert set(first) <= set(observation.legal_actions)


def test_supervised_plays_through_runner_and_ui():
    agent = SupervisedAgent()
    results = run_match((agent, AGENTS['random']['factory']()), hands=20,
                        names=('supervised', 'random'), seed=42)
    assert 'chips_per_hand' in results['agents']['supervised']
    game = HumanGame(seed=123)
    game.change_opponent('supervised')
    assert game.opponent == 'supervised'


def test_missing_supervised_checkpoint_preserves_active_game(monkeypatch, tmp_path):
    monkeypatch.setattr('leduc.agents.supervised.agent.files', lambda _: tmp_path)
    game = HumanGame(seed=123)
    before = game.view()
    with pytest.raises(ValueError, match='Restore the checkpoint'):
        game.change_opponent('supervised')
    assert game.view() == before

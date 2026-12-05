"""RLCard's pretrained Leduc CFR policy behind the project agent interface."""

from importlib.resources import files
import pickle
import random

import numpy as np
import rlcard
from rlcard.utils import remove_illegal

from leduc.interface import Action, Agent, Observation


class CFRReferenceAgent(Agent):
    def __init__(self):
        # Read the average policy bundled with pinned RLCard. Its model registry
        # also imports unrelated deep-learning agents that require PyTorch.
        source = files('rlcard').joinpath('models/pretrained/leduc_holdem_cfr/average_policy.pkl')
        try:
            with source.open('rb') as model:
                self._policy = pickle.load(model)
        except (OSError, pickle.UnpicklingError, EOFError) as exc:
            raise ValueError(f'Could not load RLCard’s pretrained Leduc CFR model: {exc}') from exc
        if not self._policy:
            raise ValueError('RLCard’s pretrained Leduc CFR policy is missing or empty.')
        self._env = rlcard.make('leduc-holdem')
        self._rng = random.Random(0)
        self._last_probabilities = {}

    def on_match_start(self, *, seed: int) -> None:
        self._rng.seed(seed)
        self._last_probabilities = {}

    def action_probabilities(self, observation: Observation) -> dict[Action, float]:
        if not observation.legal_actions:
            raise ValueError('Cannot choose an action from a terminal observation')
        # Reuse the encoder from the pinned RLCard version with visible fields only.
        env = self._env
        state = env._extract_state({
            'hand': observation.private_card,
            'public_card': observation.public_card,
            'my_chips': observation.contributions[observation.seat],
            'all_chips': observation.contributions,
            'legal_actions': observation.legal_actions,
        })
        weights = self._policy.get(state['obs'].tobytes())
        if weights is None:
            weights = np.ones(env.num_actions)
        probabilities = remove_illegal(weights, list(state['legal_actions']))
        return {action: float(probabilities[index]) for index, action in enumerate(env.actions)}

    def select_action(self, observation: Observation) -> Action:
        self._last_probabilities = self.action_probabilities(observation)
        return self._rng.choices(
            observation.legal_actions,
            weights=[self._last_probabilities[action] for action in observation.legal_actions],
        )[0]

    def decision_metadata(self) -> dict:
        return {'action_probabilities': self._last_probabilities.copy()}

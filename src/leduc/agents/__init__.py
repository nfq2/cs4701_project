from .random_agent import RandomAgent
from .bayesian import BayesianAgent
from .cfr_reference import CFRReferenceAgent
from .llm_agent import LLMAgent, MemoryLLMAgent
from .reinforcement_learning import QLearningAgent
from .supervised.agent import SupervisedAgent

# Register additional agents here once they are implemented.
AGENTS = {
    "cfr": {
        "name": "CFR reference agent",
        "description": "Samples legal moves from RLCard’s pretrained counterfactual regret minimization policy.",
        "factory": CFRReferenceAgent,
    },
    "bayesian": {
        "name": "Bayesian agent",
        "description": "Updates beliefs about your card from your actions and chooses the highest expected chip payoff under a fixed opponent model estimated from simulated games. Beliefs reset every hand.",
        "factory": BayesianAgent,
    },
    "llm": {
        "name": "LLM without memory",
        "description": "Uses GPT-OSS 120B on Groq to choose from legal actions using its own card and the current hand’s public history. Does not remember previous hands.",
        "factory": lambda: LLMAgent(model="openai/gpt-oss-120b", provider="groq",
                                     reasoning_effort="low", max_completion_tokens=2048),
    },
    "llm-memory": {
        "name": "LLM with full memory",
        "description": "Uses the same LLM plus every completed hand’s visible actions and outcomes in this session. Opponent cards are remembered only when revealed at showdown. Memory resets on restart or opponent change.",
        "factory": lambda: MemoryLLMAgent(model="openai/gpt-oss-120b", provider="groq",
                                           reasoning_effort="low", max_completion_tokens=2048),
    },
    "qlearning": {
        "name": "Q-learning agent",
        "description": "Plays a strategy it learned only from self-play: tabular Q-learning. Frozen during play and does not learn opponents' strategy.",
        "factory": QLearningAgent,
    },
    "supervised": {
        "name": "Supervised agent",
        "description": "Uses a small neural network trained to imitate the CFR reference agent’s move probabilities.",
        "factory": SupervisedAgent,
    },
    "random": {
        "name": "Random agent",
        "description": "Chooses equally among legal actions. Does not learn your strategy.",
        "factory": RandomAgent,
    },
}

__all__ = ["RandomAgent", "BayesianAgent", "CFRReferenceAgent", "LLMAgent", "MemoryLLMAgent", "QLearningAgent",
           "SupervisedAgent", "AGENTS"]

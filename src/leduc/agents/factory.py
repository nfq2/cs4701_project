"""Shared command-line selection for matches and human play."""
import os
import shlex

from .llm_agent import LLMAgent, MemoryLLMAgent, PROVIDERS
from . import AGENTS


def load_study_key(provider, path):
    """Load just the selected provider's credential, without executing the .env file."""
    name = PROVIDERS[provider][1]
    if os.environ.get(name) or not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, raw_value = line.strip().removeprefix("export ").partition("=")
        if separator and key.strip() == name:
            try:
                values = shlex.split(raw_value, comments=True)
            except ValueError:
                values = []
            if len(values) != 1 or not values[0]:
                raise ValueError(f"Invalid {name} entry in {path}.")
            os.environ[name] = values[0]
            return


def check_study_key(provider, *, timeout=10, opener=None):
    """Refuse to start a study whose LLM blocks would silently play random fallbacks.

    Lists the provider's models, which proves the key is accepted without
    spending completion tokens.
    """
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    url, name = PROVIDERS[provider]
    key = os.environ.get(name, "")
    if not key:
        raise ValueError(f"Set {name} in the shell or the repository's .env before starting the study.")
    request = Request(url.rsplit("/chat/completions", 1)[0] + "/models",
                      headers={"Authorization": f"Bearer {key}", "User-Agent": "leduc-agents/0.1"})
    try:
        with (opener or urlopen)(request, timeout=timeout):
            return
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise ValueError(f"{provider} rejected {name} (HTTP {exc.code}). Check the key before starting "
                             "the study; otherwise every LLM decision falls back to a random action.") from None
        raise ValueError(f"Could not verify {name}: {provider} returned HTTP {exc.code}.") from None
    except (URLError, TimeoutError, OSError):
        raise ValueError(f"Could not reach {provider} to verify {name}. Check the internet connection.") from None


def add_agent_options(parser):
    parser.add_argument("--llm-provider", choices=("openai", "groq"), default="openai")
    parser.add_argument("--llm-model", help="Provider model ID supporting structured JSON schema output")
    parser.add_argument("--llm-reasoning-effort", choices=("low", "medium", "high"))
    parser.add_argument("--llm-max-calls", type=int, default=100, help="Per LLM agent per match/session")
    parser.add_argument("--llm-max-tokens", type=int, default=256)
    parser.add_argument("--llm-timeout", type=float, default=20)
    parser.add_argument("--llm-min-interval", type=float, default=0., metavar="SECONDS",
                        help="Minimum spacing between hosted requests to the same provider in this process")


def create_agent(name, args):
    if name in ("llm", "llm-memory"):
        agent_class = MemoryLLMAgent if name == "llm-memory" else LLMAgent
        return agent_class(model=args.llm_model, provider=args.llm_provider,
                        reasoning_effort=args.llm_reasoning_effort, max_calls=args.llm_max_calls,
                        max_completion_tokens=args.llm_max_tokens, timeout=args.llm_timeout,
                        min_interval=getattr(args, "llm_min_interval", 0.))
    if name in AGENTS:
        return AGENTS[name]["factory"]()
    raise ValueError(f"Unknown agent: {name}")

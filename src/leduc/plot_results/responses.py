"""Count comparable action opportunities in finalized automated match logs."""

import json
from collections import Counter

from leduc.tournament import HOSTED, OFFLINE

SITUATIONS = ("bet", "raise", "call")


def response_counts(root):
    """Yield one row per situation and agent, including zero exposures."""
    counts = Counter()
    for stage in ("tournament", "hosted"):
        for path in sorted((root / stage / "logs").glob("*.jsonl")):
            with path.open(encoding="utf-8") as stream:
                events = [json.loads(line) for line in stream]
            if not events or events[-1]["type"] != "match_summary":
                continue
            names = events[0]["agents"]
            for event in events:
                if event["type"] != "action":
                    continue
                agent = names[event["agent_index"]]
                if agent in HOSTED and event["agent_metadata"].get("fallback") is not False:
                    continue
                obs = event["observation"]
                history = obs["history"]
                previous = history[-1] if history else None
                reply = (previous is not None and previous["seat"] != obs["seat"]
                         and previous["round_index"] == obs["round_index"])
                legal = set(obs["legal_actions"])
                action = event["action"]
                if obs["to_call"] > 0 and legal == {"fold", "call", "raise"}:
                    counts["bet", agent, action] += 1
                    if reply and previous["action"] == "raise":
                        counts["raise", agent, action] += 1
                if (reply and previous["action"] == "call" and obs["to_call"] == 0
                        and legal == {"fold", "check", "raise"}):
                    counts["call", agent, action] += 1
    for situation in SITUATIONS:
        for agent in (*OFFLINE, *HOSTED):
            actions = {a: counts[situation, agent, a] for a in ("fold", "check", "call", "raise")}
            yield {"situation": situation, "agent": agent, "decisions": sum(actions.values()), **actions}

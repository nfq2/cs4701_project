import csv
from io import StringIO
import json

import pytest

from leduc.agents import LLMAgent, MemoryLLMAgent, RandomAgent
from leduc.matrix import build_matrix, evidence_csv
from leduc.partial_results import FILENAME, publish_partial, read_partial
from leduc.runner import run_match
from leduc.study_results import render_results
from leduc.tournament import mean_interval, matched_deals, schedule


def completion(payload):
    legal = payload["response_format"]["json_schema"]["schema"]["properties"]["action"]["enum"]
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"action": legal[0]})}}]}


@pytest.fixture
def experiment(tmp_path):
    directory = tmp_path / "hosted"
    (directory / "logs").mkdir(parents=True)
    jobs = schedule("hosted", 3, 4701, 12, "matched")
    players = {name: RandomAgent() for j in jobs for name in (j["a"], j["b"])}
    for name, cls in (("llm", LLMAgent), ("llm-memory", MemoryLLMAgent)):
        players[name] = cls(model="test", completion=completion, min_interval=0, max_calls=150)
    plan = {"protocol": "matched", "group": "hosted", "payoff_unit": "net chips per hand", "seed": 4701,
            "deal_policy": "independent", "hands_per_match": 12, "matches_per_pair": 3, "schedule": jobs,
            "matched_deals": matched_deals(jobs, 3, 12), "models_sha256": {},
            "agents": {name: player.configuration() for name, player in players.items()}}
    (directory / "plan.json").write_text(json.dumps(plan))

    def play(a, b, replicate):
        job = next(j for j in jobs if (j["a"], j["b"], j["replicate"]) == (a, b, replicate))
        path = directory / "logs" / f"{a}-vs-{b}-{replicate}.jsonl"
        with path.open("w") as stream:
            result = run_match((players[a], players[b]), names=(a, b), log=stream,
                               hands=12, seed=job["seed"], deal_policy="independent")
        return path, result["agents"][a]["chips_per_hand"]

    return directory, plan, play


def test_sparse_replicates_publish_actual_uncertainty_without_changing_plan(experiment):
    directory, plan, play = experiment
    _, first = play("llm", "random", 1)
    _, third = play("llm", "random", 3)
    play("llm-memory", "random", 1)
    report = publish_partial(directory)
    assert read_partial(directory, plan) == report
    assert not (directory / "pairwise.csv").exists()
    assert json.loads((directory / "plan.json").read_text()) == plan
    assert sum(j["status"] == "completed" for j in report["jobs"]) == 3
    cells = {(r["agent"], r["opponent"]): r for r in build_matrix(directory.parent)}
    seen = cells["llm", "random"]
    assert seen["status"] == "measured" and seen["hands"] == 24 and seen["replicates"] == 2
    assert seen["planned_hands"] == 36 and seen["planned_replicates"] == 3
    assert (seen["chips_per_hand"], seen["ci95_low"], seen["ci95_high"]) == mean_interval([first, third])
    assert cells["random", "llm"]["chips_per_hand"] == -seen["chips_per_hand"]
    assert seen["completed_replicate_ids"] == [1, 3] and seen["pending_replicate_ids"] == [2]
    singleton = cells["llm-memory", "random"]
    assert singleton["hands"] == 12 and singleton["ci95_low"] is singleton["ci95_high"] is None
    pending = cells["llm-memory", "llm"]
    assert pending["status"] == "missing" and pending["hands"] == 0 and pending["pending_replicate_ids"] == [1, 2, 3]
    entries = csv.DictReader(StringIO(evidence_csv(list(cells.values()))))
    row = next(r for r in entries if (r["agent"], r["opponent"]) == ("llm", "random"))
    assert row["planned_hands"] == "36" and json.loads(row["completed_replicate_ids"]) == [1, 3]


def test_requires_terminal_records_and_excludes_unusable_hosted_policies(experiment):
    directory, plan, play = experiment
    for rep, fault in enumerate(("unfinished", "cap", "fallback_only"), 1):
        path, _ = play("llm", "random", rep)
        events = [json.loads(line) for line in path.read_text().splitlines()]
        actions = [e for e in events if e["type"] == "action" and e["agent_index"] == 0]
        if fault == "unfinished":
            events.pop()
        elif fault == "cap":
            actions[0]["agent_metadata"].update(fallback=True, failure_reason="call_limit")
            events[-1]["agents"]["llm"]["fallbacks"] = 1
        else:
            for action in actions:
                action["agent_metadata"].update(fallback=True, failure_reason="connection_or_timeout")
            events[-1]["agents"]["llm"]["fallbacks"] = len(actions)
        path.write_text("".join(json.dumps(e) + "\n" for e in events))
    (directory / "logs/llm-memory-vs-random-1.jsonl.partial").write_text('{"type":')
    # A matches ledger alone cannot establish that a full, eligible log exists.
    (directory / "matches.jsonl").write_text(json.dumps(plan["schedule"][0]) + "\n")
    report = publish_partial(directory)
    assert report["pairwise"] == []
    jobs = report["jobs"]
    assert [j["status"] for j in jobs[:5]] == ["unfinished", "excluded", "excluded", "unfinished", "missing"]
    assert "cap" in jobs[1]["reason"] and "zero model-selected" in jobs[2]["reason"]


def test_dashboard_distinguishes_complete_partial_and_pending_machine_samples(experiment):
    directory, _, play = experiment
    for rep in (1, 2, 3):
        play("llm", "random", rep)
    play("llm-memory", "random", 1)
    publish_partial(directory)
    html = render_results(build_matrix(directory.parent), live=True)
    for text in (">36/36 hands<", ">12/36 hands<", "Pending<small>0/36 hands",
                 "1 of 3 planned matches", "Pending replicates 2, 3", "95% CI requires at least two"):
        assert text in html


def test_corrupt_deals_scores_or_snapshot_cannot_enter_the_matrix(experiment):
    directory, plan, play = experiment
    path, _ = play("llm", "random", 1)
    report = publish_partial(directory)
    report["pairwise"][0]["chips_per_hand"] = 999
    (directory / FILENAME).write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Partial estimates"):
        build_matrix(directory.parent)

    publish_partial(directory)
    events = [json.loads(line) for line in path.read_text().splitlines()]
    start = next(e for e in events if e["type"] == "hand_start")
    start["deal_seed"] += 1
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="published matched log"):
        read_partial(directory, plan)
    report = publish_partial(directory)
    assert report["jobs"][0]["status"] == "excluded" and "deals" in report["jobs"][0]["reason"]
    start["deal_seed"] -= 1
    events[-1]["agents"]["llm"]["total_chips"] += 1
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    assert "payoffs" in publish_partial(directory)["jobs"][0]["reason"]

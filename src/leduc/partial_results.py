"""Publish completed matched hosted replicates while preserving the full frozen schedule."""

import argparse
from collections import Counter
import hashlib
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from leduc.runner import match_seeds
from leduc.tournament import HOSTED, matched_deals, schedule, summarize


FILENAME = "partial-results.json"
REQUEST_LIMIT_REASONS = {"call_limit", "global_call_limit", "global_request_limit",
                         "agent_match_request_limit", "request_budget_exhausted"}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _validate_plan(plan):
    _check(plan.get("protocol") == "matched" and plan["group"] == "hosted"
           and plan["deal_policy"] == "independent" and plan["payoff_unit"] == "net chips per hand",
           "Partial publication requires a matched, independently dealt hosted tournament.")
    hands, matches = plan["hands_per_match"], plan["matches_per_pair"]
    _check(matches >= 1 and hands >= 2 and hands % 2 == 0, "Invalid matched block or replicate count.")
    jobs = schedule("hosted", matches, plan["seed"], hands, "matched")
    _check(plan["schedule"] == jobs and plan["matched_deals"] == matched_deals(jobs, matches, hands),
           "The frozen schedule or deal manifest disagrees with the master seed.")
    return {r["replicate"]: r["deal_seeds"] for r in plan["matched_deals"]}


def _record(events, job, plan, deals):
    names = [job["a"], job["b"]]
    hands = plan["hands_per_match"]
    start, end = events[0], events[-1]
    _check(start["type"] == "match_start" and start["agents"] == names
           and start["seed"] == end["seed"] == job["seed"] and start["hands"] == end["hands"] == hands
           and start["agent_seeds"] == match_seeds(job["seed"], hands, "independent")[0]
           and start["seat_policy"] == "independent_deals_alternating_seats" and start["payoff_unit"] == "chips"
           and start["agent_configurations"] == [plan["agents"][name] for name in names],
           "Match identity, rules or agent configuration differs from the frozen plan.")
    _check(set(end["agents"]) == set(names), "Terminal summary lists the wrong agents.")

    index = 0
    seats = None
    decisions = [0, 0]
    fallbacks = [0, 0]
    blind_counts = [0, 0]
    totals = [0, 0]
    for event in events[1:-1]:
        kind = event["type"]
        if kind == "hand_start":
            _check(seats is None and index < hands and event["hand_index"] == index
                   and event["deal_seed"] == deals[index] and event["seat_to_agent"] == [index % 2, 1 - index % 2]
                   and event["small_blind_seat"] in (0, 1), "Hand index, seats or deals differ from the frozen plan.")
            seats = event["seat_to_agent"]
            blind_counts[seats[event["small_blind_seat"]]] += 1
            history = []
        elif kind == "action":
            obs, actor = event["observation"], event["agent_index"]
            _check(seats is not None and obs["hand_index"] == index and obs["seat"] in (0, 1)
                   and actor == seats[obs["seat"]] and event["action"] in obs["legal_actions"],
                   "Action does not belong to the current hand or player.")
            history.append({"seat": obs["seat"], "round_index": obs["round_index"], "action": event["action"]})
            decisions[actor] += 1
            if names[actor] in HOSTED:
                info = event["agent_metadata"]
                _check(isinstance(info["fallback"], bool), "Missing hosted action provenance.")
                _check(info.get("failure_reason") not in REQUEST_LIMIT_REASONS,
                       "Hosted decision used a request-cap fallback.")
                fallbacks[actor] += info["fallback"]
        elif kind == "hand_end":
            payoff = event["payoffs_by_seat_chips"]
            _check(seats is not None and event["hand_index"] == index and history and event["history"] == history
                   and len(payoff) == 2 and all(isfinite(value) for value in payoff) and sum(payoff) == 0,
                   "Invalid terminal hand history or payoff.")
            for seat, player in enumerate(seats):
                totals[player] += payoff[seat]
            seats = None
            index += 1
        else:
            raise ValueError(f"Unexpected match event {kind!r}.")
    _check(seats is None and index == hands and blind_counts == [hands // 2] * 2,
           "Missing finished hands or unbalanced blinds.")
    for i, name in enumerate(names):
        stats = end["agents"][name]
        _check(stats["decisions"] == decisions[i] and stats["total_chips"] == totals[i]
               and stats["chips_per_hand"] == totals[i] / hands
               and isfinite(stats["mean_decision_seconds"]) and stats["mean_decision_seconds"] >= 0,
               "Terminal statistics disagree with recorded decisions or payoffs.")
        if name in HOSTED:
            _check(stats["fallbacks"] == fallbacks[i] and stats["api_calls"] >= decisions[i] - fallbacks[i],
                   "Hosted request or fallback counts disagree with recorded actions.")
            _check(decisions[i] > fallbacks[i], f"{name} made zero model-selected decisions.")
            _check(all(isfinite(stats[k]) and stats[k] >= 0 for k in
                       ("api_calls", "provider_seconds", "pacing_seconds", "prompt_tokens", "completion_tokens")),
                   "Invalid hosted usage statistics.")
        stats["small_blind_hands"] = blind_counts[i]
    return {**job, "hands": hands, "agents": end["agents"]}


def _job_result(directory, job, plan, deals):
    filename = f"{job['a']}-vs-{job['b']}-{job['replicate']}.jsonl"
    path = directory / "logs" / filename
    if not path.is_file():
        status = "unfinished" if path.with_suffix(".jsonl.partial").is_file() else "missing"
        return {**job, "status": status}, None
    raw = path.read_bytes()
    try:
        events = [json.loads(line) for line in raw.splitlines()]
        if not events or events[-1]["type"] != "match_summary":
            return {**job, "status": "unfinished"}, None
        record = _record(events, job, plan, deals[job["replicate"]])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return {**job, "status": "excluded", "reason": str(exc)}, None
    return {**job, "status": "completed", "log_sha256": _digest(raw)}, record


def _plan_digest(plan):
    return _digest(json.dumps(plan, sort_keys=True).encode())


def publish_partial(directory):
    """Snapshot every planned job. Only validated, terminal logs enter the estimates."""
    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    deals = _validate_plan(plan)
    results, records = [], []
    for job in plan["schedule"]:
        result, record = _job_result(directory, job, plan, deals)
        results.append(result)
        if record is not None:
            records.append(record)
    report = {"schema_version": 1, "plan_sha256": _plan_digest(plan),
              "planned_hands_per_pair": plan["hands_per_match"] * plan["matches_per_pair"],
              "planned_replicates_per_pair": plan["matches_per_pair"],
              "jobs": results, "pairwise": list(summarize(records))}
    with NamedTemporaryFile(mode="w", dir=directory, encoding="utf-8", delete=False) as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(directory / FILENAME)
    return report


def read_partial(directory, plan):
    """Verify published scores against the frozen plan and the original finished logs."""
    report = json.loads((directory / FILENAME).read_text(encoding="utf-8"))
    deals = _validate_plan(plan)
    _check(report["schema_version"] == 1 and report["plan_sha256"] == _plan_digest(plan)
           and len(report["jobs"]) == len(plan["schedule"])
           and report["planned_replicates_per_pair"] == plan["matches_per_pair"]
           and report["planned_hands_per_pair"] == plan["hands_per_match"] * plan["matches_per_pair"],
           "Published partial results disagree with the frozen plan.")
    records = []
    for saved, job in zip(report["jobs"], plan["schedule"]):
        _check(all(saved[key] == value for key, value in job.items())
               and saved["status"] in ("completed", "excluded", "missing", "unfinished"),
               "Partial results contain an unknown job or status.")
        if saved["status"] == "completed":
            actual, record = _job_result(directory, job, plan, deals)
            _check(saved == actual, "A published matched log is missing, invalid or has changed.")
            records.append(record)
    _check(report["pairwise"] == list(summarize(records)), "Partial estimates disagree with the published logs.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Matched hosted directory containing plan.json and logs/")
    args = parser.parse_args()
    try:
        report = publish_partial(args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Published {sum(j['status'] == 'completed' for j in report['jobs'])}/{len(report['jobs'])} planned matches.")
    for replicate in range(1, report["planned_replicates_per_pair"] + 1):
        jobs = [j for j in report["jobs"] if j["replicate"] == replicate]
        counts = Counter(j["status"] for j in jobs)
        print(f"Replicate {replicate}: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    for job in report["jobs"]:
        if job["status"] == "excluded":
            print(f"Excluded {job['a']} vs {job['b']} replicate {job['replicate']}: {job['reason']}")


if __name__ == "__main__":
    main()

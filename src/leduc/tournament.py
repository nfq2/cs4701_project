"""Run seat-balanced Leduc round robins and summarize independent match replicates."""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from importlib import metadata, resources
from itertools import combinations
from pathlib import Path

import rlcard

from leduc.agents import AGENTS
from leduc.runner import match_seeds, run_match

OFFLINE = ("random", "bayesian", "qlearning", "supervised", "cfr")
HOSTED = ("llm", "llm-memory")
MATCHED_HANDS = 12
MATCHED_REPLICATES = 3
DEFAULT_SCHEDULE_SEED = 47012026
# Two-sided 95% Student-t critical values for 1..30 degrees of freedom.
T975 = (12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060,
        2.2622, 2.2281, 2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199,
        2.1098, 2.1009, 2.0930, 2.0860, 2.0796, 2.0739, 2.0687, 2.0639,
        2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423)
INTERVAL = ("two-sided 95% Student t over independent match means; above 30 degrees "
            "of freedom round down to the nearest of 30, 40, 60, 120")


def mean_interval(values):
    """Mean and 95% t interval across independent replicates; one has no interval."""
    values = list(values)
    mean = statistics.fmean(values)
    df = len(values) - 1
    if df == 0:
        return mean, None, None
    critical = T975[min(df, 30) - 1]
    for threshold, value in ((40, 2.0211), (60, 2.0003), (120, 1.9800)):
        if df >= threshold:
            critical = value
    margin = critical * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - margin, mean + margin


def balanced_match_seeds(matches, seed, hands):
    """Choose seeds using only blind assignments on fresh deals, before any action is played."""
    if hands < 2 or hands % 2:
        raise ValueError("A blind-balanced match needs a positive even number of hands.")
    rng = random.Random(seed)
    env = rlcard.make("leduc-holdem", config={"seed": 0})
    selected = []
    seen = set()
    used_deals = set()
    while len(selected) < matches:
        candidate = rng.getrandbits(32)
        if candidate in seen:
            continue
        seen.add(candidate)
        _, sequence = match_seeds(candidate, hands, "independent")
        deals = list(sequence)
        if len(set(deals)) != hands or not used_deals.isdisjoint(deals):
            continue
        small_blinds_a = 0
        for index, deal_seed in enumerate(deals):
            env.seed(deal_seed)
            _, small_blind_seat = env.reset()
            small_blinds_a += small_blind_seat == index % 2
        if 2 * small_blinds_a == hands:
            selected.append(candidate)
            used_deals.update(deals)
    return selected


def schedule(group, matches, seed, hands=MATCHED_HANDS, protocol="matched"):
    """Assign the same blind-balanced sequence of fresh deals to every pairing."""
    if group not in ("offline", "hosted") or protocol != "matched":
        raise ValueError("Use the matched protocol with an offline or hosted group.")
    pairs = (list(combinations(OFFLINE, 2)) if group == "offline" else
             [(variant, other) for other in OFFLINE for variant in HOSTED] + [HOSTED])
    seeds = balanced_match_seeds(matches, seed, hands)
    return [{"a": a, "b": b, "replicate": i, "seed": s}
            for a, b in pairs for i, s in enumerate(seeds, 1)]


def matched_deals(jobs, matches, hands):
    # Every pairing repeats the same replicate list. Record its deal seeds once.
    return [{"replicate": j["replicate"], "seed": j["seed"],
             "deal_seeds": list(match_seeds(j["seed"], hands, "independent")[1])}
            for j in jobs[:matches]]


def summarize(records):
    """One row per direction. Equal-length matches are the statistical replicates."""
    grouped = {}
    for record in records:
        a, b = record["a"], record["b"]
        for agent, opponent in ((a, b), (b, a)):
            grouped.setdefault((agent, opponent), []).append(record)
    for (agent, opponent), matches in grouped.items():
        stats = [r["agents"][agent] for r in matches]
        mean, low, high = mean_interval(s["chips_per_hand"] for s in stats)
        decisions = sum(s["decisions"] for s in stats)
        seconds = sum(s["decisions"] * s["mean_decision_seconds"] for s in stats)
        hosted = agent in HOSTED
        fallbacks = sum(s["fallbacks"] for s in stats) if hosted else None
        calls = sum(s["api_calls"] for s in stats) if hosted else None
        yield {
            "agent": agent, "opponent": opponent, "matches": len(stats),
            "hands": sum(r["hands"] for r in matches), "chips_per_hand": mean,
            "ci95_low": low, "ci95_high": high, "decisions": decisions,
            "small_blind_hands": sum(s["small_blind_hands"] for s in stats),
            "big_blind_hands": sum(r["hands"] - r["agents"][agent]["small_blind_hands"] for r in matches),
            "mean_decision_ms": 1000 * seconds / decisions if decisions else None,
            "model_actions": decisions - fallbacks if hosted else None,
            "fallbacks": fallbacks,
            "fallback_rate": fallbacks / decisions if hosted and decisions else None,
            "mean_provider_ms_per_call": (1000 * sum(s["provider_seconds"] for s in stats) / calls
                                          if calls else None),
            "pacing_seconds": sum(s["pacing_seconds"] for s in stats) if hosted else None,
            **{key: sum(s[key] for s in stats) if hosted else None
               for key in ("api_calls", "prompt_tokens", "completion_tokens")},
        }


def memory_effects(records):
    """Paired difference on the shared deal schedule, one comparison per opponent."""
    by_opponent = {}
    for record in records:
        a, b = record["a"], record["b"]
        if a in HOSTED and b in OFFLINE:
            group = by_opponent.setdefault(b, {})
            group.setdefault(record["seed"], {})[a] = record["agents"][a]["chips_per_hand"]
    for opponent, pairs in by_opponent.items():
        mean, low, high = mean_interval(p["llm-memory"] - p["llm"] for p in pairs.values())
        yield {"opponent": opponent, "matched_replicates": len(pairs),
               "memory_minus_no_memory_chips_per_hand": mean, "ci95_low": low, "ci95_high": high}


def standings(records, players=OFFLINE):
    """Weight a player's opponents equally within each independent replicate."""
    rows = []
    for player in players:
        opponents = set()
        replicates = {}
        total_hands = total_decisions = 0
        total_seconds = 0.
        for match in records:
            if player not in match["agents"]:
                continue
            opponents.add(match["b"] if match["a"] == player else match["a"])
            stats = match["agents"][player]
            replicates.setdefault(match["replicate"], []).append(stats["chips_per_hand"])
            total_hands += match["hands"]
            total_decisions += stats["decisions"]
            total_seconds += stats["decisions"] * stats["mean_decision_seconds"]
        mean, low, high = mean_interval(statistics.fmean(scores) for scores in replicates.values())
        rows.append({"agent": player, "opponents": len(opponents), "matches_per_opponent": len(replicates),
                     "hands": total_hands, "chips_per_hand": mean, "ci95_low": low, "ci95_high": high,
                     "decisions": total_decisions,
                     "mean_decision_ms": 1000 * total_seconds / total_decisions if total_decisions else None})
    return sorted(rows, key=lambda r: r["chips_per_hand"], reverse=True)


def hosted_common_opponents(records):
    """Compare the two memory conditions on the same five opponents and deals."""
    common = [r for r in records if r["a"] in HOSTED and r["b"] in OFFLINE]
    for row in standings(common, players=HOSTED):
        stats = [r["agents"][row["agent"]] for r in common if r["a"] == row["agent"]]
        totals = {key: sum(s[key] for s in stats)
                  for key in ("api_calls", "fallbacks", "prompt_tokens", "completion_tokens")}
        seconds = sum(s["provider_seconds"] for s in stats)
        yield {**row, **totals,
               "mean_provider_ms_per_call": 1000 * seconds / totals["api_calls"] if totals["api_calls"] else None}


def write_table(path, rows):
    rows = list(rows)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def summarize_run(directory):
    """Regenerate the tables from one complete saved schedule without playing again."""
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    if plan.get("protocol") != "matched":
        raise ValueError("This tournament summary requires a matched plan.")
    with (directory / "matches.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    completed = [{key: r[key] for key in ("a", "b", "replicate", "seed")} for r in records]
    if completed != plan["schedule"] or any(r["hands"] != plan["hands_per_match"] for r in records):
        raise ValueError("The recorded matches do not match the full planned schedule.")
    hands, matches = plan["hands_per_match"], plan["matches_per_pair"]
    jobs = schedule(plan["group"], matches, plan["seed"], hands)
    if (plan["deal_policy"] != "independent" or jobs != completed
            or plan["matched_deals"] != matched_deals(jobs, matches, hands)):
        raise ValueError("The matched schedule disagrees with its master seed or deal manifest.")
    expected_deals = {r["replicate"]: r["deal_seeds"] for r in plan["matched_deals"]}
    for record in records:
        a, b = record["a"], record["b"]
        counts = [0, 0]
        actual_deals = []
        path = directory / "logs" / f"{a}-vs-{b}-{record['replicate']}.jsonl"
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["type"] == "hand_start":
                    hand = len(actual_deals)
                    if event["hand_index"] != hand or event["seat_to_agent"] != [hand % 2, 1 - hand % 2]:
                        raise ValueError(f"Seat assignments diverge from the matched plan in {path}")
                    counts[event["seat_to_agent"][event["small_blind_seat"]]] += 1
                    actual_deals.append(event["deal_seed"])
        if sum(counts) != hands:
            raise ValueError(f"Incomplete blind assignments in {path}")
        if counts[0] != counts[1]:
            raise ValueError(f"Blind assignments diverge from the planned control in {path}")
        if actual_deals != expected_deals[record["replicate"]]:
            raise ValueError(f"Observed deal seeds diverge from the matched plan in {path}")
        for agent, count in zip((a, b), counts):
            record["agents"][agent]["small_blind_hands"] = count
    write_table(directory / "pairwise.csv", summarize(records))
    if plan["group"] == "hosted":
        write_table(directory / "memory-effect.csv", memory_effects(records))
        write_table(directory / "common-opponents.csv", hosted_common_opponents(records))
        from leduc.partial_results import publish_partial
        publish_partial(directory)
    elif plan["group"] == "offline":
        write_table(directory / "standings.csv", standings(records))


def model_hashes():
    snapshots = {
        "cfr": ("rlcard", "models/pretrained/leduc_holdem_cfr/average_policy.pkl"),
        "bayesian": ("leduc.agents.bayesian", "models/bayesian-v1.json"),
        "qlearning": ("leduc.agents.reinforcement_learning", "models/qlearning-v1.json"),
        "supervised": ("leduc.agents.supervised", "models/cfr-imitation-v1.json"),
    }
    return {name: hashlib.sha256(resources.files(package).joinpath(path).read_bytes()).hexdigest()
            for name, (package, path) in snapshots.items()}


def make_plan(args, players, jobs):
    return {"group": args.group, "seed": args.seed, "hands_per_match": args.hands,
            "matches_per_pair": args.matches, "deal_policy": "independent", "interval": INTERVAL,
            "payoff_unit": "net chips per hand", "models_sha256": model_hashes(),
            "versions": {name: metadata.version(name) for name in ("rlcard", "numpy")},
            "agents": {name: agent.configuration() for name, agent in players.items()},
            "max_total_api_calls": sum(sum(name in HOSTED for name in (j["a"], j["b"]))
                                       for j in jobs) * args.llm_max_calls if args.group == "hosted" else 0,
            "schedule": jobs, "protocol": "matched", "matched_deals": matched_deals(jobs, args.matches, args.hands),
            "blind_control": {
                "purpose": "shared deals and equal blind exposure across all machine matchups",
                "small_blind_hands_per_agent_per_match": args.hands // 2,
                "big_blind_hands_per_agent_per_match": args.hands // 2,
                "distinct_deal_seeds_per_match": args.hands,
                "selection": "accept match seeds using only preplay blind assignments; no cards, actions or payoffs scored",
            }}


def run(args):
    if args.matches < 1 or args.hands < 2 or args.hands % 2 or args.seed < 0:
        raise ValueError("Use at least one match, a positive even hand count and a nonnegative seed.")
    if args.group != "offline":
        raise ValueError("Use leduc.hosted_run for the request-limited hosted tournament.")
    jobs = schedule(args.group, args.matches, args.seed, args.hands, args.protocol)
    players = {name: AGENTS[name]["factory"]() for name in OFFLINE}
    plan = make_plan(args, players, jobs)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (out / "logs").mkdir()
    with (out / "matches.jsonl").open("x", encoding="utf-8") as stream:
        for job in jobs:
            a, b = job["a"], job["b"]
            path = out / "logs" / f"{a}-vs-{b}-{job['replicate']}.jsonl"
            with path.open("x", encoding="utf-8") as log:
                result = run_match((players[a], players[b]), names=(a, b), hands=args.hands,
                                   seed=job["seed"], deal_policy=plan["deal_policy"], log=log)
            record = {**job, "hands": result["hands"], "agents": result["agents"]}
            stream.write(json.dumps(record) + "\n")
            stream.flush()
    summarize_run(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("matched",), default="matched",
                        help="Use the common blind-balanced schedule of fresh deals.")
    parser.add_argument("--matches", type=int, default=MATCHED_REPLICATES, help="Independent matches per pair (default: 3)")
    parser.add_argument("--hands", type=int, default=MATCHED_HANDS, help="Even hands per match (default: 12)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SCHEDULE_SEED, help="Master seed for the match schedule")
    parser.add_argument("--output", type=Path, required=True, help="New results directory, or existing run to summarize")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Recompute tables from a completed offline or hosted archive.")
    parser.set_defaults(group="offline")
    args = parser.parse_args()
    try:
        if args.summarize_only:
            summarize_run(args.output)
        else:
            run(args)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

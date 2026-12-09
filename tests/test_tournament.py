import csv
import json
from argparse import Namespace
import sys

import pytest

from leduc.tournament import HOSTED, mean_interval, memory_effects, run, schedule, summarize, summarize_run


def test_interval_uses_match_means_and_two_sided_t():
    assert mean_interval([1]) == (1, None, None)
    assert mean_interval([0, 2]) == pytest.approx((1, 1 - 12.7062, 1 + 12.7062))


def test_hosted_summary_weights_decision_latency_and_compares_matched_seeds():
    rows = []
    for variant in HOSTED:
        for seed, chips, n in [(41, .5, 2), (42, 1, 4)]:
            score = chips + .25 if variant == "llm-memory" else chips
            stats = {"chips_per_hand": score, "decisions": n, "api_calls": n - 1, "fallbacks": 1,
                     "small_blind_hands": 2,
                     "provider_seconds": .1 * n, "pacing_seconds": 1, "prompt_tokens": 10,
                     "completion_tokens": 2, "mean_decision_seconds": n / 1000}
            other = {"chips_per_hand": -score, "decisions": 2, "mean_decision_seconds": .001,
                     "small_blind_hands": 2}
            rows.append({"a": variant, "b": "random", "seed": seed, "hands": 4,
                         "agents": {variant: stats, "random": other}})
    result = list(summarize(rows))[0]
    assert result["decisions"] == 6 and result["hands"] == 8
    assert result["mean_decision_ms"] == pytest.approx(20 / 6)
    assert result["mean_provider_ms_per_call"] == pytest.approx(150)
    assert result["fallback_rate"] == pytest.approx(2 / 6)
    assert result["model_actions"] == 4
    effect, = memory_effects(rows)
    assert effect["matched_replicates"] == 2
    assert effect["memory_minus_no_memory_chips_per_hand"] == .25
    assert effect["ci95_low"] == effect["ci95_high"] == .25


def test_tiny_offline_tournament_outputs_replayable_balanced_records(tmp_path):
    path = tmp_path / "run"
    args = Namespace(group="offline", protocol="matched", matches=2, hands=2, seed=200, output=path)
    run(args)
    plan = json.loads((path / "plan.json").read_text())
    assert plan["max_total_api_calls"] == 0 and plan["deal_policy"] == "independent"
    records = [json.loads(line) for line in (path / "matches.jsonl").read_text().splitlines()]
    assert len(records) == 20 and all(sum(s["total_chips"] for s in r["agents"].values()) == 0
                                      for r in records)
    with (path / "pairwise.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20 and all(r["hands"] == "4" for r in rows)
    with (path / "standings.csv").open() as stream:
        ranking = list(csv.DictReader(stream))
    for row in ranking:
        directional = [r for r in rows if r["agent"] == row["agent"]]
        assert int(row["opponents"]) == len(directional) == 4
        assert float(row["chips_per_hand"]) == pytest.approx(sum(float(r["chips_per_hand"]) for r in directional) / 4)
    with pytest.raises(FileExistsError):
        run(args)
    previous = (path / "pairwise.csv").read_bytes()
    summarize_run(path)
    assert (path / "pairwise.csv").read_bytes() == previous
    (path / "matches.jsonl").write_text(json.dumps(records[0]) + "\n")
    with pytest.raises(ValueError, match="full planned schedule"):
        summarize_run(path)


def test_cli_defaults_and_common_seed_manifest(monkeypatch):
    from leduc import tournament
    from leduc.runner import match_seeds

    calls = []
    monkeypatch.setattr(tournament, "run", calls.append)
    monkeypatch.setattr(sys, "argv", ["leduc-tournament", "--output", "unused"])
    tournament.main()
    settings, = calls
    assert settings.group == "offline" and (settings.matches, settings.hands) == (3, 12)
    assert settings.seed == 47012026
    expected = [3575006986, 2422483975, 1124307306]
    for group, pair_count in (("offline", 10), ("hosted", 11)):
        jobs = schedule(group, 3, 47012026)
        assert len(jobs) == pair_count * 3
        for offset in range(0, len(jobs), 3):
            assert [j["seed"] for j in jobs[offset:offset + 3]] == expected
    deals = [s for seed in expected for s in match_seeds(seed, 12, "independent")[1]]
    assert len(set(deals)) == len(deals) == 36


def test_matched_rejects_a_deal_collision_between_replicates(monkeypatch):
    import random
    from leduc import tournament

    rng = random.Random(123)
    a, b, c = (rng.getrandbits(32) for _ in range(3))
    candidates = {a: [20, 21], b: [21, 22], c: [23, 24]}
    monkeypatch.setattr(tournament, "match_seeds", lambda seed, hands, policy: ([], iter(candidates[seed])))

    class FixedBlind:
        def seed(self, seed):
            pass

        def reset(self):
            return {}, 0

    monkeypatch.setattr(tournament.rlcard, "make", lambda *args, **kwargs: FixedBlind())
    assert tournament.balanced_match_seeds(2, 123, 2) == [a, c]


def test_matched_logs_can_be_reaudited_offline(tmp_path):
    dest = tmp_path / "offline"
    args = Namespace(group="offline", protocol="matched", matches=2, hands=4, seed=83, output=dest)
    run(args)
    table_path = dest / "pairwise.csv"
    original = table_path.read_bytes()
    summarize_run(dest)
    assert table_path.read_bytes() == original
    with table_path.open() as stream:
        assert all(r["small_blind_hands"] == r["big_blind_hands"] == "4" for r in csv.DictReader(stream))
    log_path = dest / "logs" / "random-vs-bayesian-1.jsonl"
    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    next(e for e in events if e["type"] == "hand_start")["deal_seed"] ^= 1
    log_path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="deal seeds diverge"):
        summarize_run(dest)


def test_local_tournament_cannot_launch_a_hosted_match(tmp_path):
    with pytest.raises(ValueError, match="hosted_run"):
        run(Namespace(group="hosted", protocol="matched", matches=3, hands=12, seed=47012026, output=tmp_path))

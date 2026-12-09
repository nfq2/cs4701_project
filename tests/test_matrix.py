import csv
from io import StringIO
import json

import pytest

from leduc.matrix import PLAYERS, build_matrix, config_hash, evidence_csv, matrix_csv
from leduc.tournament import write_table
from leduc.ui import HumanGame


def save_pair(base, directory, group, a, b, configs, mean=1, interval=(-1, 3), hands_per_match=4):
    path = base / directory
    path.mkdir(parents=True)
    plan = {"group": group, "agents": configs, "deal_policy": "paired" if group == "offline" else "independent",
            "models_sha256": {}, "payoff_unit": "net chips per hand", "matches_per_pair": 2,
            "hands_per_match": hands_per_match, "schedule": [{"a": a, "b": b, "seed": s} for s in (11, 12)]}
    (path / "plan.json").write_text(json.dumps(plan))
    rows = []
    for index, (name, opponent) in enumerate(((a, b), (b, a))):
        low, high = interval
        rows.append({"agent": name, "opponent": opponent, "chips_per_hand": -mean if index else mean,
                     "ci95_low": -high if index else low, "ci95_high": -low if index else high,
                     "matches": 2, "hands": 2 * hands_per_match, "decisions": 11 + index,
                     "small_blind_hands": hands_per_match, "fallbacks": index if name.startswith("llm") else None})
    write_table(path / "pairwise.csv", rows)


def cells(rows):
    return {(r["agent"], r["opponent"]): r for r in rows}


def cohort(config, mean=2, interval=(-3, 7)):
    return {"opponent": "llm", "configuration_sha256": config_hash(config), "agent_configuration": config,
            "participants": 2 if interval is not None else 1, "hands": 19, "agent_fallbacks": 3, "agent_decisions": 31,
            "participant_mean_human_chips_per_hand": mean, "participant_mean_human_chips_per_hand_ci95": interval,
            "pooled_human_chips_per_hand": -0.5}


def test_square_includes_every_direction_with_missing_cells_and_blank_diagonal(tmp_path):
    save_pair(tmp_path, "tournament", "offline", "random", "cfr", {"random": {}, "cfr": {}}, mean=0)
    rows = build_matrix(tmp_path)
    assert [(r["agent"], r["opponent"]) for r in rows] == [(a, b) for a in PLAYERS for b in PLAYERS]
    data = list(csv.reader(StringIO(matrix_csv(rows))))
    assert len(data) == 9 and all(len(r) == 9 for r in data)
    assert data[1][1] == "" and data[1][7] == "0" and data[1][8] == "Missing"
    entries = list(csv.DictReader(StringIO(evidence_csv(rows))))
    assert len(entries) == 64
    recorded = cells(rows)["random", "cfr"]
    assert recorded["hands"] == 8 and recorded["replicates"] == 2
    assert recorded["agent_fallbacks"] is None and recorded["source"] == "tournament/pairwise.csv"


def test_uses_controlled_followup_without_pooling_pilot(tmp_path):
    config = {"llm": {"memory": "none"}, "llm-memory": {"memory": "full_visible_history"}}
    args = ("llm", "llm-memory", config)
    save_pair(tmp_path, "hosted", "hosted", *args, mean=-4, interval=(-7, 1))
    fallback = cells(build_matrix(tmp_path))["llm", "llm-memory"]
    assert fallback["source"] == "hosted/pairwise.csv" and fallback["chips_per_hand"] == -4
    save_pair(tmp_path, "hosted/blind-balanced", "hosted-direct", *args, mean=.25, interval=(-12, 12.5))
    data = cells(build_matrix(tmp_path))
    row = data["llm", "llm-memory"]
    assert row["source"] == "hosted/blind-balanced/pairwise.csv"
    assert row["chips_per_hand"] == .25 and row["hands"] == 8
    assert row["agent_fallbacks"] == 0 and row["opponent_fallbacks"] == 1
    reverse = data["llm-memory", "llm"]
    assert (reverse["ci95_low"], reverse["ci95_high"]) == (-12.5, 12)
    path = tmp_path / "hosted/blind-balanced/plan.json"
    direct = json.loads(path.read_text())
    direct["agents"]["llm"]["model"] = "different-provider-model"
    path.write_text(json.dumps(direct))
    comparable = cells(build_matrix(tmp_path))["llm", "llm-memory"]
    assert comparable["source"] == "hosted/pairwise.csv" and comparable["chips_per_hand"] == -4
    assert "different policy" in comparable["configuration_note"]


def test_reverses_participant_estimate_and_ci_and_keeps_cohorts_separate(tmp_path):
    policy = {"model": "frozen", "max_calls": 10, "prompt_sha256": "prompt"}
    save_pair(tmp_path, "hosted", "hosted", "llm", "random", {"llm": policy, "random": {}})
    different = {"model": "other", "max_calls": 10, "prompt_sha256": "prompt"}
    groups = [cohort(different, mean=99), cohort(policy)]
    data = cells(build_matrix(tmp_path, human_report={"by_opponent": groups}))
    human, ai = data["human", "llm"], data["llm", "human"]
    assert human["chips_per_hand"] == 2 and ai["chips_per_hand"] == -2
    assert (ai["ci95_low"], ai["ci95_high"]) == (-7, 3)
    assert human["replicate_unit"] == "participant" and human["replicates"] == 2 and human["hands"] == 19
    assert human["opponent_fallbacks"] == ai["agent_fallbacks"] == 3
    assert ai["opponent_decisions"] is None and len(json.loads(human["human_cohorts"])) == 2

    # Different request caps identify separate cohorts. No exact reference group is available.
    limited = cohort(dict(policy, max_calls=20), interval=None)
    groups = [limited, cohort(dict(policy, max_calls=30))]
    ambiguous = cells(build_matrix(tmp_path, human_report={"by_opponent": groups}))["human", "llm"]
    assert ambiguous["status"] == "configuration_mismatch" and ambiguous["chips_per_hand"] is None
    row = cells(build_matrix(tmp_path, human_report={"by_opponent": [limited]}))["human", "llm"]
    assert row["status"] == "measured" and row["ci95_low"] is None
    assert "different operational settings" in row["configuration_note"]
    mismatch = cells(build_matrix(tmp_path, human_report={"by_opponent": [cohort(different)]}))["human", "llm"]
    assert mismatch["status"] == "configuration_mismatch"


def test_refreshes_from_genuine_marked_sessions_and_ignores_unattributed_hands(tmp_path):
    # Test-only browser sessions. No fixture goes into the experiment evidence.
    logs = []
    for seed, participant in ((17, "P01"), (18, None)):
        path = tmp_path / f"test-{seed}.jsonl"
        logs.append(path)
        with path.open("w") as stream:
            game = HumanGame(seed=seed, log=stream, study_participant=participant)
            while not game.view()["over"]:
                actions = game.view()["legal_actions"]
                game.act("check" if "check" in actions else "call")
            if participant:
                payoff = game.total
    row = cells(build_matrix(tmp_path, human_logs=logs))["random", "human"]
    assert row["chips_per_hand"] == -payoff and row["hands"] == row["replicates"] == 1
    assert row["ci95_low"] is None
    assert cells(build_matrix(tmp_path, human_logs=[]))["human", "random"]["status"] == "missing"
    with pytest.raises(ValueError, match="either"):
        build_matrix(tmp_path, human_report={"by_opponent": []}, human_logs=logs)


def test_study_dir_exports_only_finalized_logs_and_requires_a_directory(tmp_path, monkeypatch):
    import sys
    from leduc.matrix import main

    study, output = tmp_path / "study", tmp_path / "exports"
    argv = ["leduc.matrix", "--experiments", str(tmp_path), "--study-dir", str(study), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    study.mkdir()
    (study / "human-pending.jsonl.partial").write_text("unfinished")
    for seed in (3, 2):
        with (study / f"human-{seed}.jsonl").open("w") as stream:
            game = HumanGame(seed=seed, log=stream, study_participant="P01")
            while not game.view()["over"]:
                legal = game.view()["legal_actions"]
                game.act("check" if "check" in legal else "call")
    main()
    with (output / "matchup-evidence.csv").open() as stream:
        human = next(r for r in csv.DictReader(stream) if r["agent"] == "human" and r["opponent"] == "random")
    assert human["hands"] == "2" and human["replicates"] == "1"
    assert human["source"].endswith("human-2.jsonl, human-3.jsonl")
    assert (output / "matchup-matrix.html").is_file()


def matched_pair(base, directory, a, b, hands=4):
    from leduc.agents import AGENTS
    from leduc.tournament import matched_deals

    table = {name: AGENTS["random"]["factory"]().configuration() for name in (a, b)}
    save_pair(base, directory, "offline" if directory == "tournament" else "hosted",
              a, b, table, hands_per_match=hands)
    path = base / directory / "plan.json"
    plan = json.loads(path.read_text())
    plan.update(protocol="matched", seed=4701, deal_policy="independent")
    for rep, job in enumerate(plan["schedule"], 1):
        job["replicate"] = rep
    plan["matched_deals"] = matched_deals(plan["schedule"], 2, hands)
    path.write_text(json.dumps(plan))
    return path, plan


def test_matched_plan_rejects_mixed_protocols_designs_and_realized_blind_imbalance(tmp_path):
    matched_pair(tmp_path, "tournament", "random", "cfr")
    path, plan = matched_pair(tmp_path, "hosted", "llm", "llm-memory")
    row = cells(build_matrix(tmp_path))["llm", "llm-memory"]
    assert "Shared independent deals" in row["configuration_note"]
    for change in ({"protocol": "legacy"}, {"deal_policy": "paired"}, {"seed": 333},
                   {"hands_per_match": 6}, {"matches_per_pair": 1},
                   {"matched_deals": []},
                   {"schedule": [dict(plan["schedule"][0], seed=42), plan["schedule"][1]]}):
        path.write_text(json.dumps({**plan, **change}))
        with pytest.raises(ValueError, match="(?i)matched"):
            build_matrix(tmp_path)

    # Even within a single stage, every pair must get the same seed at each replicate.
    extra = [{**job, "a": "llm", "b": "random", "seed": 100 + job["seed"]} for job in plan["schedule"]]
    path.write_text(json.dumps({**plan, "schedule": plan["schedule"] + extra}))
    with pytest.raises(ValueError, match="same distinct match seeds"):
        build_matrix(tmp_path)
    path.write_text(json.dumps(plan))
    table = path.with_name("pairwise.csv")
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["small_blind_hands"] = 7
    write_table(table, rows)
    with pytest.raises(ValueError, match="Unbalanced blind exposure"):
        build_matrix(tmp_path)


def test_matched_human_scores_use_only_verified_blocks(tmp_path):
    from leduc.agents import RandomAgent
    from leduc.guided_study import GuidedStudy
    from leduc.human_study import analyze

    matched_pair(tmp_path, "tournament", "random", "cfr", hands=12)
    directory = tmp_path / "human"
    study = GuidedStudy(directory, 12, lambda name: RandomAgent())
    try:
        state = study.dispatch("/api/study/start", {"experience": "never", "outside_team": True})
        while not state["completed_blocks"]:
            state = (study.dispatch("/api/next", {}) if state["game"]["over"]
                     else study.dispatch("/api/action", {"action": "fold"}))
    finally:
        study.close()
    finished, = directory.glob("human-*.jsonl")
    legacy = directory / "human-legacy.jsonl"
    with legacy.open("w") as stream:
        game = HumanGame(log=stream, seed=543, study_participant="P02")
        for i in range(4):
            if i:
                game.next_hand()
            while not game.view()["over"]:
                game.act("fold")
    logs = [finished, legacy]
    row = cells(build_matrix(tmp_path, human_logs=logs))["human", "random"]
    assert row["status"] == "measured" and row["replicates"] == 1 and row["hands"] == 12
    reference = json.loads((tmp_path / "tournament" / "plan.json").read_text())
    assert row["planned_hands"] == reference["matches_per_pair"] * reference["hands_per_match"]
    assert row["agent_small_blind_hands"] == row["opponent_small_blind_hands"] == 6
    selected = analyze(logs, block_hands=12)
    assert cells(build_matrix(tmp_path, human_report=selected))["human", "random"]["chips_per_hand"] == row["chips_per_hand"]
    with pytest.raises(ValueError, match="verified 12-hand block protocol"):
        build_matrix(tmp_path, human_report=analyze(logs))
    selected["by_opponent"][0]["hands_as_small_blind"] = 12
    with pytest.raises(ValueError, match="balanced 12-hand block"):
        build_matrix(tmp_path, human_report=selected)

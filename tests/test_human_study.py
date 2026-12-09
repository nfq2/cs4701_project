import json

import pytest

from leduc.human_study import analyze
from leduc.ui import HumanGame


def complete_hands(game, count):
    for index in range(count):
        if index:
            game.next_hand()
        while not game.view()["over"]:
            legal = game.view()["legal_actions"]
            game.act("check" if "check" in legal else "call")
    return game.total


def test_pool_within_person_then_across_people(tmp_path):
    paths, gains = [], []
    for idx, (code, hands) in enumerate([("P01", 2), ("P01", 3), ("P02", 1), (None, 3)]):
        path = tmp_path / f"human-{idx}.jsonl"
        paths.append(path)
        with path.open("w") as log:
            game = HumanGame(seed=idx, log=log, study_participant=code)
            gains.append(complete_hands(game, hands))
    report = analyze(paths)
    assert report["participant_count"] == 2
    assert report["omitted_unattributed_hands"] == 3
    assert [row["sessions"] for row in report["by_participant"]] == [2, 1]
    result, = report["by_opponent"]
    assert result["agent_configuration"]["agent_class"] == "RandomAgent"
    assert result["hands"] == 6
    assert result["hands_in_seat_zero"] == 4
    assert result["pooled_human_chips_per_hand"] == sum(gains[:3]) / 6
    human_means = [(gains[0] + gains[1]) / 5, gains[2]]
    assert result["participant_mean_human_chips_per_hand"] == pytest.approx(sum(human_means) / 2)
    assert len(result["participant_mean_human_chips_per_hand_ci95"]) == 2
    assert analyze(paths[:1])["by_opponent"][0]["participant_mean_human_chips_per_hand_ci95"] is None
    with pytest.raises(ValueError, match="Repeated session seed"):
        analyze([paths[0], paths[0]])


def test_switch_preserves_participant_collects_independent_deals_and_keeps_metadata_private(tmp_path, monkeypatch):
    new_seeds = iter([419, 733])
    monkeypatch.setattr("leduc.ui.secrets.randbits", lambda bits: next(new_seeds))
    path = tmp_path / "human.jsonl"
    with path.open("w") as log:
        game = HumanGame(seed=92, log=log, study_participant="P01", poker_experience="occasionally")
        complete_hands(game, 2)
        assert "study_participant" not in game.change_opponent("qlearning")
        complete_hands(game, 2)
        game.restart()
    headers = [event for line in path.read_text().splitlines()
               if (event := json.loads(line))["type"] == "session_start"]
    assert [event["seed"] for event in headers] == [92, 419, 733]
    assert all(event["study_participant"] == "P01" for event in headers)
    report = analyze([path])
    assert report["participant_count"] == 1
    assert {row["opponent"] for row in report["by_opponent"]} == {"qlearning", "random"}
    assert all(row["poker_experience"] == "occasionally" for row in report["by_participant"])


def test_drops_unfinished_hand_and_excludes_unattributed_legacy_sessions(tmp_path):
    path = tmp_path / "browser.jsonl"
    with path.open("w") as log:
        # Old browsers could start another session without a session_end marker.
        old = HumanGame(seed=123, log=log)
        complete_hands(old, 1)
        HumanGame(seed=123, log=log, study_participant="P09")
    report = analyze([path])
    assert report["participant_count"] == 0
    assert report["omitted_unattributed_hands"] == 1
    assert report["empty_participant_sessions"] == 1
    assert report["by_opponent"] == []


def test_detects_missing_hand_in_closed_session(tmp_path):
    path = tmp_path / "browser.jsonl"
    with path.open("w") as log:
        game = HumanGame(seed=42, log=log, study_participant="P01")
        complete_hands(game, 2)
        game.restart()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    stop = next(i for i, e in enumerate(records) if e["type"] == "session_end")
    start = next(i for i, e in enumerate(records) if e["type"] == "hand_start" and e["hand_index"] == 1)
    path.write_text("".join(json.dumps(e) + "\n" for e in records[:start] + records[stop:]))
    with pytest.raises(ValueError, match="summary disagrees"):
        analyze([path])


def test_matched_filter_excludes_other_durations_unmarked_and_incomplete_sessions(tmp_path):
    from leduc.human_study import block_protocol
    paths = []
    for i, (hands, declared, close) in enumerate([
            (4, None, True), (12, 12, True), (4, 4, True), (12, None, True), (8, 12, False)]):
        path = tmp_path / f"human-{i}.jsonl"
        with path.open("w") as stream:
            game = HumanGame(seed=770+i, log=stream, study_participant=f"P{i:02d}",
                             fixed_small_blind_seat=i % 2, planned_block_hands=declared)
            complete_hands(game, hands)
            if close:
                game.emit({"type": "session_end", "opponent": "random", "reason": "study_block_complete",
                           "completed": hands, "total_chips": game.total})
        paths.append(path)
    results = analyze(paths, block_hands=12)
    assert results["block_protocol"] == block_protocol(12)
    assert results["participant_count"] == 1 and results["by_opponent"][0]["hands"] == 12
    assert results["omitted_protocol_sessions"] == 4 and results["omitted_protocol_hands"] == 28
    assert results["by_opponent"][0]["hands_as_small_blind"] == 6
    historical = analyze(paths, block_hands=4)
    assert historical["participant_count"] == 2 and historical["by_opponent"][0]["hands"] == 8
    assert analyze(paths)["observed_guided_block_lengths"] == {4: 2, 12: 2}

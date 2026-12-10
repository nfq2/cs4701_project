from argparse import Namespace
import json

import pytest

from leduc.human_study import analyze
from leduc.merge_study import merge_study
from leduc.tournament import run

from test_plot_results import study_block


def matched_dir(tmp_path):
    matched = tmp_path / "matched"
    run(Namespace(group="offline", protocol="matched", output=matched / "tournament",
                  seed=820, hands=2, matches=2))
    return matched


def test_adds_new_participant_once_and_rebuilds_matrix(tmp_path):
    matched = matched_dir(tmp_path)
    other_laptop = tmp_path / "p01.jsonl"
    study_block(other_laptop, "P01", 11)
    (matched / "human.json").write_text(json.dumps(analyze([other_laptop], block_hands=2)))
    study = tmp_path / "study"
    study.mkdir()
    study_block(study / "human-P02-01.jsonl", "P02", 19)

    merged = merge_study(matched, study)
    assert {r["participant"] for r in merged["by_participant"]} == {"P01", "P02"}
    assert merged["by_opponent"][0]["hands"] == 4
    assert json.loads((matched / "human.json").read_text()) == merged
    assert "human" in (matched / "matrix" / "matchup-evidence.csv").read_text()

    # Running again, or with P01's copied block present, does not double-count.
    (study / "human-P01-01.jsonl").write_bytes(other_laptop.read_bytes())
    again = merge_study(matched, study)
    assert again["participant_count"] == 2 and again["by_opponent"][0]["hands"] == 4


def test_rejects_empty_study_directory(tmp_path):
    matched = matched_dir(tmp_path)
    (tmp_path / "study").mkdir()
    with pytest.raises(ValueError, match="No finalized study blocks"):
        merge_study(matched, tmp_path / "study")

from argparse import Namespace
import csv
import json
import os
from pathlib import Path

import pytest

from leduc import plot_results
from leduc.human_study import analyze, merge_matched_reports
from leduc.tournament import run
from leduc.ui import HumanGame


def study_block(path, code, seed):
    with path.open("x") as log:
        game = HumanGame(log=log, study_participant=code, planned_block_hands=2,
                         fixed_small_blind_seat=0, seed=seed)
        for i in range(2):
            if i:
                game.next_hand()
            while not game.view()["over"]:
                legal = game.view()["legal_actions"]
                game.act("check" if "check" in legal else "call")
        game.emit({"type": "session_end", "reason": "study_block_complete", "opponent": "random",
                   "completed": 2, "total_chips": game.total})


def test_plot_command_adds_new_people_to_saved_results_and_preserves_pending(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    matched = Path("experiments/matched")
    run(Namespace(group="offline", protocol="matched", output=matched / "tournament",
                  seed=820, hands=2, matches=2))
    first = tmp_path / "other_laptop.jsonl"
    study_block(first, "P01", 11)
    (matched / "human.json").write_text(json.dumps(analyze([first], block_hands=2)))
    directory = Path("results/study-matched")
    directory.mkdir(parents=True)
    second = directory / "human-P02-01.jsonl"
    study_block(second, "P02", 19)
    output = tmp_path / "MATLAB output's files"
    output.mkdir()
    retired = ("benchmark.csv", "offline-payoffs.png", "offline-payoffs.fig")
    for name in (*retired, "my-plot.fig"):
        (output / name).touch()
    arguments = ["--prepare-only", "--output", str(output)]
    plot_results.main(arguments)
    with (output / "matchup.csv").open() as stream:
        cells = {(r["agent"], r["opponent"]): r for r in csv.DictReader(stream)}
    human = cells["human", "random"]
    assert human["hands"] == human["planned_hands"] == "4" and human["replicates"] == "2"
    assert cells["llm", "human"]["status"] == "missing"
    assert cells["llm", "human"]["chips_per_hand"] == "NaN"
    assert (output / plot_results.RENDERER).is_file()
    assert not (output / "hosted.csv").exists()
    assert all(not (output / name).exists() for name in retired)
    assert (output / "my-plot.fig").exists()
    assert "all-matchups.fig" in json.loads((output / "figure-status.json").read_text())["missing_outputs"]
    # A copied P01 block must not double the participant count.
    (directory / "human-P01-01.jsonl").write_bytes(first.read_bytes())
    plot_results.main(arguments)
    with (output / "matchup.csv").open() as stream:
        assert next(r for r in csv.DictReader(stream) if r['agent']=='human' and r['opponent']=='random')['hands'] == '4'


def test_ambiguous_participant_code_cannot_be_pooled(tmp_path):
    first = tmp_path / "first"
    study_block(first, "P01", 11)
    other = json.loads(json.dumps(analyze([first], block_hands=2)))
    # Same local code, different observed outcome.
    for section in ("by_participant", "by_opponent"):
        row = other[section][0]
        row["human_chips"] += 2
        for key in list(row):
            if key.endswith("chips_per_hand"):
                row[key] += 1
    with pytest.raises(ValueError, match="Conflicting participant"):
        merge_matched_reports(analyze([first], block_hands=2), other, 2)


def test_raw_match_drift_fails_before_republishing(tmp_path):
    matched = tmp_path / "matched"
    run(Namespace(group="offline", protocol="matched", output=matched / "tournament",
                  seed=930, hands=2, matches=1))
    output = tmp_path / "export"
    arguments = ["--prepare-only", "--experiments", str(matched), "--secondary-dir", str(tmp_path / "none"),
                 "--local-only", "--output", str(output)]
    plot_results.main(arguments)
    old = (output / "matchup.csv").read_bytes()
    path = matched / "tournament" / "matches.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["seed"] += 1
    path.write_text("".join(json.dumps(r)+"\n" for r in records))
    with pytest.raises(SystemExit, match="1"):
        plot_results.main(arguments)
    assert (output / "matchup.csv").read_bytes() == old


def test_matlab_command_uses_argument_boundaries_and_flags_stale_files(tmp_path, monkeypatch):
    output = tmp_path / "quoted ' output"
    output.mkdir()
    (output / plot_results.RENDERER).touch()
    (output / "matchup.csv").touch()
    for stem in ("all-matchups", "human-vs-agents"):
        for suffix in (".fig", ".png"):
            p = output / (stem + suffix)
            p.touch()
            os.utime(p, (1, 1))
    unrelated = output / "my custom plot.fig"
    unrelated.touch()
    state = plot_results.figure_status(output)
    assert "all-matchups.fig" in state["stale_outputs"]
    monkeypatch.setattr(plot_results, "prepare", lambda _: output)
    monkeypatch.setattr(plot_results, "matlab_executable", lambda _: "/path to/MATLAB")
    def launch(arguments, cwd, check):
        assert arguments == ["/path to/MATLAB", "-sd", str(output), "-batch", "render_leduc_figures(pwd, pwd)"]
        assert cwd == output and check
        for stem in ("all-matchups", "human-vs-agents"):
            for suffix in (".fig", ".png"):
                (output / (stem + suffix)).touch()
    monkeypatch.setattr(plot_results.subprocess, "run", launch)
    plot_results.main([])
    assert json.loads((output / "figure-status.json").read_text()) == {"missing_outputs": [], "stale_outputs": []}
    assert unrelated.exists()


def test_octave_pngs_use_runtime_bin_for_graphics_helpers(tmp_path, monkeypatch):
    output = tmp_path / "chart inputs with spaces"
    output.mkdir()
    (output / plot_results.RENDERER).touch()
    (output / "matchup.csv").touch()
    monkeypatch.setattr(plot_results, "prepare", lambda _: output)
    binary = str(tmp_path / "conda prefix" / "bin" / "octave-cli")
    (tmp_path / "conda prefix" / "conda-meta").mkdir(parents=True)
    monkeypatch.setattr(plot_results, "octave_executable", lambda requested: binary)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    def launch(arguments, cwd, env, check):
        assert arguments[:4] == [binary, "-f", "-H", "--eval"]
        assert "available_graphics_toolkits" in arguments[-1] and "render_leduc_figures(pwd, pwd)" in arguments[-1]
        assert env["PATH"].split(os.pathsep)[0] == str(Path(binary).parent)
        assert env["OCTAVE_HOME"] == str(Path(binary).parent.parent)
        assert cwd == output and check
        for stem in ("all-matchups", "human-vs-agents"):
            (output / (stem + ".png")).touch()
    monkeypatch.setattr(plot_results.subprocess, "run", launch)
    plot_results.main(["--octave", binary])
    assert set(json.loads((output / "figure-status.json").read_text())["missing_outputs"]) == {
        "all-matchups.fig", "human-vs-agents.fig",
    }

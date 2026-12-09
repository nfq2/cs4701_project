from argparse import Namespace
import json
import subprocess

import pytest

from leduc import evaluate


def options(path, stages=None):
    return Namespace(output=path, stages=stages, workers=1, human_logs=None, env_file=None)


def test_default_is_the_local_matched_tournament(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate, "run_module", lambda module, *args: calls.append((module, args)))
    evaluate.run(options(tmp_path))
    assert calls == [("leduc.tournament", ("--output", tmp_path / "tournament"))]


def test_secondary_learning_and_calibration_stages(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate, "run_module", lambda module, *args: calls.append((module, args)))
    monkeypatch.setattr(evaluate, "run_supervised", lambda dest: calls.append(("supervised", (dest,))))
    evaluate.run(options(tmp_path, ["qlearning", "supervised", "bayesian"]))
    assert [name for name, _ in calls] == [
        "leduc.agents.reinforcement_learning.experiment", "supervised", "leduc.agents.bayesian.experiment"]
    assert not (tmp_path / "matrix").exists()


def test_output_collision_in_later_stage_prevents_hosted_calls(tmp_path, monkeypatch):
    (tmp_path / "tournament").mkdir()
    monkeypatch.setattr(evaluate, "run_module", lambda *args: pytest.fail("Unexpected run"))
    with pytest.raises(ValueError, match="Results already exist"):
        evaluate.run(options(tmp_path, ["hosted", "tournament"]))


def test_human_stage_requires_logs(tmp_path):
    with pytest.raises(ValueError, match="human-logs"):
        evaluate.run(options(tmp_path, ["human"]))


def test_matched_hosted_refuses_archived_output_before_play(tmp_path, monkeypatch):
    tournament = tmp_path / "tournament"
    tournament.mkdir()
    (tournament / "plan.json").write_text(json.dumps({"group": "offline", "payoff_unit": "net chips per hand"}))
    monkeypatch.setattr(evaluate, "run_module", lambda *args: pytest.fail("Unexpected live run"))
    with pytest.raises(ValueError, match="separate output root"):
        evaluate.run(options(tmp_path, ["hosted"]))


def test_hosted_stage_routes_to_durable_runner_on_fresh_and_existing_destinations(tmp_path, monkeypatch):
    dest = tmp_path / "hosted"
    args = options(tmp_path, ["hosted"])
    args.env_file = tmp_path / ".env"
    calls = []
    def fake_runner(module, *cmd):
        calls.append((module, cmd))
        dest.mkdir(exist_ok=True)
    monkeypatch.setattr(evaluate, "run_module", fake_runner)
    evaluate.run(args)
    evaluate.run(args)
    assert calls == [("leduc.hosted_run", ("--output", dest, "--env-file", args.env_file))] * 2


def test_hosted_cooldown_refreshes_matrix_and_preserves_exit_code(tmp_path, monkeypatch):
    dest = tmp_path / "hosted"
    dest.mkdir()
    (dest / "partial-results.json").write_text("{}")
    def cooldown(*args):
        raise subprocess.CalledProcessError(75, "leduc.hosted_run")
    monkeypatch.setattr(evaluate, "run_module", cooldown)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        evaluate.run(options(tmp_path, ["hosted"]))
    assert exc.value.returncode == 75 and (tmp_path / "matrix" / "matchup-matrix.csv").is_file()


def test_combined_run_reuses_a_verified_local_tournament_on_resume(tmp_path, monkeypatch):
    from leduc import tournament
    local = Namespace(group="offline", protocol="matched", matches=3, hands=12, seed=47012026,
                      output=tmp_path / "tournament")
    tournament.run(local)
    previous = (local.output / "matches.jsonl").read_bytes()
    calls = []
    monkeypatch.setattr(evaluate, "run_module", lambda module, *args: calls.append(module))
    evaluate.run(options(tmp_path, ["tournament", "hosted"]))
    assert calls == ["leduc.hosted_run"] and (local.output / "matches.jsonl").read_bytes() == previous

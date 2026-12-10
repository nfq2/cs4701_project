"""Prepare the project's research tables and render them with MATLAB."""

import argparse
import csv
from importlib.resources import files
import json
from math import isclose, isfinite
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .responses import SITUATIONS, response_counts

from leduc.matrix import build_matrix, load_plans
from leduc.partial_results import FILENAME, read_partial
from leduc.tournament import HOSTED, OFFLINE, summarize


MATCH_FIELDS = ("agent", "opponent", "status", "chips_per_hand", "ci95_low", "ci95_high",
                "hands", "replicates", "planned_replicates", "planned_hands", "replicate_unit",
                "agent_decisions", "agent_fallbacks", "opponent_decisions", "opponent_fallbacks")
HOST_FIELDS = ("agent", "opponent", "status", "replicates", "planned_replicates", "hands",
               "chips_per_hand", "ci95_low", "ci95_high", "decisions", "model_actions", "fallbacks",
               "api_calls", "prompt_tokens", "completion_tokens", "mean_decision_ms",
               "mean_provider_ms_per_call", "pacing_seconds")
COLUMNS = {
    "matchup": MATCH_FIELDS,
    "agent-response-counts": ("situation", "agent", "decisions", "fold", "check", "call", "raise"),
    "extended-standings": ("agent", "chips_per_hand", "ci95_low", "ci95_high"),
    "extended-pairwise": ("agent", "opponent", "hands", "chips_per_hand", "ci95_low", "ci95_high"),
    "hosted": HOST_FIELDS,
    "qlearning": ("split", "alpha", "gamma", "training_seed", "match_seed", "training_hands",
                  "opponent", "chips_per_hand", "match_hands"),
    "supervised": ("seed", "training_hands", "method", "opponent", "chips_per_hand",
                   "top_action_agreement", "sampled_action_accuracy", "cross_entropy",
                   "match_hands", "test_decisions"),
    "bayesian": ("forecast", "model", "bin", "count", "mean_confidence", "accuracy",
                 "decisions", "mean_log_loss", "mean_brier"),
}
TEXT_FIELDS = {"situation", "agent", "opponent", "status", "replicate_unit", "split", "method", "forecast", "model"}
RENDERER = "render_leduc_figures.m"
FIGURES = {"all-matchups": "matchup", "human-vs-agents": "matchup",
           "qlearning-checkpoints": "qlearning", "supervised-data-size": "supervised",
           "bayesian-calibration": "bayesian", "hosted-decisions": "hosted"}


FIGURES.update({f"agent-response-{key}": "agent-response-counts" for key in SITUATIONS})
FIGURES.update({"extended-standings": "extended-standings", "extended-matchups": "extended-pairwise"})


def extended_rows(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            yield {k: row[k] if k in TEXT_FIELDS else float(row[k]) for k in fields}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def full_summary(directory, plan):
    """Recompute complete tournament estimates from the ordered match records."""
    with (directory / "matches.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    jobs = [{key: r[key] for key in ("a", "b", "replicate", "seed")} for r in records]
    if jobs != plan["schedule"]:
        raise ValueError(f"Completed match list differs from the schedule in {directory}")
    for record in records:
        hands, a, b = record["hands"], record["a"], record["b"]
        if hands != plan["hands_per_match"] or set(record["agents"]) != {a, b}:
            raise ValueError(f"Invalid match length or players in {directory}")
        stats = record["agents"]
        if stats[a]["total_chips"] != -stats[b]["total_chips"]:
            raise ValueError(f"Payoffs do not sum to zero in {directory}")
        for s in stats.values():
            if not isclose(s["chips_per_hand"], s["total_chips"] / hands, abs_tol=1e-12):
                raise ValueError(f"Total chips disagree with the per-hand payoff in {directory}")
            # Matched blocks alternate seats evenly.
            s["small_blind_hands"] = hands // 2
    return {(r["agent"], r["opponent"]): r for r in summarize(records)}


def check_estimate(row, source):
    for field, reported in (("chips_per_hand", "chips_per_hand"), ("ci95_low", "ci95_low"),
                            ("ci95_high", "ci95_high"), ("hands", "hands"),
                            ("replicates", "matches"), ("agent_decisions", "decisions"),
                            ("agent_fallbacks", "fallbacks")):
        value, expected = row[field], source[reported]
        if value != expected and (value is None or expected is None
                                  or not isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError(f"{row['agent']} vs {row['opponent']}: {field} differs from match records.")


def hosted_rows(rows, directory, plan):
    if (directory / FILENAME).is_file():
        entries = read_partial(directory, plan)["pairwise"]
        summaries = {(r["agent"], r["opponent"]): r for r in entries}
    elif (directory / "pairwise.csv").is_file():
        summaries = full_summary(directory, plan)
    else:
        summaries = {}
    for row in rows:
        a, b = row["agent"], row["opponent"]
        if a not in HOSTED or a == b or b == "human":
            continue
        data = {}
        if row["status"] == "measured":
            data = summaries[a, b]
            check_estimate(row, data)
        yield {**data, **row}


def qlearning_rows(report):
    for split in ("development", "held_out"):
        for trial in report[split]:
            for ck in trial["checkpoints"]:
                for opponent, payoff in ck["chips_per_hand"].items():
                    yield {"split": split, "alpha": trial["alpha"], "gamma": trial["gamma"],
                           "training_seed": trial["training_seed"], "match_seed": trial["match_seed"],
                           "training_hands": ck["training_hands"], "opponent": opponent,
                           "chips_per_hand": payoff, "match_hands": report["hands_per_evaluation_match"]}


def supervised_rows(report):
    for trial in report["data_size_experiment"]:
        for method in ("mlp", "lookup"):
            s = trial[method]
            for opponent, payoff in s["chips_per_hand"].items():
                yield {**s, "method": method, "seed": trial["seed"], "training_hands": trial["training_hands"],
                       "opponent": opponent, "chips_per_hand": payoff, "match_hands": report["match_hands"],
                       "test_decisions": report["split_sizes"]["test"]["decisions"]}


def bayesian_rows(report):
    action = report["action_forecast"]
    action_scores = action["held_out"]["all"]
    forecasts = {"action": {"deployed": action_scores[str(action["deployed_alpha"])],
                            "selected": action_scores[str(action["selected_alpha"])],
                            "uniform_legal": action_scores["uniform_legal"]},
                 "opponent_rank": report["opponent_rank_forecast"]["scores"]["all"]}
    for forecast, models in forecasts.items():
        for model, scores in models.items():
            for bucket in scores["reliability"]:
                yield {**scores, **bucket, "forecast": forecast, "model": model}


def write_table(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            record = {}
            for field in fields:
                value = row.get(field)
                if field not in TEXT_FIELDS and value is not None and not isfinite(value):
                    raise ValueError(f"Invalid {field} value for {path.name}")
                record[field] = value if value is not None else ("" if field in TEXT_FIELDS else "NaN")
            writer.writerow(record)


def prepare(args):
    root = args.experiments
    plans, hands = load_plans(root)
    if hands is None:
        raise ValueError(f"Expected a matched tournament or hosted plan in {root}.")
    if args.human_report is not None:
        matrix = build_matrix(root, human_report=args.human_report)
        source = f"saved human report {args.human_report}"
    else:
        directory = args.study_dir or Path("results/study-matched")
        if args.study_dir is not None and not directory.is_dir():
            raise ValueError(f"Study directory does not exist: {directory}")
        logs = sorted(directory.glob("human-*.jsonl"))
        matrix = build_matrix(root, human_logs=logs, include_saved_humans=not args.local_only)
        source = (f"eligible logs in {directory}" if args.local_only else
                  f"eligible logs in {directory} and any saved matched aggregate (unique participant blocks)")
    tables = {"matchup": matrix, "agent-response-counts": response_counts(root)}
    for name in ("standings", "pairwise"):
        path = args.secondary_dir / "extended" / "local" / f"{name}.csv"
        if path.is_file():
            table = f"extended-{name}"
            tables[table] = extended_rows(path, COLUMNS[table])
    offline = [r for r in matrix if r["agent"] in OFFLINE and r["opponent"] in OFFLINE and r["status"] == "measured"]
    if offline:
        summaries = full_summary(root / "tournament", plans["tournament"])
        for row in offline:
            check_estimate(row, summaries[row["agent"], row["opponent"]])
    if "hosted" in plans:
        tables["hosted"] = hosted_rows(matrix, root / "hosted", plans["hosted"])

    learning = args.learning_dir or args.secondary_dir / "learning"
    if args.learning_dir and not learning.is_dir():
        raise ValueError(f"Learning directory does not exist: {learning}")
    for stem, reader in (("qlearning", qlearning_rows), ("supervised", supervised_rows)):
        path = learning / f"{stem}.json"
        if path.is_file():
            tables[stem] = reader(read_json(path))
    bayesian = args.bayesian_report or args.secondary_dir / "bayesian" / "calibration.json"
    if args.bayesian_report or bayesian.is_file():
        tables["bayesian"] = bayesian_rows(read_json(bayesian))

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Validate the entire next export before replacing any existing tables.
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        for name, rows in tables.items():
            write_table(staging / f"{name}.csv", COLUMNS[name], rows)
        (staging / RENDERER).write_bytes(files(__package__).joinpath(RENDERER).read_bytes())
        for path in staging.iterdir():
            current = output / path.name
            if not current.is_file() or current.read_bytes() != path.read_bytes():
                path.replace(current)
        for name in COLUMNS.keys() - tables.keys():
            (output / f"{name}.csv").unlink(missing_ok=True)
        for retired in ("benchmark.csv", "offline-payoffs.png", "offline-payoffs.fig"):
            (output / retired).unlink(missing_ok=True)
    print(f"Prepared {len(tables)} figure tables in {output}. Human source: {source}.")
    return output


def figure_status(output):
    """Describe existing editable files without deleting edits when inputs change."""
    missing, stale = [], []
    renderer_time = (output / RENDERER).stat().st_mtime_ns
    for name, table in FIGURES.items():
        data = output / f"{table}.csv"
        expected = data.is_file()
        if table == "hosted" and expected:
            with data.open(encoding="utf-8", newline="") as src:
                expected = any(row["status"] == "measured" for row in csv.DictReader(src))
        for suffix in (".png", ".fig"):
            path = output / (name + suffix)
            if path.is_file():
                if not expected or path.stat().st_mtime_ns < max(renderer_time, data.stat().st_mtime_ns):
                    stale.append(path.name)
            elif expected:
                missing.append(path.name)
    status = {"missing_outputs": missing, "stale_outputs": stale}
    (output / "figure-status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    if stale:
        print("These earlier figure files need regeneration: " + ", ".join(stale))
    return status


def matlab_executable(requested):
    if requested:
        executable = shutil.which(requested)
        if not executable:
            raise ValueError(f"Cannot execute the supplied MATLAB binary: {requested}")
        return str(Path(executable).resolve())
    executable = shutil.which("matlab")
    if executable:
        return executable
    if sys.platform == "darwin":
        for binary in sorted(Path("/Applications").glob("MATLAB*.app/bin/matlab"), reverse=True):
            if shutil.which(str(binary)):
                return str(binary)
    return None


def octave_executable(requested):
    if requested:
        path = shutil.which(requested)
        if not path:
            raise ValueError(f"Cannot execute the supplied Octave binary: {requested}")
        return str(Path(path).resolve())
    for name in ("octave-cli", "octave"):
        path = shutil.which(name)
        if path:
            return path
    return shutil.which(str(Path(sys.prefix) / "octave" / "bin" / "octave-cli"))


def render(output, matlab, octave):
    try:
        if matlab:
            subprocess.run([matlab, "-sd", str(output), "-batch", "render_leduc_figures(pwd, pwd)"],
                           cwd=output, check=True)
        else:
            environment = os.environ.copy()
            binary_dir = Path(octave).resolve().parent
            environment["PATH"] = str(binary_dir) + os.pathsep + environment.get("PATH", "")
            if (binary_dir.parent / "conda-meta").is_dir():
                # Mirror conda-forge's octave_activate.sh for the relocatable package.
                environment["OCTAVE_HOME"] = str(binary_dir.parent)
            call = "render_leduc_figures(pwd, pwd);"
            if not environment.get("DISPLAY") and not environment.get("WAYLAND_DISPLAY"):
                call = ("if any(strcmp(available_graphics_toolkits(), 'gnuplot')), "
                        "graphics_toolkit('gnuplot'); end; " + call)
            subprocess.run([octave, "-f", "-H", "--eval", call], cwd=output, env=environment, check=True)
    finally:
        status = figure_status(output)
    incomplete = status["missing_outputs"] + status["stale_outputs"]
    if any(matlab or name.endswith(".png") for name in incomplete):
        raise ValueError(f"Renderer did not produce all current outputs. See {output / 'figure-status.json'}.")
    print("MATLAB produced current PNG and FIG files." if matlab else
          "Octave produced current PNG files. Run the exported function in MATLAB for editable FIG files.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", "--matched-dir", type=Path, default=Path("experiments/matched"),
                        help="Matched experiment root (default: experiments/matched)")
    parser.add_argument("--secondary-dir", type=Path, default=Path("experiments"),
                        help="Root for optional learning and Bayesian calibration results")
    parser.add_argument("--learning-dir", type=Path, help="Override the learning report directory")
    parser.add_argument("--bayesian-report", type=Path, help="Override the Bayesian calibration JSON")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--study-dir", type=Path, help="Directory of eligible logs to include with the saved study")
    group.add_argument("--human-report", type=Path, help="Use only this saved matched human aggregate")
    parser.add_argument("--local-only", action="store_true", help="Use only local participant logs; ignore saved human.json")
    parser.add_argument("--output", type=Path, default=Path("results/matlab-figures"))
    parser.add_argument("--prepare-only", action="store_true", help="Export the portable tables and MATLAB function")
    engine = parser.add_mutually_exclusive_group()
    engine.add_argument("--matlab", help="MATLAB executable name or path")
    engine.add_argument("--octave", help="Octave executable name or path for PNG export")
    args = parser.parse_args(argv)
    if args.local_only and args.human_report:
        parser.error("--local-only and --human-report select different sources.")
    try:
        output = prepare(args)
        matlab = None if args.prepare_only or args.octave else matlab_executable(args.matlab)
        octave = None if args.prepare_only or matlab else octave_executable(args.octave)
        if matlab or octave:
            render(output, matlab, octave)
        else:
            figure_status(output)
            if not args.prepare_only:
                print("MATLAB and Octave were not found. Figures have not been rendered.")
            print("In MATLAB, change to the export directory and run render_leduc_figures(pwd, pwd).")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

"""Run the matched Leduc evaluation and related experiments."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from leduc.agents.supervised.generate_data import generate_dataset
from leduc.human_study import block_protocol
from leduc.matrix import build_matrix, load_plans, write_matrix
from leduc.tournament import DEFAULT_SCHEDULE_SEED, MATCHED_HANDS, MATCHED_REPLICATES, summarize_run


STAGE_OUTPUTS = {
    "tournament": "tournament",
    "qlearning": "learning/qlearning.json",
    "supervised": "learning/supervised.json",
    "bayesian": "bayesian/calibration.json",
    "hosted": "hosted",
    "human": "human.json",
}
MATRIX_STAGES = {"tournament", "hosted", "human"}


def run_module(module, *arguments):
    subprocess.run([sys.executable, "-m", module, *map(str, arguments)], check=True)


def run_supervised(output):
    # The data-size sweep regenerates independent CFR games. Temporary models
    # are never loaded as the frozen tournament policies.
    with TemporaryDirectory(dir=output.parent, prefix="leduc-cfr-") as temp:
        folder = Path(temp)
        split_args = []
        for split, hands, seed in (("train", 6000, 47010), ("validation", 1000, 47011),
                                   ("test", 1000, 47012)):
            path = folder / f"{split}.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                generate_dataset(stream, hands=hands, seed=seed, split=split)
            split_args.extend([f"--{split}", path])
        report = folder / "report.json"
        run_module("leduc.agents.supervised.train", *split_args,
                   "--output", folder / "model.json", "--report", report,
                   "--experiment-seeds", 4701, 4702, 4703,
                   "--validation-learning-rates", 0.05, 0.15, 0.30)
        # Publish the complete result atomically without replacing any prior run.
        output.hardlink_to(report)


def run(args):
    stages = args.stages or ["tournament"]
    if len(set(stages)) != len(stages):
        raise ValueError("Choose each stage once.")
    if args.workers < 1:
        raise ValueError("--workers must be positive.")
    if bool(args.human_logs) != ("human" in stages):
        raise ValueError("Use --stages human and --human-logs together.")
    for source in args.human_logs or ():
        if not source.is_file():
            raise ValueError(f"Missing browser log: {source}")
    existing_tournament = args.output / "tournament"
    reuse_tournament = ({"hosted", "tournament"}.issubset(stages)
                        and (existing_tournament / "matches.jsonl").is_file()
                        and (existing_tournament / "plan.json").is_file())
    for stage in stages:
        destination = args.output / STAGE_OUTPUTS[stage]
        if stage != "hosted" and not (stage == "tournament" and reuse_tournament) and destination.exists():
            raise ValueError(f"Results already exist at {destination}. Choose a new output or other stages.")
    if MATRIX_STAGES.intersection(stages):
        plans, block_hands = load_plans(args.output)
        if plans and block_hands is None:
            raise ValueError(f"Choose a separate output root for matched results. Found an archived run in {args.output}.")
        expected = (DEFAULT_SCHEDULE_SEED, MATCHED_REPLICATES, MATCHED_HANDS)
        if any((p["seed"], p["matches_per_pair"], block_hands) != expected for p in plans.values()):
            raise ValueError(f"The existing schedule in {args.output} differs from the matched preset.")
        human_path = args.output / "human.json"
        if human_path.exists():
            human = json.loads(human_path.read_text(encoding="utf-8"))
            if human.get("block_protocol") != block_protocol(MATCHED_HANDS):
                raise ValueError(f"The human data in {human_path} needs the matched block-length filter.")
    if reuse_tournament:
        # A repeat of "tournament hosted" can resume paid work only after
        # verifying the saved local matches against the shared schedule.
        summarize_run(existing_tournament)
    # Exclusive stage destinations also protect concurrent pipeline launches.
    # Tournament directories keep their plan and completed matches on failure.
    for stage in stages:
        if stage == "tournament" and reuse_tournament:
            continue
        dest = args.output / STAGE_OUTPUTS[stage]
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Running {stage} -> {dest}", flush=True)
        if stage == "tournament":
            run_module("leduc.tournament", "--output", dest)
        elif stage == "hosted":
            options = ("--env-file", args.env_file) if args.env_file else ()
            try:
                run_module("leduc.hosted_run", "--output", dest, *options)
            except subprocess.CalledProcessError:
                if (dest / "partial-results.json").is_file():
                    write_matrix(args.output / "matrix", build_matrix(args.output))
                raise
        elif stage == "qlearning":
            run_module("leduc.agents.reinforcement_learning.experiment", "--workers", args.workers,
                       "--output", dest)
        elif stage == "bayesian":
            run_module("leduc.agents.bayesian.experiment", "--output", dest)
        elif stage == "supervised":
            run_supervised(dest)
        elif stage == "human":
            run_module("leduc.human_study", "--block-hands", MATCHED_HANDS, *args.human_logs, "--output", dest)
    if MATRIX_STAGES.intersection(stages):
        write_matrix(args.output / "matrix", build_matrix(args.output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/matched-evaluation"),
                        help="Results root. The hosted stage resumes its existing request journal.")
    parser.add_argument("--stages", nargs="+", choices=tuple(STAGE_OUTPUTS),
                        help="Default: tournament (local shared deals). Hosted uses up to 720 Groq requests.")
    parser.add_argument("--env-file", type=Path, help="Optional Groq key file for the hosted stage")
    parser.add_argument("--workers", type=int, default=1, help="Parallel Q-learning workers")
    parser.add_argument("--human-logs", type=Path, nargs="+", help="Browser JSONL files for the human stage")
    args = parser.parse_args()
    try:
        run(args)
    except subprocess.CalledProcessError as exc:
        parser.exit(exc.returncode, f"{exc}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

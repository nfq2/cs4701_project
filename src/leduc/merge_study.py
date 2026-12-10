"""Add this laptop's finalized guided-study blocks to the saved human results.

Reads human-P*.jsonl from the study directory, merges them into
EXPERIMENTS/human.json with the participants already saved there, and
rebuilds EXPERIMENTS/matrix. Blocks already in human.json are not counted
twice, and a participant code whose blocks disagree with the saved ones is
rejected rather than overwritten.
"""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from leduc.human_study import analyze, block_protocol, merge_matched_reports
from leduc.matrix import build_matrix, load_plans, write_matrix
from leduc.tournament import MATCHED_HANDS


def merge_study(experiments, study_dir):
    """Write the merged human.json and matrix; return the merged report."""
    _, block_hands = load_plans(experiments)
    block_hands = block_hands or MATCHED_HANDS
    logs = sorted(p for p in study_dir.glob("human-P*.jsonl") if p.is_file())
    if not logs:
        raise ValueError(f"No finalized study blocks (human-P*.jsonl) in {study_dir}.")
    local = analyze(logs, block_hands=block_hands)
    if not local["by_participant"]:
        raise ValueError(f"No completed {block_hands}-hand study blocks in {study_dir}.")
    path = experiments / "human.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
    else:
        saved = {"block_protocol": block_protocol(block_hands), "by_participant": [], "by_opponent": []}
    merged = merge_matched_reports(saved, local, block_hands)
    experiments.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=experiments, delete=False) as stream:
        stream.write(json.dumps(merged, indent=2, allow_nan=False) + "\n")
    Path(stream.name).replace(path)
    write_matrix(experiments / "matrix", build_matrix(experiments))
    return merged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", type=Path, default=Path("experiments/matched"),
                        help="Experiment directory holding human.json (default: experiments/matched)")
    parser.add_argument("--study-dir", type=Path, default=Path("results/study-matched"),
                        help="Guided study log directory (default: results/study-matched)")
    args = parser.parse_args(argv)
    try:
        if not args.study_dir.is_dir():
            raise ValueError(f"Study directory does not exist: {args.study_dir}")
        merged = merge_study(args.experiments, args.study_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    codes = sorted({row["participant"] for row in merged["by_participant"]})
    print(f"{args.experiments / 'human.json'}: {len(codes)} participants ({', '.join(codes)})")
    for group in merged["by_opponent"]:
        print(f"  {group['opponent']}: {group['participants']} participants, {group['hands']} hands")


if __name__ == "__main__":
    main()

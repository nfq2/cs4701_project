"""Combine fixed-policy matchups and participant-weighted browser results in net chips per hand."""

import argparse
import csv
import hashlib
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from leduc.human_study import analyze

PLAYERS = ("random", "bayesian", "qlearning", "supervised", "llm", "llm-memory", "cfr", "human")
LABELS = ("Random", "Bayesian", "Q-learning", "Supervised", "LLM", "LLM with memory", "CFR reference", "Human")
LLMS = {"llm", "llm-memory"}
STAGES = (("tournament", "offline"), ("hosted", "hosted"), ("hosted/blind-balanced", "hosted-direct"))
FIELDS = ("agent", "opponent", "status", "chips_per_hand", "ci95_low", "ci95_high", "hands",
          "replicates", "replicate_unit", "source", "deal_policy", "agent_decisions", "opponent_decisions",
          "agent_fallbacks", "opponent_fallbacks", "agent_small_blind_hands", "opponent_small_blind_hands",
          "agent_config_sha256", "opponent_config_sha256", "agent_model_sha256", "opponent_model_sha256",
          "configuration_note", "human_cohorts")
PROGRESS_FIELDS = ("planned_replicates", "planned_hands", "completed_replicate_ids", "pending_replicate_ids")


def config_hash(configuration):
    # Match the fingerprint in human_study.analyze, including its JSON separators.
    return hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()


def number(value, convert=float):
    if value is None or value == "":
        return None
    result = convert(value)
    if not isfinite(result):
        raise ValueError(f"Non-finite estimate or count: {value}")
    return result


def matched_schedule(plan):
    """Return the common schedule only after checking every pair in this stage."""
    from leduc.tournament import matched_deals

    hands, matches = plan["hands_per_match"], plan["matches_per_pair"]
    if plan["deal_policy"] != "independent" or hands <= 0 or hands % 2 or matches <= 0:
        raise ValueError("Matched plans require independent deals, positive replicates and an even block size.")
    pairs = {}
    for job in plan["schedule"]:
        key = tuple(sorted((job["a"], job["b"])))
        seeds = pairs.setdefault(key, {})
        rep = job["replicate"]
        if rep in seeds or not 1 <= rep <= matches:
            raise ValueError(f"Invalid matched replicate {rep} for {key}.")
        seeds[rep] = job["seed"]
    reference = next(iter(pairs.values()), {})
    if (len(reference) != matches or len(set(reference.values())) != matches
            or any(seeds != reference for seeds in pairs.values())):
        raise ValueError("Every matched pair must use the same distinct match seeds by replicate.")
    jobs = [{"replicate": rep, "seed": seed} for rep, seed in sorted(reference.items())]
    actual = matched_deals(jobs, matches, hands)
    if plan.get("matched_deals") != actual:
        raise ValueError("The recorded matched deal seeds disagree with the scheduled match seeds.")
    if len({s for rep in actual for s in rep["deal_seeds"]}) != hands * matches:
        raise ValueError("Deal seeds must be unique within and across matched replicates.")
    return (plan["seed"], hands, matches, reference)


def load_plans(base):
    plans = {}
    for subdir, group in STAGES:
        path = base / subdir / "plan.json"
        if not path.is_file():
            if path.with_name("pairwise.csv").is_file():
                raise ValueError(f"Missing tournament plan for {subdir}.")
            continue
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan["group"] != group or plan["payoff_unit"] != "net chips per hand":
            raise ValueError(f"Unexpected experiment group or payoff unit in {subdir}")
        plans[subdir] = plan
    matched = [p for p in plans.values() if p.get("protocol") == "matched"]
    if not matched:
        return plans, None
    if len(matched) != len(plans) or any(p["group"] == "hosted-direct" for p in matched):
        raise ValueError("A matched matrix cannot combine matched stages with a legacy run or separate head-to-head.")
    expected = matched_schedule(matched[0])
    if any(matched_schedule(p) != expected for p in matched[1:]):
        raise ValueError("Matched stages must share the root seed, block size, replicate count and replicate seeds.")
    return plans, matched[0]["hands_per_match"]


def tournament_rows(base, subdir, plan, cells, references, model_refs):
    path = base / subdir / "pairwise.csv"
    expected_group = plan["group"]
    matched = plan.get("protocol") == "matched"
    for name, config in plan["agents"].items():
        references.setdefault(name, config)
        if name in plan["models_sha256"]:
            model_refs.setdefault(name, plan["models_sha256"][name])
    planned = {(job["a"], job["b"]) for job in plan["schedule"]}
    directed = planned | {(b, a) for a, b in planned}
    planned_ids = list(range(1, 1 + plan["matches_per_pair"]))
    completed = {key: planned_ids if path.is_file() else [] for key in directed}
    partial_path = None
    if matched and expected_group == "hosted":
        from leduc.partial_results import FILENAME, read_partial

        partial_path = path.with_name(FILENAME)
    if partial_path is not None and partial_path.is_file():
        path = partial_path
        report = read_partial(path.parent, plan)
        entries = report["pairwise"]
        completed = {key: [] for key in directed}
        for job in report["jobs"]:
            if job["status"] == "completed":
                a, b = job["a"], job["b"]
                completed[a, b].append(job["replicate"])
                completed[b, a].append(job["replicate"])
    elif path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            entries = list(csv.DictReader(stream))
    else:
        entries = []
    if matched:
        source = (path if path.is_file() else path.with_name("plan.json")).relative_to(base).as_posix()
        for key, ids in completed.items():
            cells[key].update(planned_replicates=len(planned_ids), planned_hands=len(planned_ids) * plan["hands_per_match"],
                              completed_replicate_ids=sorted(ids), pending_replicate_ids=sorted(set(planned_ids) - set(ids)))
            if not ids:
                cells[key].update(replicates=0, hands=0, replicate_unit="match", source=source,
                                  configuration_note=f"Awaiting all {len(planned_ids)} planned matched replicates.")
    rows = {}
    for row in entries:
        key = (row["agent"], row["opponent"])
        if key in rows or key not in cells or key[0] == key[1] or "human" in key:
            raise ValueError(f"Invalid or duplicated matchup {key} in {path}")
        rows[key] = row
    if set(rows) != {key for key, ids in completed.items() if ids}:
        raise ValueError(f"Incomplete pairwise summary for the schedule in {subdir}")

    for (a, b), row in rows.items():
        reverse = rows[b, a]
        hands, replicates = int(row["hands"]), int(row["matches"])
        mean = number(row["chips_per_hand"])
        low, high = number(row["ci95_low"]), number(row["ci95_high"])
        reverse_high, reverse_low = number(reverse["ci95_high"]), number(reverse["ci95_low"])
        if ((low is None) != (high is None) or (low is None) != (reverse_high is None)
                or (high is None) != (reverse_low is None)
                or low is not None and (not isclose(low, -reverse_high, abs_tol=1e-12)
                                        or not isclose(high, -reverse_low, abs_tol=1e-12))):
            raise ValueError(f"Inconsistent opposing confidence intervals for {a} vs {b} in {path}")
        if (hands != plan["hands_per_match"] * len(completed[a, b])
                or replicates != len(completed[a, b])
                or not isclose(mean, -number(reverse["chips_per_hand"]), abs_tol=1e-12)):
            raise ValueError(f"Inconsistent sample size or payoff for {a} vs {b} in {path}")
        if matched and int(row["small_blind_hands"]) * 2 != hands:
            raise ValueError(f"Unbalanced blind exposure for {a} vs {b} in the matched matrix.")
        if expected_group == "hosted-direct" and {a, b} != LLMS:
            raise ValueError("The controlled follow-up must compare the two hosted agents.")
        source = path.relative_to(base).as_posix()
        incompatible = [n for n in (a, b)
                        if comparable_policy(references[n], n) != comparable_policy(plan["agents"][n], n)
                        or n in model_refs and model_refs[n] != plan["models_sha256"].get(n)]
        if incompatible:
            cell = cells[a, b]
            explanation = f"{source} used a different policy for {', '.join(incompatible)}."
            if cell["status"] == "measured":
                cell["configuration_note"] = (cell["configuration_note"] or "") + " " + explanation
            else:
                cell.update(status="configuration_mismatch", source=source, configuration_note=explanation)
            continue
        note = None
        if matched:
            note = "Shared independent deals across pairings, with equal small- and big-blind exposure."
            if replicates != len(planned_ids):
                note += f" Completed {replicates} of {len(planned_ids)} planned matches."
        elif expected_group == "hosted-direct":
            note = "Blind-balanced head-to-head; the original hosted head-to-head is excluded."
        elif expected_group == "hosted" and {a, b} == LLMS:
            note = "Original hosted head-to-head, using its realized blind assignments."
        if any(references[n] != plan["agents"][n] for n in (a, b)):
            note = (note + " " if note else "") + "This source uses a different agent configuration."
        cells[a, b].update(
            status="measured", chips_per_hand=mean, ci95_low=low, ci95_high=high,
            hands=hands, replicates=replicates, replicate_unit="match",
            source=source, deal_policy=plan["deal_policy"], configuration_note=note,
        )
        for prefix, name, direction in (("agent", a, row), ("opponent", b, reverse)):
            cells[a, b].update({
                prefix + "_config_sha256": config_hash(plan["agents"][name]),
                prefix + "_model_sha256": plan["models_sha256"].get(name),
                prefix + "_decisions": int(direction["decisions"]),
                prefix + "_fallbacks": number(direction["fallbacks"], int),
                prefix + "_small_blind_hands": int(direction["small_blind_hands"]),
            })


def comparable_policy(config, opponent):
    # Keep cohorts separate when their operating limits differ. This comparison
    # only determines whether one human cohort used the same underlying policy.
    settings = dict(config)
    if opponent in LLMS:
        for field in ("max_calls", "min_request_interval_seconds", "timeout_seconds"):
            settings.pop(field, None)
    elif opponent == "bayesian":
        settings.pop("decision_cache_size", None)
    return settings


def choose_human_cohort(opponent, groups, reference):
    if reference is None:
        if len(groups) == 1:
            return groups[0], "One human-study configuration; no machine reference configuration is available."
        return None, "Multiple human-study configurations and no machine reference."
    exact = [g for g in groups if g["configuration_sha256"] == config_hash(reference)]
    if len(exact) == 1:
        return exact[0], "Exact machine configuration." if len(groups) == 1 else "Selected the exact machine configuration; other cohorts are listed separately."
    compatible = [g for g in groups if "agent_configuration" in g and
                  comparable_policy(g["agent_configuration"], opponent) == comparable_policy(reference, opponent)]
    if len(compatible) == 1:
        return compatible[0], "The human cohort used the same policy with different operational settings."
    if len(compatible) > 1:
        return None, "Multiple human cohorts used different operational settings; no exact machine configuration."
    return None, "Human configuration differs from the machine reference or its identity cannot be verified."


def human_rows(report, source, cells, references, block_hands=None):
    if block_hands is not None:
        from leduc.human_study import block_protocol

        marker = report.get("block_protocol")
        if (report["by_opponent"] or marker is not None) and marker != block_protocol(block_hands):
            raise ValueError(f"Matched human results require a verified {block_hands}-hand block protocol. "
                             "Rebuild from completed study logs.")
    grouped = {}
    for group in report["by_opponent"]:
        name, digest = group["opponent"], group["configuration_sha256"]
        if block_hands is not None and (group["participants"] <= 0 or group["hands"] != block_hands * group["participants"]
                                        or group.get("hands_in_seat_zero", -1) * 2 != group["hands"]
                                        or group.get("hands_as_small_blind", -1) * 2 != group["hands"]):
            raise ValueError(f"Matched human results for {name} require one balanced {block_hands}-hand block per participant.")
        if name not in PLAYERS or name == "human":
            raise ValueError(f"Unknown human-study opponent {name!r}")
        if "agent_configuration" in group and config_hash(group["agent_configuration"]) != digest:
            raise ValueError(f"Human configuration fingerprint disagrees with its payload for {name}.")
        configurations = grouped.setdefault(name, {})
        if digest in configurations:
            raise ValueError(f"Duplicated human cohort for {name} configuration {digest}")
        configurations[digest] = group
    for name in PLAYERS[:-1]:
        groups = list(grouped.get(name, {}).values())
        if not groups:
            continue
        chosen, explanation = choose_human_cohort(name, groups, references.get(name))
        # Preserve subgroup estimates even when a single comparable cell cannot be reported.
        cohorts = []
        for group in groups:
            cohort = {k: group[k] for k in ("configuration_sha256", "hands", "participants", "agent_decisions",
                                            "agent_fallbacks", "participant_mean_human_chips_per_hand",
                                            "participant_mean_human_chips_per_hand_ci95")}
            config = group.get("agent_configuration", {})
            cohort["llm_settings"] = {k: config[k] for k in ("provider", "model", "prompt_sha256", "memory",
                                      "max_calls", "timeout_seconds", "min_request_interval_seconds")
                                      if name in LLMS and k in config}
            cohorts.append(cohort)
        for a, b in (("human", name), (name, "human")):
            row = cells[a, b]
            row.update(source=source, human_cohorts=json.dumps(cohorts, separators=(",", ":")),
                       configuration_note=explanation, replicate_unit="participant",
                       deal_policy="independent_hands_alternating_seats")
            if chosen is None:
                row["status"] = "configuration_mismatch"
                continue
            mean = number(chosen["participant_mean_human_chips_per_hand"])
            interval = chosen["participant_mean_human_chips_per_hand_ci95"]
            low, high = map(number, interval) if interval is not None else (None, None)
            if a != "human":
                mean = -mean
                low, high = (-high, -low) if low is not None else (None, None)
            prefix = "opponent" if a == "human" else "agent"
            row.update(status="measured", chips_per_hand=mean, ci95_low=low, ci95_high=high,
                       hands=int(chosen["hands"]), replicates=int(chosen["participants"]))
            if block_hands is not None:
                row["configuration_note"] += (f" Verified {block_hands}-hand blocks with balanced seats and blinds; "
                                              "participants received fresh, independent deals.")
            row[prefix + "_config_sha256"] = chosen["configuration_sha256"]
            row[prefix + "_decisions"] = int(chosen["agent_decisions"])
            row[prefix + "_fallbacks"] = int(chosen["agent_fallbacks"]) if name in LLMS else None
            if "hands_as_small_blind" in chosen:
                human_sb = int(chosen["hands_as_small_blind"])
                if not 0 <= human_sb <= row["hands"]:
                    raise ValueError("Human small-blind count is outside the recorded hand count.")
                row["agent_small_blind_hands"] = human_sb if a == "human" else row["hands"] - human_sb
                row["opponent_small_blind_hands"] = row["hands"] - row["agent_small_blind_hands"]


def build_matrix(experiments, *, human_report=None, human_logs=None, legacy_block_hands=None,
                 include_saved_humans=False):
    """Build the matchup table, optionally pooling new guided blocks with saved participants."""
    base = Path(experiments)
    if not base.is_dir():
        raise FileNotFoundError(f"Experiment directory does not exist: {base}")
    if human_logs is not None and human_report is not None:
        raise ValueError("Choose either raw confirmed participant logs or a human-study aggregate.")
    cells = {(a, b): dict.fromkeys(FIELDS) for a in PLAYERS for b in PLAYERS}
    for (a, b), row in cells.items():
        row.update(agent=a, opponent=b, status="diagonal" if a == b else "missing")
    references, model_refs = {}, {}
    plans, block_hands = load_plans(base)
    if block_hands is not None:
        participants = next(iter(plans.values()))["matches_per_pair"]
        for (a, b), row in cells.items():
            if a != b and "human" in (a, b):
                row.update(planned_hands=block_hands * participants, planned_replicates=participants,
                           hands=0, replicates=0, replicate_unit="participant")
    for subdir, plan in plans.items():
        tournament_rows(base, subdir, plan, cells, references, model_refs)
    if human_logs is not None:
        logs = list(human_logs)
        selected_hands = block_hands if block_hands is not None else legacy_block_hands
        if selected_hands is None:
            report = analyze(logs)
            source = "Human study logs: " + ", ".join(Path(p).name for p in logs)
        else:
            report = analyze(logs, block_hands=selected_hands)
            source = f"Human study logs restricted to verified {selected_hands}-hand blocks"
        saved_path = base / "human.json"
        if include_saved_humans and block_hands is not None and saved_path.is_file():
            from leduc.human_study import merge_matched_reports
            saved = json.loads(saved_path.read_text(encoding="utf-8"))
            report = merge_matched_reports(saved, report, block_hands)
            source = f"Saved participants and verified {block_hands}-hand study blocks"
    elif isinstance(human_report, dict):
        report, source = human_report, "Human study aggregate"
    else:
        path = Path(human_report) if human_report is not None else base / "human.json"
        if human_report is None and not path.exists():
            return list(cells.values())
        report = json.loads(path.read_text(encoding="utf-8"))
        source = path.name
    human_rows(report, source, cells, references, block_hands)
    return list(cells.values())


def matrix_csv(rows):
    """Square CSV, with numeric payoffs measured from the row player's perspective."""
    cells = {(r["agent"], r["opponent"]): r for r in rows}
    output = StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("Row player (net chips/hand)", *LABELS))
    for name, label in zip(PLAYERS, LABELS):
        values = []
        for opponent in PLAYERS:
            row = cells[name, opponent]
            if row["status"] == "measured":
                values.append(format(row["chips_per_hand"], ".8g"))
            else:
                values.append({"diagonal": "", "missing": "Missing",
                               "configuration_mismatch": "Config mismatch"}[row["status"]])
        writer.writerow((label, *values))
    return output.getvalue()


def evidence_csv(rows):
    rows = list(rows)
    output = StringIO()
    fields = FIELDS + PROGRESS_FIELDS if any("planned_replicates" in r for r in rows) else FIELDS
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def write_matrix(output, rows):
    """Refresh the CSVs and browser view. Publish each complete file atomically."""
    from leduc.study_results import render_results

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    exports = {"matchup-matrix.csv": matrix_csv(rows), "matchup-evidence.csv": evidence_csv(rows),
               "matchup-matrix.html": render_results(rows, live=False)}
    for name, content in exports.items():
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output, delete=False) as stream:
            stream.write(content)
        Path(stream.name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=Path("experiments/matched"))
    parser.add_argument("--output", type=Path, help="CSV directory (default: EXPERIMENTS/matrix)")
    human = parser.add_mutually_exclusive_group()
    human.add_argument("--human-report", type=Path, help="Use this human study JSON instead of the selected experiment's human.json")
    human.add_argument("--human-logs", nargs="+", type=Path, help="Recompute participant estimates from browser logs")
    human.add_argument("--study-dir", type=Path,
                       help="Read finalized human-*.jsonl files from this guided study directory")
    args = parser.parse_args()
    try:
        if args.study_dir is not None:
            if not args.study_dir.is_dir():
                raise ValueError(f"Study directory does not exist or is not a directory: {args.study_dir}")
            args.human_logs = sorted(p for p in args.study_dir.glob("human-*.jsonl") if p.is_file())
        rows = build_matrix(args.experiments, human_report=args.human_report, human_logs=args.human_logs,
                            include_saved_humans=args.study_dir is not None)
        write_matrix(args.output or args.experiments / "matrix", rows)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

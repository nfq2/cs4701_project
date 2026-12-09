"""Summarize completed browser hands from confirmed outside participants."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from math import isfinite
from pathlib import Path
import re


EXPERIENCE_LEVELS = ("never", "occasionally", "regularly", "unreported")
BLIND_POLICY = "fresh_deals_conditioned_on_small_blind_seat"


def block_protocol(hands):
    if type(hands) is not int or hands < 2 or hands % 2:
        raise ValueError("A guided block must have a positive even number of hands.")
    return {"method": "consecutive_independent_blind_balanced", "hands_per_opponent": hands}


def participant_metadata(study_participant=None, poker_experience="unreported"):
    if study_participant is None:
        if poker_experience != "unreported":
            raise ValueError("Supply --study-participant with --poker-experience.")
        return {}
    if not isinstance(study_participant, str) or not re.fullmatch(r"P[0-9]{1,12}", study_participant):
        raise ValueError("Use an anonymous study participant code such as P01.")
    if poker_experience not in EXPERIENCE_LEVELS:
        raise ValueError("Unknown poker experience category.")
    return {"study_participant": study_participant, "poker_experience": poker_experience}


@dataclass
class Totals:
    hands: int = 0
    human_chips: float = 0.0
    hands_in_seat_zero: int = 0
    hands_as_small_blind: int = 0
    agent_decisions: int = 0
    agent_fallbacks: int = 0

    def add(self, session):
        self.hands += session.hands
        self.human_chips += session.human_chips
        self.hands_in_seat_zero += session.hands_in_seat_zero
        self.hands_as_small_blind += session.hands_as_small_blind
        self.agent_decisions += session.agent_decisions
        self.agent_fallbacks += session.agent_fallbacks


def read_sessions(path):
    """Emit each session, including one still open at EOF, after validating completed hands."""
    header = None
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                event = json.loads(line)
                kind = event["type"]
                if kind == "session_start":
                    if header is not None:
                        # Earlier browser versions logged switches without a session_end.
                        yield header, totals
                    header, totals, active = event, Totals(), False
                elif header is None:
                    raise ValueError("Expected a browser session_start")
                elif kind == "session_end":
                    if (event["completed"] != totals.hands or event["total_chips"] != totals.human_chips
                            or event["opponent"] != header["opponent"]):
                        raise ValueError("Session summary disagrees with the recorded hands")
                    yield {**header, "end_reason": event.get("reason"),
                           "unfinished_hand_at_close": active}, totals
                    header = None
                elif kind == "hand_start":
                    if active or event["hand_index"] != totals.hands:
                        raise ValueError("Out-of-sequence hand_start")
                    seat = event["human_seat"]
                    if seat != totals.hands % 2:
                        raise ValueError("Human seat failed to alternate")
                    small_blind = event["small_blind_seat"]
                    if small_blind not in (0, 1) or small_blind != header.get("fixed_small_blind_seat", small_blind):
                        raise ValueError("Unexpected small-blind assignment")
                    active, decisions, fallbacks = True, 0, 0
                elif kind == "action":
                    if not active:
                        raise ValueError("Action outside a hand")
                    if event["actor"] == header["opponent"]:
                        decisions += 1
                        fallbacks += bool(event.get("agent_metadata", {}).get("fallback"))
                    elif event["actor"] != "human":
                        raise ValueError("Action actor does not belong to this session")
                elif kind == "hand_end":
                    if not active or event["hand_index"] != totals.hands:
                        raise ValueError("Out-of-sequence hand_end")
                    payoff = event["human_payoff_chips"]
                    if not isfinite(payoff) or event["human_total_chips"] != totals.human_chips + payoff:
                        raise ValueError("Inconsistent cumulative human payoff")
                    totals.hands += 1
                    totals.human_chips += payoff
                    totals.hands_in_seat_zero += seat == 0
                    totals.hands_as_small_blind += seat == small_blind
                    totals.agent_decisions += decisions
                    totals.agent_fallbacks += fallbacks
                    active = False
                else:
                    raise ValueError("Unexpected browser event type")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path.name}, line {number}: {exc}") from exc
    if header is not None:
        yield header, totals


def analyze(paths, *, block_hands=None):
    """Pool sessions within a participant before weighting participants equally per agent."""
    by_participant = defaultdict(Totals)
    sessions = defaultdict(int)
    configurations = {}
    experience = {}
    seen_seeds = set()
    confirmed_blocks = set()
    omitted_sessions = omitted_hands = empty_sessions = 0
    omitted_protocol_sessions = omitted_protocol_hands = 0
    required = block_protocol(block_hands) if block_hands is not None else None
    guided_lengths = defaultdict(int)
    for path in paths:
        for header, totals in read_sessions(Path(path)):
            code = header.get("study_participant")
            if code is None:
                omitted_sessions += 1
                omitted_hands += totals.hands
                continue
            level = header.get("poker_experience", "unreported")
            participant_metadata(code, level)
            closed = header.get("end_reason") == "study_block_complete" and not header.get("unfinished_hand_at_close")
            balanced = (header.get("blind_policy") == BLIND_POLICY and
                        header.get("fixed_small_blind_seat") in (0, 1) and
                        totals.hands_in_seat_zero * 2 == totals.hands_as_small_blind * 2 == totals.hands)
            if closed:
                guided_lengths[totals.hands] += 1
            if required:
                declared = header.get("block_protocol")
                # Four-hand guided logs from the first study predate the protocol field.
                old_four = declared is None and block_hands == totals.hands == 4
                if not closed or not balanced or totals.hands != block_hands or (declared != required and not old_four):
                    omitted_protocol_sessions += 1
                    omitted_protocol_hands += totals.hands
                    continue
                identity = (code, header["opponent"])
                if identity in confirmed_blocks:
                    raise ValueError(f"Multiple completed guided blocks for {code} against {header['opponent']}.")
                confirmed_blocks.add(identity)
            if not totals.hands:
                empty_sessions += 1
                continue
            if header["deal_policy"] != "independent_hands_alternating_seats" or header["payoff_unit"] != "chips":
                raise ValueError(f"Unsupported session protocol for {code}.")
            if (code, header["seed"]) in seen_seeds:
                raise ValueError(f"Repeated session seed for {code}. Check for duplicate files or repeated deals.")
            seen_seeds.add((code, header["seed"]))
            previous = experience.get(code, "unreported")
            if previous != "unreported" and level not in (previous, "unreported"):
                raise ValueError(f"Inconsistent poker experience for {code}.")
            experience[code] = previous if level == "unreported" else level
            serialized = json.dumps(header.get("agent_configuration", {}), sort_keys=True).encode()
            config = hashlib.sha256(serialized).hexdigest()
            configurations[config] = header.get("agent_configuration", {})
            key = (header["opponent"], config, code)
            by_participant[key].add(totals)
            sessions[key] += 1

    people = []
    for key, total in sorted(by_participant.items()):
        opponent, config, code = key
        rate = total.human_chips / total.hands
        people.append({"opponent": opponent, "configuration_sha256": config, "participant": code,
                       "poker_experience": experience[code], "sessions": sessions[key], **asdict(total),
                       "human_chips_per_hand": rate})
    protocol_audit = {"block_protocol": required, "omitted_protocol_sessions": omitted_protocol_sessions,
                      "omitted_protocol_hands": omitted_protocol_hands} if required else {}
    if guided_lengths:
        protocol_audit["observed_guided_block_lengths"] = dict(sorted(guided_lengths.items()))
    return {**protocol_audit, "participant_count": len(experience), "omitted_unattributed_sessions": omitted_sessions,
            "omitted_unattributed_hands": omitted_hands, "empty_participant_sessions": empty_sessions,
            "by_participant": people, "by_opponent": summarize_people(people, configurations)}



def summarize_people(people, configurations):
    """Weight people equally in each opponent/configuration group."""
    from leduc.tournament import mean_interval

    rates = defaultdict(list)
    counts = defaultdict(Totals)
    for row in people:
        key = (row["opponent"], row["configuration_sha256"])
        total = Totals(**{field: row[field] for field in Totals.__dataclass_fields__})
        rates[key].append(total.human_chips / total.hands)
        counts[key].add(total)
    agents = []
    for key, participant_rates in rates.items():
        mean, low, high = mean_interval(participant_rates)
        total = counts[key]
        agents.append({"opponent": key[0], "configuration_sha256": key[1],
                       "agent_configuration": configurations[key[1]],
                       "participants": len(participant_rates), **asdict(total),
                       "participant_mean_human_chips_per_hand": mean,
                       "participant_mean_human_chips_per_hand_ci95": [low, high] if low is not None else None,
                       "pooled_human_chips_per_hand": total.human_chips / total.hands})
    return agents


def merge_matched_reports(saved, local, block_hands):
    """Combine coordinated participant codes, de-duplicating identical opponent blocks."""
    required = block_protocol(block_hands)
    for report in (saved, local):
        if report.get("block_protocol", required if not report["by_opponent"] else None) != required:
            raise ValueError("Human block length differs from the matched plan.")
    # With a single source there is nothing to reconcile. Preserve its audit
    # information, including saved estimates reconstructed on another laptop.
    if not local["by_opponent"] and not local.get("by_participant"):
        return saved
    if not saved["by_opponent"] and not saved.get("by_participant"):
        return local
    configurations = {}
    sources = []
    for report in (saved, local):
        if not report.get("by_participant"):
            raise ValueError("Both human sources need matched participant-level records of the same block length.")
        people = {}
        for g in report["by_opponent"]:
            config = g["agent_configuration"]
            digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            if digest != g["configuration_sha256"]:
                raise ValueError("A reported human agent configuration has an invalid fingerprint.")
            configurations[digest] = config
        for row in report["by_participant"]:
            code = row["participant"]
            participant_metadata(code, row["poker_experience"])
            key = code, row["opponent"]
            if (key in people or row["hands"] != block_hands or row["sessions"] != 1 or
                    row["hands_in_seat_zero"] * 2 != block_hands or row["hands_as_small_blind"] * 2 != block_hands
                    or row["human_chips"] / block_hands != row["human_chips_per_hand"]):
                raise ValueError(f"Invalid or duplicated matched participant block: {key}")
            people[key] = row
        recomputed = summarize_people(people.values(), configurations)
        group_keys = lambda r: (r["opponent"], r["configuration_sha256"])
        if sorted(recomputed, key=group_keys) != sorted(report["by_opponent"], key=group_keys):
            raise ValueError("A saved human estimate disagrees with its participant-level records.")
        sources.append(people)
    left, right = sources
    for code in {k[0] for k in left} & {k[0] for k in right}:
        shared = [key for key in left.keys() & right.keys() if key[0] == code]
        if not shared or any(left[key] != right[key] for key in shared):
            raise ValueError(f"Conflicting participant code {code} across sources. Reconcile the participant codes or select a single source.")
    merged = left | right
    people = [merged[k] for k in sorted(merged, key=lambda k: (k[1], k[0]))]
    return {"block_protocol": required, "participant_count": len({k[0] for k in merged}),
            "by_participant": people, "by_opponent": summarize_people(people, configurations)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Collect one person's sessions with python -m leduc.ui --study-participant P01 "
        "--poker-experience occasionally. Use a unique code per person and reuse it for all "
        "their opponents. Analyze the resulting files together. Intervals use independent participants."))
    parser.add_argument("logs", nargs="+", type=Path, help="Browser JSONL files")
    parser.add_argument("--block-hands", type=int, help="Include only completed, verified guided blocks of this length")
    parser.add_argument("--output", type=Path, help="New file for aggregate JSON (default: stdout)")
    args = parser.parse_args()
    try:
        report = json.dumps(analyze(args.logs, block_hands=args.block_hands), indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as out:
                print(report, file=out)
        else:
            print(report)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

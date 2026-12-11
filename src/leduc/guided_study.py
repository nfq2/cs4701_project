"""One-machine, counterbalanced human study with durable opponent blocks."""

from contextlib import contextmanager
import json
from pathlib import Path
import re
import secrets

from leduc.agents.llm_agent import LLMUnavailable
from leduc.human_study import block_protocol, participant_metadata, read_sessions
from leduc.tournament import MATCHED_HANDS
from leduc.ui import HumanGame


OPPONENTS = ("random", "bayesian", "qlearning", "supervised", "cfr", "llm", "llm-memory")

# Groq's per-minute token window resets within a minute; longer waits mean the daily limit.
LLM_RETRY_WAIT_SECONDS = 120


def configure_study(args):
    """Choose settings for new participants without modifying existing profiles."""
    plans = [json.loads(path.read_text(encoding="utf-8"))
             for group in ("tournament", "hosted") if (path := args.experiments / group / "plan.json").is_file()]
    if any(plan.get("protocol") != "matched" for plan in plans):
        raise ValueError("Select the matched experiment directory for a guided study.")
    lengths = {plan["hands_per_match"] for plan in plans}
    if len(lengths) > 1:
        raise ValueError("The selected matched plans disagree on the block length.")
    if lengths and args.hands_per_opponent is not None and args.hands_per_opponent not in lengths:
        raise ValueError("--hands-per-opponent must equal the selected matched plan's block length.")
    if args.hands_per_opponent is None:
        args.hands_per_opponent = next(iter(lengths), MATCHED_HANDS)
    block_protocol(args.hands_per_opponent)
    if args.study_dir is None:
        args.study_dir = Path("results/study-matched")
    if args.llm_max_calls is None:
        args.llm_max_calls = 4 * args.hands_per_opponent
    first = getattr(args, "first_participant", 1)
    if not 1 <= first < 10**12:
        raise ValueError("--first-participant must be a positive number of at most 12 digits.")
    report_path = args.experiments / "human.json"
    if report_path.is_file():
        records = json.loads(report_path.read_text(encoding="utf-8"))["by_participant"]
        for record in records:
            code = record["participant"]
            participant_metadata(code)
            first = max(first, int(code[1:]) + 1)
    # Imported finalized logs need not have a local enrollment profile.
    for path in args.study_dir.glob("human-P*-*.jsonl"):
        found = re.fullmatch(r"human-P(\d{1,12})-\d+\.jsonl", path.name)
        if found:
            first = max(first, int(found[1]) + 1)
    args.first_participant = first


def opponent_order(number):
    # Seven Latin-square rotations, then their reverses for carryover balance.
    offset = (number - 1) % 7
    row = [OPPONENTS[(offset + i) % 7] for i in (0, 1, 6, 2, 5, 3, 4)]
    return row if ((number - 1) // 7) % 2 == 0 else row[::-1]


def lock_directory(path):
    """Let the OS release the study lock when a server exits or crashes."""
    import os
    stream = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        raise ValueError("This study directory is already in use by another server.") from None
    return stream


class GuidedStudy:
    def __init__(self, directory, hands_per_opponent, agent_factory, *, first_participant=1):
        if hands_per_opponent < 2 or hands_per_opponent % 2:
            raise ValueError("Hands per opponent must be a positive even number.")
        # Validate both hosted credentials and every local model before enrolling anyone.
        for name in OPPONENTS:
            agent = agent_factory(name)
            if name == "llm":
                self.new_call_limit = agent.configuration().get("max_calls")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.records = self.directory / ".study"
        self.records.mkdir(mode=0o700, exist_ok=True)
        self._lock = lock_directory(self.records / "server.lock")
        self.factory = agent_factory
        self.hands = hands_per_opponent
        self.first_participant = first_participant
        self.phase = "intake"
        self.profile = self.game = self.log = None
        self.index = 0
        self.recovered = False
        self.revision = secrets.randbits(48)

    def close(self):
        if self.log:
            self.log.close()
            self.log = None
        self._lock.close()

    def _profiles(self):
        return sorted((json.loads(p.read_text()) for p in self.records.glob("P*.json")),
                      key=lambda profile: int(profile["code"][1:]))

    def _path(self, profile, index, *, partial=False):
        stem = f"human-{profile['code']}-{index + 1:02d}"
        if partial:
            return self.records / f"{stem}.inprogress"
        return self.directory / f"{stem}.jsonl"

    def _count_blocks(self, profile):
        for index in range(len(profile["order"])):
            if not self._path(profile, index).exists():
                return index
        return len(profile["order"])

    def _publish(self, partial):
        destination = self._path(self.profile, self.index)
        # With the study lock held, the only writer is this coordinator.
        if destination.exists():
            raise ValueError("This opponent block was already completed.")
        partial.rename(destination)

    def _finalize_if_complete(self):
        if self.game.completed == self.profile["hands"] and self.log is not None:
            self.game.emit({"type": "session_end", "reason": "study_block_complete",
                            "opponent": self.game.opponent, "completed": self.game.completed,
                            "total_chips": self.game.total})
            self.log.close()
            self.log = None
            self.game.log = None
            self._publish(self._path(self.profile, self.index, partial=True))

    def _open_block(self):
        self.game = None
        self.recovered = False
        self.index = self._count_blocks(self.profile)
        if self.index == len(self.profile["order"]):
            self.phase = "complete"
            return
        opponent = self.profile["order"][self.index]
        partial = self._path(self.profile, self.index, partial=True)
        if partial.exists():
            # A crash may happen between logging the final hand and publishing the block.
            try:
                sessions = list(read_sessions(partial))
            except ValueError:
                sessions = []  # interrupted JSONL writes remain available for offline inspection
            if len(sessions) == 1:
                header, total = sessions[0]
                if (header["study_participant"] == self.profile["code"] and
                        header["opponent"] == opponent and total.hands == self.profile["hands"]):
                    if header.get("end_reason") is None:
                        with partial.open("a", encoding="utf-8") as stream:
                            if not partial.read_bytes().endswith(b"\n"):
                                stream.write("\n")
                            stream.write(json.dumps({"type": "session_end", "reason": "study_block_complete",
                                                     "opponent": opponent, "completed": total.hands,
                                                     "total_chips": total.human_chips}) + "\n")
                    self._publish(partial)
                    self._open_block()
                    return
            # Never resume a memory agent with missing prior observations. Keep all
            # attempts for audit, but only a complete, fresh block enters analysis.
            partial.rename(partial.with_suffix(f".interrupted-{secrets.token_hex(6)}"))
            self.recovered = True
        partial.touch(mode=0o600, exist_ok=False)
        self.log = partial.open("w", encoding="utf-8")
        try:
            blind_seat = (int(self.profile["code"][1:]) - 1 + self.index) % 2
            agent = self.factory(opponent)
            if opponent in ("llm", "llm-memory"):
                if self.profile.get("llm_max_calls") is not None:
                    agent.max_calls = self.profile["llm_max_calls"]
                # A study block must contain only model decisions: wait out rate
                # limits, and abandon the block rather than act randomly.
                agent.retry_wait_seconds = LLM_RETRY_WAIT_SECONDS
                agent.allow_fallback = False
            self.game = HumanGame(log=self.log, opponent=opponent, agent_factory=self.factory, agent=agent,
                                  study_participant=self.profile["code"],
                                  fixed_small_blind_seat=blind_seat,
                                  planned_block_hands=self.profile["hands"],
                                  poker_experience=self.profile["experience"])
        except Exception:
            self.log.close()
            self.log = None
            self.profile = self.game = None
            self.phase = "intake"
            self.revision += 1
            raise
        self.phase = "playing"
        self._finalize_if_complete()

    def _begin(self, data):
        if self.phase != "intake":
            raise ValueError("A participant is already active.")
        if data.get("outside_team") is not True:
            raise ValueError("Study enrollment is for confirmed outside participants.")
        code = self.view()["next_participant"]
        metadata = participant_metadata(code, data.get("experience"))
        profile = {"code": code, "experience": metadata["poker_experience"], "hands": self.hands,
                   "llm_max_calls": self.new_call_limit,
                   "order": opponent_order(int(code[1:]))}
        target = self.records / f"{code}.json"
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(profile) + "\n", encoding="utf-8")
        temp.replace(target)
        self.profile = profile
        self._open_block()

    def _resume(self, code):
        if self.phase != "intake":
            raise ValueError("A participant is already active.")
        participant_metadata(code)
        if code is None or not (target := self.records / f"{code}.json").is_file():
            raise ValueError("Unknown participant code.")
        self.profile = json.loads(target.read_text())
        if "llm_max_calls" not in self.profile:
            # Older profiles did not store the cap. Prefer an observed cap from that participant.
            # With no previous hosted session, the original launcher used ten calls per block.
            self.profile["llm_max_calls"] = 10
            for idx, name in enumerate(self.profile["order"]):
                if name not in ("llm", "llm-memory"):
                    continue
                for path in (self._path(self.profile, idx), self._path(self.profile, idx, partial=True)):
                    if path.exists() and path.stat().st_size:
                        with path.open(encoding="utf-8") as stream:
                            try:
                                header = json.loads(stream.readline())
                            except ValueError:
                                continue
                        if "max_calls" in header.get("agent_configuration", {}):
                            self.profile["llm_max_calls"] = header["agent_configuration"]["max_calls"]
                            break
        self._open_block()

    @contextmanager
    def _abandon_on_llm_failure(self):
        """Return to intake when the model cannot answer; resuming restarts the block fresh."""
        try:
            yield
        except LLMUnavailable as exc:
            code = self.profile["code"]
            if self.log:
                self.log.close()
                self.log = None
            self.game = self.profile = None
            self.recovered = False
            self.phase = "intake"
            self.revision += 1
            raise ValueError(f"{exc} This opponent's hands were not saved. Fix the problem, then resume "
                             f"with {code} to play this opponent again with fresh hands.") from None

    def dispatch(self, path, data):
        if path == "/api/study/start":
            self._begin(data)
        elif path == "/api/study/resume":
            self._resume(data.get("code"))
        elif ((path == "/api/study/finish" and self.phase == "complete")
              or (path == "/api/study/pause" and self.phase == "playing")):
            if self.log:
                self.log.close()
                self.log = None
            self.game = None
            self.recovered = False
            if path == "/api/study/pause" and self._count_blocks(self.profile) == len(OPPONENTS):
                self.phase = "complete"
            else:
                self.phase = "intake"
                self.profile = None
        elif path == "/api/action" and self.phase == "playing":
            with self._abandon_on_llm_failure():
                self.game.act(data.get("action"))
            self._finalize_if_complete()
        elif path == "/api/next" and self.phase == "playing":
            if self.game.completed == self.profile["hands"]:
                self._open_block()
            else:
                with self._abandon_on_llm_failure():
                    self.game.next_hand()
                self._finalize_if_complete()
        else:
            raise ValueError("That operation is unavailable at this stage of the study.")
        self.revision += 1
        return self.view()

    def view(self):
        intake = self.phase == "intake"
        profiles = self._profiles() if intake else []
        next_number = max(self.first_participant, int(profiles[-1]["code"][1:]) + 1) if profiles else self.first_participant
        resumable = []
        for profile in profiles:
            completed = self._count_blocks(profile)
            if completed < len(profile["order"]):
                resumable.append({"code": profile["code"], "completed_blocks": completed})
        profile = self.profile
        hands = profile["hands"] if profile else self.hands
        blocks = self._count_blocks(profile) if profile else 0
        completed_hands = blocks * hands
        if self.phase == "playing" and self.game and self.game.completed < hands:
            completed_hands += self.game.completed
        return {
            "mode": "study", "phase": self.phase, "revision": self.revision,
            "hands_per_opponent": hands, "opponent_count": len(OPPONENTS),
            "next_participant": f"P{next_number:02d}",
            "resumable": resumable, "participant": profile["code"] if profile else None,
            "block_index": self.index + 1 if self.phase == "playing" else None,
            "completed_blocks": blocks, "completed_hands": completed_hands,
            "total_hands": hands * len(OPPONENTS), "recovered_block": self.recovered,
            "game": self.game.view() if self.phase == "playing" else None,
        }

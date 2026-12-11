from collections import Counter
from email.message import Message
from io import BytesIO
import json

import pytest

from leduc.agents import AGENTS, LLMAgent, MemoryLLMAgent
from leduc.guided_study import GuidedStudy, OPPONENTS, opponent_order
from leduc.human_study import analyze, read_sessions
from leduc.ui import make_handler


def factory(name):
    if name in ("llm", "llm-memory"):
        cls = LLMAgent if name == "llm" else MemoryLLMAgent

        def complete(payload):
            legal = json.loads(payload["messages"][1]["content"])["legal_actions"]
            return {"choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps({"action": "check" if "check" in legal else "call"})}}]}
        return cls(model="local-test", completion=complete)
    return AGENTS[name]["factory"]()


def start(study):
    return study.dispatch("/api/study/start", {"experience": "never", "outside_team": True})


def advance(study):
    g = study.view()["game"]
    if g["over"]:
        return study.dispatch("/api/next", {})
    legal = g["legal_actions"]
    return study.dispatch("/api/action", {"action": "check" if "check" in legal else "call"})


def test_latin_square_position_and_order_balance():
    orders = [opponent_order(i) for i in range(1, 15)]
    for block in zip(*orders):
        assert Counter(block) == {agent: 2 for agent in OPPONENTS}
    adjacent = Counter(pair for order in orders for pair in zip(order, order[1:]))
    assert adjacent == {(a, b): 2 for a in OPPONENTS for b in OPPONENTS if a != b}


def test_collect_all_opponents_then_next_participant(tmp_path):
    app = GuidedStudy(tmp_path, 2, factory)
    try:
        with pytest.raises(ValueError, match="outside"):
            app.dispatch("/api/study/start", {"experience": "regularly"})
        state = start(app)
        while state["phase"] == "playing":
            assert "seed" not in state["game"]
            state = advance(app)
        assert state["phase"] == "complete" and state["completed_hands"] == 14
        assert state["completed_blocks"] == 7 and state["game"] is None
        paths = sorted(tmp_path.glob("human-*.jsonl"))
        assert len(paths) == 7
        for idx, path in enumerate(paths):
            (header, totals), = list(read_sessions(path))
            assert header["opponent"] == opponent_order(1)[idx]
            assert totals.hands == 2 and totals.hands_in_seat_zero == 1
            assert totals.hands_as_small_blind == 1
            assert path.read_text().count('"type": "hand_start"') == 2
            assert totals.agent_fallbacks == 0
        assert analyze(paths)["participant_count"] == 1
        with pytest.raises(ValueError):
            app.dispatch("/api/next", {})
        state = app.dispatch("/api/study/finish", {})
        assert state["next_participant"] == "P02" and not state["resumable"]
        assert start(app)["participant"] == "P02"
    finally:
        app.close()


def test_crash_mid_memory_block_keeps_completed_blocks_and_restarts_only_interrupted_block(tmp_path):
    first = GuidedStudy(tmp_path, 2, factory)
    try:
        state = start(first)
        while state["game"]["opponent"] != "llm-memory" or state["game"]["completed"] != 1:
            state = advance(first)
        assert len(first.game.agent._completed_hands) == 1
        blocks = state["completed_blocks"]
        old_seed = first.game.seed
    finally:
        first.close()

    # Changing the launch default affects only newly enrolled participants.
    reopened = GuidedStudy(tmp_path, 4, factory)
    try:
        assert reopened.view()["resumable"] == [{"code": "P01", "completed_blocks": blocks}]
        state = reopened.dispatch("/api/study/resume", {"code": "P01"})
        assert state["recovered_block"] and state["hands_per_opponent"] == 2
        assert state["game"]["opponent"] == "llm-memory" and state["game"]["completed"] == 0
        assert reopened.game.agent._completed_hands == [] and reopened.game.seed != old_seed
        assert state["completed_hands"] == 2 * blocks and len(list(tmp_path.glob("human-*.jsonl"))) == blocks
        assert len(list((tmp_path / ".study").glob("*.interrupted-*"))) == 1
    finally:
        reopened.close()


def test_recover_full_block_if_process_died_before_rename(tmp_path):
    first = GuidedStudy(tmp_path, 2, factory)
    try:
        state = start(first)
        while state["completed_blocks"] == 0:
            state = advance(first)
    finally:
        first.close()
    durable, = tmp_path.glob("human-*.jsonl")
    partial = tmp_path / ".study" / durable.with_suffix(".inprogress").name
    durable.rename(partial)
    reopened = GuidedStudy(tmp_path, 2, factory)
    try:
        state = reopened.dispatch("/api/study/resume", {"code": "P01"})
        assert state["block_index"] == 2 and state["completed_blocks"] == 1
        assert durable.exists() and not partial.exists() and not state["recovered_block"]
        assert state["game"]["opponent"] == opponent_order(1)[1]
    finally:
        reopened.close()


def test_missing_credentials_and_second_writer_do_not_start_collection(tmp_path):
    def missing_llm(name):
        if name == "llm-memory":
            raise ValueError("Set GROQ_API_KEY")
        return factory(name)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GuidedStudy(tmp_path, 2, missing_llm)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match="even"):
        GuidedStudy(tmp_path, 3, factory)
    first = GuidedStudy(tmp_path, 2, factory)
    try:
        with pytest.raises(ValueError, match="already in use"):
            GuidedStudy(tmp_path, 2, factory)
    finally:
        first.close()


def test_http_mutations_reject_stale_tab_and_study_opponent_override(tmp_path):
    study = GuidedStudy(tmp_path, 2, factory)
    try:
        handler = object.__new__(make_handler(study, experiments_dir=tmp_path))
        result = []
        handler.send_json = lambda status, body: result.append((status, body))
        def post(path, data):
            body = json.dumps(data).encode()
            handler.path, handler.rfile = path, BytesIO(body)
            handler.headers = Message()
            handler.headers["Content-Length"] = str(len(body))
            handler.headers["Content-Type"] = "application/json"
            handler.do_POST()
            return result[-1]
        revision = study.view()["revision"]
        data = {"revision": revision, "experience": "never", "outside_team": True}
        assert post("/api/study/start", data)[0] == 200
        assert post("/api/study/start", data)[0] == 409
        assert post("/api/opponent", {"revision": study.revision, "opponent": "cfr"})[0] == 400
        assert len(study._profiles()) == 1
    finally:
        study.close()


def test_guided_blinds_use_fresh_deals_and_expose_only_accepted_hands():
    import io

    import rlcard
    from leduc.ui import HumanGame

    for blind_seat in (0, 1):
        log = io.StringIO()
        game = HumanGame(seed=123, opponent="llm-memory", agent_factory=factory, log=log,
                         fixed_small_blind_seat=blind_seat)
        # Reconstruct the expected deals independently. RLCard's own RNG chooses
        # a fresh deck and blind seat at reset; replay actions so its RNG advances identically.
        replay = rlcard.make("leduc-holdem", config={"seed": 123})
        accepted = []
        discarded = 0
        for hand in range(10):
            if hand:
                game.next_hand()
            _, seat = replay.reset()
            while seat != blind_seat:
                discarded += 1
                _, seat = replay.reset()
            human_card = replay.get_state(hand % 2)["raw_obs"]["hand"]
            assert game.view()["human_card"] == human_card
            accepted.append(human_card)
            assert game.small_blind_seat == blind_seat
            while not game.view()["over"]:
                game.act("check" if "check" in game.view()["legal_actions"] else "call")
            for event in game.history:
                replay.step(event.action, raw_action=True)
        assert discarded > 0 and len(set(accepted)) > 1
        records = [json.loads(line) for line in log.getvalue().splitlines()]
        starts = [e for e in records if e["type"] == "hand_start"]
        assert len(starts) == len(game.agent._completed_hands) == 10
        assert sum(e["human_seat"] == e["small_blind_seat"] for e in starts) == 5
        assert records[0]["blind_policy"] == "fresh_deals_conditioned_on_small_blind_seat"


def test_pause_switch_participants_and_resume_at_last_complete_block(tmp_path):
    app = GuidedStudy(tmp_path, 4, factory)
    try:
        state = start(app)
        while state["completed_blocks"] == 0:
            state = advance(app)
        state = app.dispatch("/api/study/pause", {})
        assert state["resumable"] == [{"code": "P01", "completed_blocks": 1}]
        assert start(app)["participant"] == "P02"
        app.dispatch("/api/study/pause", {})
        state = app.dispatch("/api/study/resume", {"code": "P01"})
        assert state["block_index"] == 2 and not state["recovered_block"]
        while state["game"]["completed"] == 0:
            state = advance(app)
        state = app.dispatch("/api/study/pause", {})
        assert state["phase"] == "intake" and state["game"] is None
        state = app.dispatch("/api/study/resume", {"code": "P01"})
        assert state["recovered_block"] and state["completed_hands"] == 4 + state["game"]["completed"]
        assert state["game"]["hand"] == 1
        assert state["participant"] == "P01" and state["block_index"] == 2
        assert len(list(tmp_path.glob("human-*.jsonl"))) == 1
    finally:
        app.close()


def test_unavailable_model_at_block_change_preserves_completed_opponent(tmp_path):
    attempts = Counter()
    def temporary_failure(name):
        attempts[name] += 1
        if name == "bayesian" and attempts[name] == 2:
            raise ValueError("Model temporarily unavailable")
        return factory(name)
    app = GuidedStudy(tmp_path, 2, temporary_failure)
    try:
        state = start(app)
        while state["completed_blocks"] == 0:
            state = advance(app)
        with pytest.raises(ValueError, match="temporarily unavailable"):
            app.dispatch("/api/next", {})
        assert app.view()["phase"] == "intake"
        assert app.view()["resumable"] == [{"code": "P01", "completed_blocks": 1}]
        assert app.dispatch("/api/study/resume", {"code": "P01"})["block_index"] == 2
    finally:
        app.close()


def test_study_defaults_follow_matched_plan_on_a_new_laptop(tmp_path):
    from argparse import Namespace
    from pathlib import Path
    from leduc.guided_study import configure_study

    def settings(base, hands=None, directory=None, cap=None):
        args = Namespace(experiments=base, hands_per_opponent=hands, study_dir=directory, llm_max_calls=cap)
        configure_study(args)
        return args.hands_per_opponent, args.study_dir, args.llm_max_calls

    assert settings(tmp_path) == (12, Path("results/study-matched"), 48)
    assert settings(tmp_path / "matched") == (12, Path("results/study-matched"), 48)
    assert settings(tmp_path, 12) == (12, Path("results/study-matched"), 48)
    (tmp_path / "hosted").mkdir()
    plan = tmp_path / "hosted" / "plan.json"
    plan.write_text(json.dumps({"hands_per_match": 4, "group": "hosted"}))
    with pytest.raises(ValueError, match="matched experiment directory"):
        settings(tmp_path)
    plan.write_text(json.dumps({"protocol": "matched", "hands_per_match": 8}))
    assert settings(tmp_path) == (8, Path("results/study-matched"), 32)
    assert settings(tmp_path, directory=tmp_path/"custom", cap=17) == (8, tmp_path/"custom", 17)
    with pytest.raises(ValueError, match="must equal"):
        settings(tmp_path, 12)


def test_fresh_laptop_skips_published_ids_and_accepts_assigned_start(tmp_path):
    from argparse import Namespace
    from leduc.guided_study import configure_study

    (tmp_path / "human.json").write_text(json.dumps({"by_participant": [{"participant": "P01"}]}))
    for start_number, expected in ((1, "P02"), (3, "P03")):
        options = Namespace(experiments=tmp_path, study_dir=tmp_path / "logs",
                            hands_per_opponent=None, llm_max_calls=None, first_participant=start_number)
        configure_study(options)
        study = GuidedStudy(options.study_dir, options.hands_per_opponent, factory,
                            first_participant=options.first_participant)
        try:
            assert study.view()["next_participant"] == expected
        finally:
            study.close()


def test_old_participant_retains_four_hand_length_and_cap_on_new_study_server(tmp_path):
    from leduc.human_study import block_protocol

    first = GuidedStudy(tmp_path, 4, factory)
    try:
        state = start(first)
        while state["completed_blocks"] == 0:
            state = advance(first)
        first.dispatch("/api/study/pause", {})
    finally:
        first.close()
    # Old enrollment files recorded the block length but omitted the request cap.
    old_path = tmp_path / ".study" / "P01.json"
    old = json.loads(old_path.read_text())
    old.pop("llm_max_calls")
    old_path.write_text(json.dumps(old))

    def matched_factory(name):
        agent = factory(name)
        if name in ("llm", "llm-memory"):
            agent.max_calls = 48
        return agent

    reopened = GuidedStudy(tmp_path, 12, matched_factory)
    try:
        state = reopened.dispatch("/api/study/resume", {"code": "P01"})
        while state["game"]["opponent"] != "llm-memory":
            state = advance(reopened)
        assert state["hands_per_opponent"] == 4 and reopened.game.agent.max_calls == 10
        reopened.dispatch("/api/study/pause", {})
        state = start(reopened)
        assert state["participant"] == "P02" and state["hands_per_opponent"] == 12
        while state["game"]["opponent"] != "llm-memory" or state["game"]["completed"] != 12:
            state = advance(reopened)
        assert reopened.game.agent.max_calls == 48 and len(reopened.game.agent._completed_hands) == 12
        path = tmp_path / f"human-P02-{state['block_index']:02d}.jsonl"
        (header, totals), = list(read_sessions(path))
        assert header["block_protocol"] == block_protocol(12)
        assert totals.hands == 12 and totals.hands_as_small_blind == totals.hands_in_seat_zero == 6
        assert json.loads(path.read_text().splitlines()[-1])["completed"] == 12
        assert json.loads(old_path.read_text()) == old
    finally:
        reopened.close()


def test_llm_blocks_wait_out_rate_limits_and_never_fall_back(tmp_path, monkeypatch):
    from leduc.agents import llm_agent
    monkeypatch.setattr(llm_agent, 'sleep', lambda seconds: None)
    calls = Counter()
    exhausted = {"on": False}

    def limited(name):
        agent = factory(name)
        if name in ("llm", "llm-memory"):
            answer = agent._completion

            def complete(payload):
                calls[name] += 1
                if exhausted["on"]:
                    raise llm_agent.APIError("http_429", retry_after=3600)
                if calls[name] % 2:  # every other request is rate-limited once
                    raise llm_agent.APIError("http_429", retry_after=20)
                return answer(payload)
            agent._completion = complete
        return agent
    app = GuidedStudy(tmp_path, 2, limited)
    try:
        state = start(app)
        assert not hasattr(app.game.agent, "allow_fallback")  # only LLM opponents change
        while state["game"]["opponent"] != "llm-memory" or state["game"]["completed"] != 1:
            state = advance(app)
        assert app.game.agent.allow_fallback is False and app.game.agent.retry_wait_seconds == 120
        exhausted["on"] = True
        with pytest.raises(ValueError, match="resume with P01"):
            while True:
                state = advance(app)
        assert app.view()["phase"] == "intake"
        saved = sorted(tmp_path.glob("human-P01-*.jsonl"))
        assert all(read_sessions(p) for p in saved)
        assert all(header["opponent"] != "llm-memory" for p in saved for header, _ in read_sessions(p))
        exhausted["on"] = False
        state = app.dispatch("/api/study/resume", {"code": "P01"})
        assert state["recovered_block"] and state["game"]["opponent"] == "llm-memory"
        assert state["game"]["completed"] == 0
        while state["phase"] == "playing":
            state = advance(app)
        paths = sorted(tmp_path.glob("human-P01-*.jsonl"))
        assert len(paths) == 7
        assert all(totals.agent_fallbacks == 0 for p in paths for _, totals in read_sessions(p))
        assert calls["llm"] and calls["llm-memory"]
    finally:
        app.close()

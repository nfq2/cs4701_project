from argparse import Namespace
import json
import sqlite3

import pytest

from leduc.hosted_run import (Ledger, ProviderError, StopRun, clean_response, retry_seconds, run)


def payload(legal=("raise", "fold")):
    return {"response_format": {"json_schema": {"schema": {"properties": {"action": {"enum": legal}}}}}}


def legal_response(p):
    legal = p["response_format"]["json_schema"]["schema"]["properties"]["action"]["enum"]
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"action": "fold" if "fold" in legal else legal[0]}),
                                                               "reasoning": "do not persist this"}}],
            "usage": {"prompt_tokens": 70, "completion_tokens": 10}}


def test_real_cooldowns_and_only_sanitized_action_is_retained():
    assert retry_seconds({"Retry-After": "1"}, '{"message":"Please try again in 2m4.2s."}', 0) == 124.2
    assert retry_seconds({"x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "800ms"}, "", 0) == .8
    assert retry_seconds({"Retry-After": "Thu, 01 Jan 1970 00:02:00 GMT"}, "", 5) == 115
    assert clean_response(legal_response(payload()), payload()) == ("fold", 70, 10)


def test_budget_and_payload_replay_survive_reopening(tmp_path):
    now = lambda: 100.0
    args = (tmp_path, 2, 0, legal_response, now, lambda _: None)
    path = tmp_path / "ledger"
    with sqlite3.connect(path) as db:
        l = Ledger(db, *args)
        assert l.decide("j", "a", 1, payload()) == ("fold", 70, 10)
    with sqlite3.connect(path) as db:
        l = Ledger(db, *args)
        assert l.decide("j", "a", 1, payload()) == ("fold", 70, 10)
        assert l.scalar("SELECT count(*) FROM attempts") == 1
        with pytest.raises(StopRun, match="replayed_prompt_changed"):
            l.decide("j", "a", 1, payload(("call",)))
        l.decide("j", "a", 2, payload())
        with pytest.raises(StopRun, match="global_request_limit"):
            l.decide("j", "a", 3, payload())


def test_rate_limited_run_resumes_same_memory_and_preserves_accepted_requests(tmp_path):
    directory = tmp_path / "hosted"
    args = Namespace(output=directory, call_budget=720, min_interval=0, retry_uncertain=False)
    clock = [1000.]
    seen = []
    def send(p):
        seen.append(p)
        if len(seen) == 15:
            raise ProviderError(429, 180)
        return legal_response(p)

    def sleep(seconds):
        clock[0] += seconds

    assert run(args, send, lambda: clock[0], sleep) == 75
    status = json.loads((directory / "run-status.json").read_text())
    assert status["attempts"] == 15 and status["accepted"] == 14
    assert status["next_allowed_epoch"] == 1181
    assert run(args, send, lambda: clock[0], sleep) == 75 and len(seen) == 15
    clock[0] += 181
    assert run(args, send, lambda: clock[0], sleep) == 0
    assert seen[14] == seen[15]  # same previously rate-limited decision after reconstruction
    summary = json.loads((directory / "run-status.json").read_text())
    assert summary["attempts"] == len(seen) == summary["accepted"] + 1
    assert summary["completed_matches"] == 33
    report = json.loads((directory / "partial-results.json").read_text())
    assert all(j["status"] == "completed" for j in report["jobs"])
    match_rows = [json.loads(line) for line in (directory / "matches.jsonl").read_text().splitlines()]
    attempts = sum(s.get("api_calls", 0) for r in match_rows for s in r["agents"].values())
    assert attempts == len(seen)
    assert all(s.get("fallbacks", 0) == 0 for r in match_rows for s in r["agents"].values())
    assert run(args, send, lambda: clock[0], sleep) == 0 and len(seen) == attempts


def test_oversize_match_does_not_bar_others_and_cap_is_hard(tmp_path):
    args = Namespace(output=tmp_path / 'hosted', call_budget=3, min_interval=0)
    count = [0]
    def send(p):
        count[0] += 1
        if count[0] == 1:
            raise ProviderError(413)
        return legal_response(p)
    assert run(args, send, lambda: 1000., lambda _: None) == 2
    with sqlite3.connect(args.output / 'requests.sqlite3') as db:
        attempts = db.execute('SELECT job,status FROM attempts ORDER BY id').fetchall()
    assert [a[1] for a in attempts] == ['http_413', 'ok', 'ok']
    assert attempts[0][0] != attempts[1][0]
    assert run(args, send, lambda: 1000., lambda _: None) == 2 and count[0] == 3


def test_long_refills_reset_transient_attempt_limit_but_still_count(tmp_path):
    clock, calls = [5000.], [0]

    def send(p):
        calls[0] += 1
        if calls[0] <= 5:
            raise ProviderError(429, 300, {"x-ratelimit-limit-requests": 1000})
        response = legal_response(p)
        response["_rate_limits"] = {"x-ratelimit-limit-tokens": 8000}
        return response

    with sqlite3.connect(tmp_path / "ledger") as db:
        ledger = Ledger(db, tmp_path, 7, 0, send, lambda: clock[0], lambda _: None)
        for expected in range(1, 6):
            with pytest.raises(StopRun, match="provider_cooldown") as failure:
                ledger.decide("job", "llm-memory", 1, payload())
            assert calls[0] == expected
            clock[0] = failure.value.until
        assert ledger.decide("job", "llm-memory", 1, payload()) == ("fold", 70, 10)
        assert ledger.scalar("SELECT count(*) FROM attempts") == 6
        ledger.status("running")
        assert json.loads((tmp_path / "run-status.json").read_text())["rate_limits"] == {
            "x-ratelimit-limit-requests": 1000, "x-ratelimit-limit-tokens": 8000}


def test_inflight_with_unknown_outcome_is_charged_and_requires_acknowledgement(tmp_path):
    attempts = []
    def interrupted(p):
        attempts.append(p)
        raise KeyboardInterrupt

    args = Namespace(output=tmp_path / "run", call_budget=2, min_interval=0)
    with pytest.raises(KeyboardInterrupt):
        run(args, interrupted)
    assert run(args, interrupted) == 2 and len(attempts) == 1
    status = json.loads((args.output / "run-status.json").read_text())
    assert status["reason"] == "unconfirmed_inflight_request" and status["attempts"] == 1
    args.retry_uncertain = True
    assert run(args, legal_response) == 2
    with sqlite3.connect(args.output / "requests.sqlite3") as db:
        assert db.execute("SELECT status FROM attempts ORDER BY id").fetchall() == [("unconfirmed",), ("ok",)]


def test_48_attempts_per_agent_in_a_match_include_failed_requests(tmp_path):
    from leduc.hosted_run import BlockedMatch
    now = [1000.]
    def fail(p):
        raise ProviderError(413)
    with sqlite3.connect(tmp_path / "ledger") as db:
        ledger = Ledger(db, tmp_path, 720, 0, legal_response, lambda: now[0], lambda _: None)
        for turn in range(1, 48):
            ledger.decide("j", "llm", turn, payload())
        ledger.send = fail
        with pytest.raises(BlockedMatch, match="request_too_large"):
            ledger.decide("j", "llm", 48, payload())
        ledger.send = legal_response
        with pytest.raises(BlockedMatch, match="agent_match_request_limit"):
            ledger.decide("j", "llm", 49, payload())
        assert ledger.decide("j", "llm-memory", 1, payload()) == ("fold", 70, 10)


def test_short_429_burst_recovers_same_saved_turn_after_refill(tmp_path):
    clock, sent = [1000.], []
    def send(p):
        sent.append((clock[0], p))
        if len(sent) <= 4:
            raise ProviderError(429, 3.)
        return legal_response(p)
    def sleep(seconds):
        clock[0] += seconds
    with sqlite3.connect(tmp_path / "ledger") as db:
        ledger = Ledger(db, tmp_path, 10, 0, send, lambda: clock[0], sleep)
        assert ledger.decide("j", "llm-memory", 9, payload()) == ("fold", 70, 10)
        assert len(sent) == 5 and sent[-1][0] >= sent[0][0] + 64
        assert len({json.dumps(item[1]) for item in sent}) == 1
        assert ledger.scalar("SELECT count(*) FROM attempts") == 5


def test_remaining_and_reset_headers_gate_before_reserving_and_survive_restart(tmp_path):
    from leduc.hosted_run import MODEL, quota_windows
    path = tmp_path / "ledger"
    clock, count = [2000.], []
    observed = quota_windows({"x-ratelimit-remaining-tokens": "1200", "x-ratelimit-reset-tokens": "18.5s",
                              "x-ratelimit-remaining-requests": "20", "x-ratelimit-reset-requests": "23h",
                              "x-secret": "ignored"})
    assert observed == {"tokens": (1200, 18.5), "requests": (20, 82800)}
    def send(p):
        count.append(clock[0])
        response = legal_response(p)
        response["_quota_windows"] = observed
        return response
    def sleep(seconds):
        with sqlite3.connect(path) as check:
            assert check.execute("SELECT count(*) FROM attempts").fetchone()[0] == 1
        clock[0] += seconds
    p = dict(payload(), model=MODEL, max_completion_tokens=2048, messages=[{"content": "test"}])
    with sqlite3.connect(path) as db:
        Ledger(db, tmp_path, 4, 0, send, lambda: clock[0], sleep).decide("a", "llm", 1, p)
    with sqlite3.connect(path) as db:
        ledger = Ledger(db, tmp_path, 4, 0, send, lambda: clock[0], sleep)
        ledger.decide("b", "llm-memory", 1, p)
        assert count == [2000., 2018.75]
        ledger.status("running")
        status = json.loads((tmp_path / "run-status.json").read_text())
        assert status["adaptive_quota_pacing"] and all(x["model"] == MODEL for x in status["quota_windows"])


def test_old_quota_snapshot_uses_last_minute_of_actual_usage(tmp_path):
    from leduc.hosted_run import MODEL
    now = [1000.]
    def send(p):
        response = legal_response(p)
        response["usage"] = {"prompt_tokens": 5300, "completion_tokens": 300}
        response["_rate_limits"] = {"x-ratelimit-limit-tokens": 8000}
        return response
    def sleep(seconds):
        now[0] += seconds
    with sqlite3.connect(tmp_path / "ledger") as db:
        ledger = Ledger(db, tmp_path, 4, 0, send, lambda: now[0], sleep)
        p = dict(payload(), model=MODEL, max_completion_tokens=2048, messages=[{"content": "x" * 12000}])
        ledger.decide("a", "llm-memory", 1, p)
        now[0] += 10
        assert ledger.quota_ready_at(MODEL, "llm-memory", 12020, 2048) == 1060.25
        assert ledger.quota_ready_at("different-model", "llm-memory", 12020, 2048) == 0
        ledger.decide("a", "llm-memory", 2, p)
        assert now[0] == 1060.25


def test_groq_daily_limit_is_explicit_and_sanitized(monkeypatch):
    from io import BytesIO
    from urllib.error import HTTPError
    from leduc.hosted_run import daily_token_quota, request_groq

    def body(scope):
        return json.dumps({"error": {"message": f"Private org identifier on tokens ({scope}): "
                                     "Limit 200,000, Used 199,921, Requested 3,210. Please try again in 5m."}})
    assert daily_token_quota(body("TPM")) is None
    assert daily_token_quota("invalid") is None
    assert daily_token_quota('{"other":"(TPD): Limit 1, Used 0, Requested 2"}') is None
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    def fake_http(*args, **kwargs):
        raise HTTPError("https://example.invalid", 429, "rate limited", {"Retry-After": "400"},
                        BytesIO(body("TPD").encode()))
    monkeypatch.setattr("leduc.hosted_run.urlopen", fake_http)
    with pytest.raises(ProviderError) as failure:
        request_groq(payload())
    assert failure.value.daily == {"limit": 200000, "used": 199921, "requested": 3210}
    assert failure.value.delay == 400


def test_daily_admission_charges_accepted_usage_and_refills_across_restarts(tmp_path):
    from leduc.hosted_run import MODEL
    clock = [1000.]
    path = tmp_path / "ledger"
    p = dict(payload(), model=MODEL, max_completion_tokens=2048, messages=[{"content": "x" * 200}])
    sent = []
    def send(p):
        sent.append(p)
        if len(sent) == 1:
            raise ProviderError(429, 800, daily={"limit": 86400, "used": 86300, "requested": 700})
        response = legal_response(p)
        response["usage"] = {"prompt_tokens": 300, "completion_tokens": 100}
        return response
    def sleep(seconds):
        clock[0] += seconds
    with sqlite3.connect(path) as db:
        ledger = Ledger(db, tmp_path, 10, 0, send, lambda: clock[0], sleep)
        with pytest.raises(StopRun) as paused:
            ledger.decide("a", "llm", 1, p)
        # The provider's 801 s backoff exceeds the 601 s estimated refill.
        assert paused.value.until == 1801 and len(sent) == 1
    clock[0] = 1801.
    with sqlite3.connect(path) as db:
        ledger = Ledger(db, tmp_path, 10, 0, send, lambda: clock[0], sleep)
        ledger.decide("a", "llm", 1, p)
        assert len(sent) == 2
        assert ledger.scalar("SELECT estimated_used FROM daily_tokens") == 86300 - 801 + 400
        # Cached replay is free of both network charges and duplicate token usage.
        ledger.decide("a", "llm", 1, p)
        assert ledger.scalar("SELECT estimated_used FROM daily_tokens") == 85899
        with pytest.raises(StopRun) as proactive:
            ledger.decide("b", "llm", 1, dict(p, messages=[{"content": "y" * 200}]))
        assert proactive.value.until > 3000 and len(sent) == 2
        ledger.status("paused", "quota_headroom", proactive.value.until)
        reported, = json.loads((tmp_path / "run-status.json").read_text())["confirmed_daily_token_buckets"]
        assert reported["scope"] == "TPD" and reported["reported_used"] == 86300
        assert reported["estimated_remaining_now"] == 501
        # TPM headroom cannot erase a confirmed daily bound.
        ledger.observe_windows(MODEL, {"tokens": (8000, 5)})
        assert ledger.quota_ready_at(MODEL, "llm", 250, 2048) > 3000
    clock[0] += 86400
    with sqlite3.connect(path) as db:
        ledger = Ledger(db, tmp_path, 10, 0, send, lambda: clock[0], sleep)
        assert ledger.quota_ready_at(MODEL, "llm", 250, 2048) == 0
        ledger.decide("b", "llm", 1, dict(p, messages=[{"content": "y" * 200}]))
        assert len(sent) == 3

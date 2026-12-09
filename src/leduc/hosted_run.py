"""Run or resume the matched Groq tournament with an on-disk request ledger."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from leduc.agents import AGENTS, LLMAgent, MemoryLLMAgent
from leduc.agents.factory import load_study_key
from leduc.agents.llm_agent import PROVIDERS
from leduc.runner import run_match
from leduc.tournament import (DEFAULT_SCHEDULE_SEED, HOSTED, MATCHED_HANDS, MATCHED_REPLICATES,
                              OFFLINE, make_plan, schedule, summarize_run)

GLOBAL_LIMIT = 720
MODEL = "openai/gpt-oss-120b"
RETRIES = 3
MAX_INLINE_WAIT = 60


class StopRun(Exception):
    def __init__(self, reason, until=0):
        super().__init__(reason)
        self.until = until


class BlockedMatch(Exception):
    """This matchup cannot continue, but other scheduled pairs may proceed."""


class ProviderError(Exception):
    def __init__(self, status, delay=0, limits=None, windows=None, daily=None):
        self.status = status
        self.delay = delay
        self.limits = limits or {}
        self.windows = windows or {}
        self.daily = daily


def duration_seconds(value):
    value = str(value or "").strip().lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return float(value)
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)", value)
    if parts and "".join(n + u for n, u in parts) == value:
        factors = {"ms": .001, "s": 1, "m": 60, "h": 3600, "d": 86400}
        return sum(float(n) * factors[u] for n, u in parts)
    return 0.


def retry_seconds(headers, body, now):
    raw = headers.get("Retry-After", "")
    delay = duration_seconds(raw)
    if raw and not delay:
        try:
            delay = max(0, parsedate_to_datetime(raw).timestamp() - now)
        except (ValueError, TypeError, OverflowError):
            pass
    # Groq sometimes expresses the binding limit in its message, even while a
    # different rate window has headroom. Retain only the extracted duration.
    match = re.search(r"try again in\s+([0-9.mshd]+)", body, re.I)
    if match:
        delay = max(delay, duration_seconds(match.group(1).rstrip(".")))
    for unit in ("tokens", "requests"):
        if str(headers.get("x-ratelimit-remaining-" + unit, "")) == "0":
            delay = max(delay, duration_seconds(headers.get("x-ratelimit-reset-" + unit)))
    return delay


def daily_token_quota(body):
    """Extract only explicit TPD numbers from Groq's error message."""
    try:
        message = json.loads(body)["error"]["message"]
    except (KeyError, ValueError, TypeError):
        return None
    if not isinstance(message, str):
        return None
    integer = r"([0-9]{1,3}(?:,[0-9]{3}){1,4}|[0-9]{1,15})"
    match = re.search(r"\(TPD\)\s*:\s*Limit\s+" + integer + r"\s*,\s*Used\s+" + integer
                      + r"\s*,\s*Requested\s+" + integer + r"(?![0-9A-Za-z]|[,.][0-9])", message, re.I)
    if match:
        limit, used, requested = (int(n.replace(",", "")) for n in match.groups())
        if limit > 0 and requested > 0:
            return {"limit": limit, "used": used, "requested": requested}
    return None


def request_groq(payload):
    key = os.environ["GROQ_API_KEY"]
    request = Request(PROVIDERS["groq"][0], data=json.dumps(payload).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "leduc-agents/0.1"})
    try:
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
            if isinstance(result, dict):
                result["_rate_limits"] = rate_limits(response.headers)
                result["_quota_windows"] = quota_windows(response.headers)
            return result
    except HTTPError as exc:
        with exc:
            body = exc.read(16384).decode("utf-8", "replace")
            delay = retry_seconds(exc.headers, body, time.time()) if exc.code == 429 else 0
            daily = daily_token_quota(body) if exc.code in (413, 429) else None
            # Permanent per-request limits should not pause all other opponents.
            too_large = exc.code == 413 or (exc.code in (400, 429) and
                        ("request too large" in body.lower() or "context_length_exceeded" in body.lower()))
            if daily and daily["requested"] > daily["limit"]:
                too_large = True
            raise ProviderError(413 if too_large else exc.code, delay, rate_limits(exc.headers),
                                quota_windows(exc.headers), daily) from None
    except (URLError, OSError, TimeoutError):
        raise ProviderError(503) from None
    except (ValueError, UnicodeError):
        raise ProviderError(502) from None


def rate_limits(headers):
    numeric = {}
    for key in ("x-ratelimit-limit-requests", "x-ratelimit-limit-tokens"):
        value = str(headers.get(key, ""))
        if re.fullmatch(r"[0-9]{1,15}", value):
            numeric[key] = int(value)
    return numeric


def quota_windows(headers):
    windows = {}
    for unit in ("tokens", "requests"):
        remaining = str(headers.get("x-ratelimit-remaining-" + unit, ""))
        reset = duration_seconds(headers.get("x-ratelimit-reset-" + unit))
        if re.fullmatch(r"[0-9]{1,15}", remaining) and 0 < reset < 366 * 86400:
            windows[unit] = (int(remaining), reset)
    return windows


def atomic_text(path, content):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def clean_response(response, payload):
    """Keep only a validated legal action and reported token counts. Drop model reasoning."""
    try:
        choice = response["choices"][0]
        obj = json.loads(choice["message"]["content"])
        legal = payload["response_format"]["json_schema"]["schema"]["properties"]["action"]["enum"]
        if choice["finish_reason"] != "stop" or set(obj) != {"action"} or obj["action"] not in legal:
            raise ValueError
        usage = response.get("usage") or {}
        counts = [usage.get(key, 0) for key in ("prompt_tokens", "completion_tokens")]
        if not all(type(x) is int and x >= 0 for x in counts):
            raise ValueError
    except (TypeError, ValueError, KeyError, IndexError, AttributeError):
        raise ProviderError(422) from None
    return obj["action"], *counts


class Ledger:
    def __init__(self, db, directory, cap, interval, send, now, sleep):
        self.db, self.directory = db, directory
        self.cap, self.interval, self.send = cap, interval, send
        self.now, self.sleep = now, sleep
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        # One committed reservation per network attempt. Interrupted reservations
        # are retained as charges, even when the provider outcome is unknown.
        db.executescript("""
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, job TEXT NOT NULL, agent TEXT NOT NULL, turn INTEGER NOT NULL,
                digest TEXT NOT NULL, status TEXT NOT NULL, started REAL NOT NULL,
                elapsed REAL NOT NULL DEFAULT 0, paced REAL NOT NULL DEFAULT 0,
                not_before REAL NOT NULL DEFAULT 0, action TEXT,
                prompt_tokens INTEGER NOT NULL DEFAULT 0, completion_tokens INTEGER NOT NULL DEFAULT 0);
            CREATE INDEX IF NOT EXISTS turns ON attempts(job,agent,turn);
            CREATE TABLE IF NOT EXISTS identity (plan_hash TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS rate_limits (name TEXT PRIMARY KEY, value INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS quota_windows (model TEXT, unit TEXT, remaining INTEGER,
                observed REAL, reset_at REAL, PRIMARY KEY(model, unit));
            CREATE TABLE IF NOT EXISTS prompt_costs (model TEXT, agent TEXT, tokens_per_byte REAL,
                PRIMARY KEY(model, agent));
            CREATE TABLE IF NOT EXISTS daily_tokens (
                model TEXT PRIMARY KEY, token_limit INTEGER, reported_used INTEGER,
                reported_requested INTEGER, reported_at REAL, request_digest TEXT,
                estimated_used REAL, accounted_at REAL);
        """)

    def scalar(self, query, params=()):
        return self.db.execute(query, params).fetchone()[0]

    def status(self, state, reason=None, until=0):
        daily = []
        for r in self.db.execute("SELECT * FROM daily_tokens"):
            remaining = r["token_limit"] - self.daily_used(r, self.now())
            daily.append({"scope": "TPD", "model": r["model"], "token_limit": r["token_limit"],
                          "reported_used": r["reported_used"], "reported_requested": r["reported_requested"],
                          "reported_at": r["reported_at"], "estimated_remaining_now": math.floor(remaining)})
        data = {"state": state, "reason": reason, "attempts": self.scalar("SELECT count(*) FROM attempts"),
                "budget": self.cap, "accepted": self.scalar("SELECT count(*) FROM attempts WHERE status='ok'"),
                "completed_matches": sum(1 for _ in (self.directory / "logs").glob("*.jsonl")),
                "rate_limits": dict(self.db.execute("SELECT name,value FROM rate_limits")),
                "adaptive_quota_pacing": True,
                "quota_windows": [dict(r) for r in self.db.execute("SELECT * FROM quota_windows")],
                "confirmed_daily_token_buckets": daily,
                "next_allowed_epoch": until or None,
                "next_allowed_utc": datetime.fromtimestamp(until, timezone.utc).isoformat() if until else None}
        atomic_text(self.directory / "run-status.json", json.dumps(data, indent=2) + "\n")

    def observe_windows(self, model, windows):
        now = self.now()
        self.db.executemany("INSERT OR REPLACE INTO quota_windows VALUES (?,?,?,?,?)",
                            [(model, unit, remaining, now, now + reset)
                             for unit, (remaining, reset) in windows.items()])

    @staticmethod
    def daily_used(bucket, now):
        elapsed = max(0, now - bucket["accounted_at"])
        return max(0., bucket["estimated_used"] - elapsed * bucket["token_limit"] / 86400)

    def quota_ready_at(self, model, agent, prompt_bytes, completion_cap, digest=None):
        """Wait for published headroom before spending another network attempt."""
        if model != MODEL:
            return 0.
        ratio = self.scalar("SELECT max(tokens_per_byte) FROM prompt_costs WHERE model=? AND agent=?",
                            (model, agent)) or .35
        # Compare against the whole declared output allowance. Provider admission
        # can reserve more than the completion actually consumes.
        demand = math.ceil(prompt_bytes * ratio * 1.10) + 32 + completion_cap
        now = self.now()
        ready_at = 0.
        bucket = self.db.execute("SELECT * FROM daily_tokens WHERE model=?", (model,)).fetchone()
        if bucket is not None:
            limit = bucket["token_limit"]
            # A retry's reported admission cost is more precise than a prompt estimate.
            needed = bucket["reported_requested"] if digest == bucket["request_digest"] else min(demand, limit)
            deficit = self.daily_used(bucket, now) + needed - limit
            if deficit > 0:
                ready_at = max(now, bucket["accounted_at"]) + deficit * 86400 / limit + 1
        live_tokens = False
        for window in self.db.execute("SELECT * FROM quota_windows WHERE model=? AND reset_at>?", (model, now)):
            unit = window["unit"]
            if unit == "tokens":
                live_tokens = True
            needed = demand if unit == "tokens" else 1
            if needed > window["remaining"]:
                ready_at = max(ready_at, window["reset_at"] + .25)
        if live_tokens:
            return ready_at
        # Older ledger versions saved the model's limit and observed usage, but
        # not remaining/reset headers. This run's frozen plan has a single model.
        limit = self.scalar("SELECT max(value) FROM rate_limits WHERE name='x-ratelimit-limit-tokens'")
        if limit:
            recent = self.db.execute("""SELECT started, prompt_tokens+completion_tokens AS cost FROM attempts
                WHERE status='ok' AND started>? ORDER BY started""", (now - 60,)).fetchall()
            excess = sum(r["cost"] for r in recent) + min(demand, limit) - limit
            for entry in recent:
                if excess <= 0:
                    break
                ready_at = max(ready_at, entry["started"] + 60.25)
                excess -= entry["cost"]
        return ready_at

    def completion(self, job, agent):
        turn = 0

        def complete(payload):
            nonlocal turn
            turn += 1
            action, prompt, completion = self.decide(job, agent, turn, payload)
            return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"action": action})}}],
                    "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}
        return complete

    def decide(self, job, agent, turn, payload):
        key = (job, agent, turn)
        digest = hashlib.sha256(canonical(payload).encode()).hexdigest()
        model = payload.get("model", "")
        prompt_bytes = len(canonical(payload.get("messages", [])).encode())
        while True:
            retry_window = 0.
            prior = self.db.execute("SELECT * FROM attempts WHERE job=? AND agent=? AND turn=? ORDER BY id", key).fetchall()
            if any(r["digest"] != digest for r in prior):
                raise StopRun("replayed_prompt_changed")
            if prior:
                last = prior[-1]
                if last["status"] == "ok":
                    return last["action"], last["prompt_tokens"], last["completion_tokens"]
                if last["status"] == "http_413":
                    raise BlockedMatch("request_too_large")
                if last["status"] == "reserved":
                    raise StopRun("unconfirmed_inflight_request")
                # A meaningful provider refill pauses this decision instead of
                # exhausting the transient retry allowance. Every attempt,
                # including a post-refill retry, still consumes both hard caps.
                failures = 0
                short_429_expiries = []
                for entry in prior:
                    if entry["status"] == "http_429" and entry["not_before"] - entry["started"] >= MAX_INLINE_WAIT:
                        failures = 0
                        short_429_expiries.clear()
                    elif entry["status"] == "http_429":
                        expiry = entry["not_before"] + MAX_INLINE_WAIT
                        if self.now() < expiry:
                            failures += 1
                            short_429_expiries.append(expiry)
                    else:
                        failures += 1
                if failures >= RETRIES + 1:
                    if not short_429_expiries or last["status"] != "http_429":
                        raise BlockedMatch("decision_retry_limit")
                    # Preserve this turn on short bursts of rate-limit errors;
                    # once their refill interval elapses, retry the same prompt.
                    retry_window = min(short_429_expiries)
            if self.scalar("SELECT count(*) FROM attempts") >= self.cap:
                raise StopRun("global_request_limit")
            if self.scalar("SELECT count(*) FROM attempts WHERE job=? AND agent=?", (job, agent)) >= 48:
                raise BlockedMatch("agent_match_request_limit")
            started, until = self.db.execute("SELECT max(started), max(not_before) FROM attempts").fetchone()
            earliest = max((started + self.interval) if started is not None else 0, until or 0)
            quota_earliest = max(self.quota_ready_at(model, agent, prompt_bytes, payload.get("max_completion_tokens", 0), digest),
                                 retry_window)
            quota_wait = quota_earliest > earliest
            earliest = max(earliest, quota_earliest)
            wait = max(0, earliest - self.now())
            if wait > MAX_INLINE_WAIT:
                raise StopRun("quota_headroom" if quota_wait else "provider_cooldown", earliest)
            if wait:
                self.status("waiting", "quota_headroom" if quota_wait else "provider_spacing_or_cooldown", earliest)
                self.sleep(wait)
            with self.db:
                cursor = self.db.execute("""INSERT INTO attempts(job,agent,turn,digest,status,started,paced)
                            VALUES (?,?,?,?,'reserved',?,?)""", (*key, digest, self.now(), wait))
            attempt = cursor.lastrowid
            self.status("running")
            tick = time.monotonic()
            try:
                response = self.send(payload)
                action, prompt, completion = clean_response(response, payload)
            except ProviderError as exc:
                elapsed = time.monotonic() - tick
                retryable = exc.status in (408, 422, 429, 500, 502, 503, 504)
                delay = max(2 ** min(len(prior), RETRIES), exc.delay + 1) if retryable else 0
                with self.db:
                    self.db.executemany("INSERT OR REPLACE INTO rate_limits VALUES (?,?)", exc.limits.items())
                    self.observe_windows(model, exc.windows)
                    if exc.daily:
                        daily = exc.daily
                        observed = self.now()
                        self.db.execute("INSERT OR REPLACE INTO daily_tokens VALUES (?,?,?,?,?,?,?,?)",
                                        (model, daily["limit"], daily["used"], daily["requested"], observed,
                                         digest, daily["used"], observed))
                    self.db.execute("UPDATE attempts SET status=?,elapsed=?,not_before=? WHERE id=?",
                                    (f"http_{exc.status}", elapsed, self.now() + delay if delay else 0, attempt))
                if exc.status == 413:
                    raise BlockedMatch("request_too_large") from None
                if not retryable:
                    raise StopRun(f"provider_http_{exc.status}") from None
                continue
            with self.db:
                limits = rate_limits(response.get("_rate_limits", {}))
                self.db.executemany("INSERT OR REPLACE INTO rate_limits VALUES (?,?)", limits.items())
                self.observe_windows(model, response.get("_quota_windows", {}))
                bucket = self.db.execute("SELECT * FROM daily_tokens WHERE model=?", (model,)).fetchone()
                if bucket is not None:
                    observed = self.now()
                    used = self.daily_used(bucket, observed) + prompt + completion
                    self.db.execute("UPDATE daily_tokens SET estimated_used=?,accounted_at=? WHERE model=?",
                                    (used, max(observed, bucket["accounted_at"]), model))
                if model and prompt and prompt_bytes:
                    self.db.execute("""INSERT INTO prompt_costs VALUES (?,?,?) ON CONFLICT(model,agent)
                        DO UPDATE SET tokens_per_byte=max(tokens_per_byte,excluded.tokens_per_byte)""",
                                    (model, agent, prompt / prompt_bytes))
                self.db.execute("""UPDATE attempts SET status='ok',elapsed=?,action=?,prompt_tokens=?,
                                completion_tokens=? WHERE id=?""", (time.monotonic() - tick, action, prompt, completion, attempt))
            return action, prompt, completion


def finalized_record(path, job):
    with path.open(encoding="utf-8") as stream:
        last = None
        for line in stream:
            last = line
    summary = json.loads(last) if last else {}
    if summary.get("type") != "match_summary" or summary["seed"] != job["seed"]:
        raise ValueError(f"Invalid finalized match log {path.name}")
    return {**job, "hands": summary["hands"], "agents": summary["agents"]}


def finalize(raw, final, ledger, job):
    """Restore measured transport timing and attempts, even after replaying cached decisions."""
    indexed = Counter()
    totals = {}
    key = final.stem
    temp = final.with_suffix(".complete.tmp")
    with raw.open(encoding="utf-8") as source, temp.open("w", encoding="utf-8") as target:
        for line in source:
            event = json.loads(line)
            if event["type"] == "action":
                agent = (job["a"], job["b"])[event["agent_index"]]
                if agent in HOSTED:
                    indexed[agent] += 1
                    sql = """SELECT count(*), sum(elapsed), sum(paced), sum(status='ok')
                             FROM attempts WHERE job=? AND agent=? AND turn=?"""
                    count, elapsed, paced, accepted = ledger.db.execute(sql, (key, agent, indexed[agent])).fetchone()
                    if accepted != 1 or event["agent_metadata"]["fallback"]:
                        raise ValueError("The completed match contains an unconfirmed model action.")
                    event["decision_seconds"] = elapsed + paced
                    event["agent_metadata"].update(provider_seconds=elapsed, pacing_seconds=paced, transport_attempts=count)
                    total = totals.setdefault(agent, Counter())
                    total.update(api_calls=count, provider_seconds=elapsed, pacing_seconds=paced)
            elif event["type"] == "match_summary":
                for agent, t in totals.items():
                    stats = event["agents"][agent]
                    stats.update(t)
                    stats["mean_decision_seconds"] = (t["provider_seconds"] + t["pacing_seconds"]) / stats["decisions"]
            target.write(json.dumps(event) + "\n")
        target.flush()
        os.fsync(target.fileno())
    temp.replace(final)
    raw.unlink()


def run_locked(args, send, now, sleep):
    out = args.output
    db_path = out / "requests.sqlite3"
    if not db_path.exists() and any(p.name != ".runner.lock" for p in out.iterdir()):
        raise ValueError("The destination contains work from another run and has no request ledger.")
    (out / "logs").mkdir(exist_ok=True)
    players = {name: AGENTS[name]["factory"]() for name in OFFLINE}
    for name, cls in zip(HOSTED, (LLMAgent, MemoryLLMAgent)):
        players[name] = cls(model=MODEL, provider="groq", reasoning_effort="low", max_completion_tokens=2048,
                            timeout=30, max_calls=48, completion=lambda _: None)
    settings = argparse.Namespace(group="hosted", protocol="matched", seed=DEFAULT_SCHEDULE_SEED,
                                  matches=MATCHED_REPLICATES, hands=MATCHED_HANDS, llm_max_calls=48)
    jobs = schedule(settings.group, settings.matches, settings.seed, settings.hands, settings.protocol)
    plan = make_plan(settings, players, jobs)
    plan["max_total_api_calls"] = args.call_budget
    plan["execution_order"] = "replicate-major"
    plan["transport"] = {"global_attempt_cap": args.call_budget, "agent_match_attempt_cap": 48,
                         "minimum_interval_seconds": float(args.min_interval), "maximum_retries_between_refills": RETRIES,
                         "unavailable_policy": "checkpoint or skip incomplete match, never substitute a random action"}
    with closing(sqlite3.connect(db_path)) as db:
        ledger = Ledger(db, out, args.call_budget, args.min_interval, send, now, sleep)
        fingerprint = hashlib.sha256(canonical(plan).encode()).hexdigest()
        saved = db.execute("SELECT plan_hash FROM identity").fetchone()
        if saved and saved[0] != fingerprint:
            raise ValueError("The saved configuration or model fingerprints differ from this invocation.")
        with db:
            db.execute("INSERT OR IGNORE INTO identity VALUES (?)", (fingerprint,))
        plan_path = out / "plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError("The saved plan differs from the journal.")
        if not plan_path.exists():
            atomic_text(plan_path, json.dumps(plan, indent=2) + "\n")
        if getattr(args, "retry_uncertain", False):
            with db:
                db.execute("UPDATE attempts SET status='unconfirmed' WHERE status='reserved'")
        records = {}
        recover_records(out, jobs, records)

        def publish():
            ordered = [records[(j["a"], j["b"], j["replicate"])] for j in jobs if (j["a"], j["b"], j["replicate"]) in records]
            atomic_text(out / "matches.jsonl", "".join(json.dumps(r) + "\n" for r in ordered))
            from leduc.partial_results import publish_partial
            publish_partial(out)

        blocked = {}
        try:
            for job in sorted(jobs, key=lambda j: j["replicate"]):
                a, b, replicate = job["a"], job["b"], job["replicate"]
                key = f"{a}-vs-{b}-{replicate}"
                final = out / "logs" / (key + ".jsonl")
                if final.exists():
                    records[a, b, replicate] = finalized_record(final, job)
                    continue
                for name in (a, b):
                    if name in HOSTED:
                        players[name]._completion = ledger.completion(key, name)
                raw = out / "logs" / (key + ".jsonl.partial")
                try:
                    with raw.open("w", encoding="utf-8") as stream:
                        run_match((players[a], players[b]), names=(a, b), hands=settings.hands,
                                  seed=job["seed"], log=stream, deal_policy="independent")
                except BlockedMatch as exc:
                    blocked[key] = str(exc)
                    continue
                finalize(raw, final, ledger, job)
                records[a, b, replicate] = finalized_record(final, job)
                publish()
                ledger.status("running")
        except StopRun as exc:
            # Never discard previously finalized jobs farther down the schedule.
            recover_records(out, jobs, records)
            publish()
            ledger.status("paused", str(exc), exc.until)
            return 75 if exc.until else 2
        publish()
        if blocked:
            ledger.status("partial", blocked)
            return 2
        summarize_run(out)
        ledger.status("complete")
        return 0


def recover_records(out, jobs, records):
    for j in jobs:
        a, b, i = j["a"], j["b"], j["replicate"]
        path = out / "logs" / f"{a}-vs-{b}-{i}.jsonl"
        if path.is_file():
            records[a, b, i] = finalized_record(path, j)


def run(args, send=request_groq, now=time.time, sleep=time.sleep):
    if not 1 <= args.call_budget <= GLOBAL_LIMIT or not math.isfinite(args.min_interval) or args.min_interval < 0:
        raise ValueError("The call budget must be 1–720 and pacing must be finite and nonnegative.")
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another process already owns this hosted run.") from None
        return run_locked(args, send, now, sleep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--call-budget", type=int, default=GLOBAL_LIMIT)
    parser.add_argument("--min-interval", type=float, default=6)
    parser.add_argument("--retry-uncertain", action="store_true",
                        help="Retry an interrupted attempt with no durable response; the original attempt stays charged.")
    args = parser.parse_args()
    try:
        if args.env_file:
            load_study_key("groq", args.env_file)
        if not os.environ.get("GROQ_API_KEY"):
            raise ValueError("Set GROQ_API_KEY or supply an --env-file.")
        sys.exit(run(args))
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()

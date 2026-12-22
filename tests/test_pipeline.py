"""Pipeline tests with simulated LLM replies (no network). Live quality is measured by benchmark/run.py."""
import json, time
import pandas as pd, pytest
from data_layer.core import connect, make_sample, quality_report, schema_dict
from llm import pipeline as P

SQL = json.dumps({"sql": "SELECT weekday, avg(fare_amount) AS avg_fare FROM trips GROUP BY 1 ORDER BY 1"})
TEXT = json.dumps({"answer": "**Headline**", "caption": "Fares by weekday"})

@pytest.fixture(scope="module")
def db():
    trip, zone, _ = make_sample(3000)
    con = connect(trip, zone); return con, schema_dict(con)

def play(monkeypatch, replies, key="GROQ_API_KEY"):
    """Replace the Groq (primary) call with a list of prepared replies."""
    monkeypatch.setenv(key, "test"); monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    seen, it = [], iter(replies)
    def call(prompt, user):
        seen.append(user); r = next(it)
        if isinstance(r, Exception): raise r
        return r
    monkeypatch.setattr(P, "_groq", call); return seen

def test_groq_is_primary_and_gemini_not_called(db, monkeypatch):
    play(monkeypatch, [SQL, TEXT])
    monkeypatch.setattr(P, "_gemini", lambda *a: pytest.fail("Gemini called although Groq succeeded"))
    r = P.ask(*db, "fare by weekday")
    assert r["provider"] == "Groq" and r["error"] is None

def test_gemini_backup_when_groq_fails(db, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test"); monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(P, "_groq", lambda *a: (_ for _ in ()).throw(P.LLMError("down")))
    replies = iter([SQL, TEXT])
    monkeypatch.setattr(P, "_gemini", lambda *a: next(replies))
    r = P.ask(*db, "fare by weekday")
    assert r["provider"] == "Gemini (backup)" and r["error"] is None

def test_good_answer_has_caption(db, monkeypatch):
    play(monkeypatch, [SQL, TEXT]); r = P.ask(*db, "fare by weekday")
    assert r["error"] is None and len(r["df"]) == 7 and r["caption"] == "Fares by weekday"

def test_failed_sql_is_retried_once(db, monkeypatch):
    seen = play(monkeypatch, ['{"sql":"SELECT nope FROM trips"}', SQL, TEXT]); r = P.ask(*db, "x")
    assert r["retries"] == 1 and r["error"] is None and "Your SQL failed" in seen[1]

def test_second_failure_stops(db, monkeypatch):
    play(monkeypatch, ['{"sql":"SELECT nope FROM trips"}'] * 2)
    assert P.ask(*db, "x")["error"]

@pytest.mark.parametrize("bad", [TimeoutError(), P.LLMError("empty reply"), "not json"])
def test_llm_failure_is_shown_not_faked(db, monkeypatch, bad):
    play(monkeypatch, [bad]); r = P.ask(*db, "How many trips were there?")
    assert r["error"] and r["df"] is None and "could not answer" in r["answer"]

@pytest.mark.parametrize("reason", ["length", "MAX_TOKENS"])
def test_truncated_reply_detected(reason):
    with pytest.raises(P.LLMError): P._checked('{"sql": "SEL', reason)

def test_memory_reaches_the_prompt_and_keeps_five(db, monkeypatch):
    m = P.Memory()
    for i in range(7): m.add(f"question {i}", "SELECT 1", "r")
    seen = play(monkeypatch, [SQL, TEXT]); P.ask(*db, "show that by hour", m)
    assert "question 6" in seen[0] and "question 1\n" not in seen[0] and len(m.turns) == 5

def test_slow_query_is_stopped(db):
    t0 = time.time()
    with pytest.raises(TimeoutError):
        P.run_sql(db[0], "SELECT count(*) FROM trips a, trips b, trips c WHERE a.fare_amount+b.fare_amount+c.fare_amount > 5", 1)
    assert time.time() - t0 < 5
    assert db[0].execute("SELECT count(*) FROM trips").fetchone()[0] > 0

@pytest.mark.parametrize("q", ["Who won the world cup?", "Average fare from JFK on Fridays?", "What percentage paid by cash?"])
def test_no_key_mode_refuses_what_it_cannot_answer(db, monkeypatch, q):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False); monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert P.ask(*db, q)["df"] is None

def test_quality_has_duplicates_and_outliers(db):
    q = quality_report(db[0]); assert "duplicate_rows" in q and "iqr_outliers_fare_amount" in q

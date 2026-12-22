"""Pipeline tests with fake LLM replies, no network needed."""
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
    """Swap the Groq call for canned replies."""
    monkeypatch.setenv(key, "test"); monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    seen, it = [], iter(replies)
    def call(prompt, user):
        seen.append(user); r = next(it)
        if isinstance(r, Exception): raise r
        return r
    down = lambda *a: (_ for _ in ()).throw(P.LLMError("down"))
    monkeypatch.setattr(P, "_groq2", down); monkeypatch.setattr(P, "_groq", call); return seen

def down(*a):
    raise P.LLMError("limit")

def all_keys(monkeypatch, **calls):
    """All providers down, except the ones given."""
    monkeypatch.setenv("GROQ_API_KEY", "test"); monkeypatch.setenv("GEMINI_API_KEY", "test")
    for name in ("_gemini", "_groq", "_groq2"): monkeypatch.setattr(P, name, calls.get(name, down))

@pytest.mark.parametrize("fn,label", [("_gemini", "Gemini"), ("_groq", "Groq"), ("_groq2", "Groq (second model)")])
def test_next_model_answers_when_earlier_ones_fail(db, monkeypatch, fn, label):
    replies = iter([SQL, TEXT]); all_keys(monkeypatch, **{fn: lambda *a: next(replies)})
    r = P.ask(*db, "fare by weekday")
    assert r["provider"] == label and r["error"] is None

def test_gemini_goes_first(db, monkeypatch):
    replies = iter([SQL, TEXT]); busy = lambda *a: pytest.fail("a backup was called although Gemini worked")
    all_keys(monkeypatch, _gemini=lambda *a: next(replies), _groq=busy, _groq2=busy)
    assert P.ask(*db, "fare by weekday")["provider"] == "Gemini"

def test_benchmark_mode_never_mixes_models(db, monkeypatch):
    play(monkeypatch, [P.LLMError("limit")])
    monkeypatch.setattr(P, "_groq2", lambda *a: pytest.fail("another model was used"))
    r = P.ask(*db, "fare by weekday", only="Groq")
    assert r["error"] and r["df"] is None

def test_second_model_sends_its_own_name(monkeypatch):
    sent = {}
    class Reply:
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}
    monkeypatch.setenv("GROQ_API_KEY", "test"); monkeypatch.delenv("GROQ_MODEL_2", raising=False)
    monkeypatch.setattr(P.requests, "post", lambda *a, **k: sent.update(k["json"]) or Reply())
    P._groq2("p", "u"); assert sent["model"] == "qwen/qwen3.8-27b" and sent["reasoning_format"] == "hidden"
    sent.clear(); P._groq("p", "u"); assert "reasoning_format" not in sent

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

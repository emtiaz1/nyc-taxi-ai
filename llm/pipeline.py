"""Question flow: write SQL, check + run it, then explain the result.

Gemini Flash-Lite is the primary LLM (most free requests a day: 500). If it fails
or its limit is used up, Groq answers, then a second Groq model. Rule-based
demo only when there is no key at all.
"""
import json, os, re, threading, time
import pandas as pd
import requests
from llm.guard import validate_sql

QUERY_SECONDS = 5   # LLM SQL gets 5s, no more

def detect_language(text):
    """Bengali letters in the text? Then 'bn', else 'en'."""
    return "bn" if any("\u0980" <= ch <= "\u09ff" for ch in str(text)) else "en"

LANG_RULE = {"en": "Answer in English.",
             "bn": "প্রশ্নটি বাংলায়, তাই উত্তর বাংলায় দিন। SQL ও column নাম ইংরেজিতেই থাকবে।"}
NO_KEY = "rule-based demo (no LLM key)"

class LLMError(RuntimeError):
    """Model reply was useless: empty, cut off, timed out, whatever."""

def _key(name):
    """Get a key from env / Streamlit secrets. Never print it."""
    if os.environ.get(name): return os.environ[name]
    try:
        import streamlit as st
        return st.secrets.get(name, "")
    except Exception:
        return ""

def system_prompt(schema):
    """Build the prompt: role, schema, examples, synonyms, rules, format."""
    cols = "\n".join(f"- {c['column']} ({c['type']}): {c['description']} e.g. {c['samples']}" for c in schema["columns"])
    syn = "\n".join(f"- {k} -> {v}" for k, v in schema["synonyms"].items())
    rules = "\n".join(f"- {r}" for r in schema["rules"])
    return f"""You are a DuckDB SQL analyst for NYC yellow taxi trips (October 2026).
Table trips columns:
{cols}
Synonyms:
{syn}
Business rules:
{rules}
Output ONLY JSON: {{"sql": "one DuckDB SELECT ...", "main_metric": "alias of the number column that answers the question"}} or {{"unanswerable": "reason"}} if the data cannot answer.
Never use tables other than trips/zones. Never add a LIMIT above 1000. Always alias aggregates clearly.
For "which is highest/lowest" return every group sorted best first, not LIMIT 1, so the answer can be compared and charted. If the user asks for a top N, use that N.
To compare a few named groups, return one row per group with a label column, not one wide row.
Informal wording is normal. Pick the closest columns and answer. Use "unanswerable" only when no column relates to the question at all (for example weather or driver names).
For follow-up questions, resolve "that", "it" or "those" from the conversation.
Questions may be in English or Bangla (বাংলা); understand both, SQL stays the same.
If unanswerable, write the reason in the same language as the question."""

def _gemini(prompt, user):
    """Ask Gemini once. Empty/short reply -> LLMError."""
    key = _key("GEMINI_API_KEY")
    if not key: raise LLMError("no Gemini key")
    model = _key("GEMINI_MODEL") or "gemini-3.5-flash-lite"   # far more free requests a day than Flash
    r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": key}, timeout=20,   # stuck? move on to Groq soon
        json={"system_instruction": {"parts": [{"text": prompt}]},
              "contents": [{"parts": [{"text": user}]}],
              "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"}})
    r.raise_for_status()
    cand = (r.json().get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    return _checked(text, cand.get("finishReason", ""))

def _groq(prompt, user, model=None):
    """Ask Groq once. Same deal as Gemini above."""
    key = _key("GROQ_API_KEY")
    if not key: raise LLMError("no Groq key")
    model = model or _key("GROQ_MODEL") or "openai/gpt-oss-120b"
    # Qwen can think out loud; hide that, we only want the JSON.
    extra = {"reasoning_format": "hidden"} if model.startswith("qwen/") else {}
    r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=60,
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "temperature": 0.1, **extra,
              "response_format": {"type": "json_object"},
              "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": user}]})
    r.raise_for_status()
    choice = r.json()["choices"][0]
    return _checked(choice["message"].get("content"), choice.get("finish_reason", ""))

def _groq2(prompt, user):
    """Second Groq model, same key. Groq lists limits per model."""
    return _groq(prompt, user, _key("GROQ_MODEL_2") or "qwen/qwen3.8-27b")

def _providers():
    """Who gets asked, in order."""
    return (("Gemini", _gemini), ("Groq", _groq), ("Groq (second model)", _groq2))

PROVIDERS = ("Gemini", "Groq", "Groq (second model)")

def model_name(provider):
    """Exact model behind a provider label, for the evaluation report."""
    return {"Gemini": _key("GEMINI_MODEL") or "gemini-3.5-flash-lite", "Groq": _key("GROQ_MODEL") or "openai/gpt-oss-120b",
            "Groq (second model)": _key("GROQ_MODEL_2") or "qwen/qwen3.8-27b"}.get(provider, provider)

def _checked(text, finish_reason):
    """'length' / 'MAX_TOKENS' finish reason = reply got cut off."""
    if str(finish_reason).lower() in ("length", "max_tokens"):
        raise LLMError("reply was cut off (finish_reason=length)")
    if not text or not text.strip():
        raise LLMError(f"empty reply (finish_reason={finish_reason or 'none'})")
    return text

def _reason(e):
    """Short failure reason, no key in it."""
    if isinstance(e, (requests.Timeout, TimeoutError)): return "timed out"
    if isinstance(e, requests.HTTPError): return f"HTTP {e.response.status_code}"
    return str(e) if isinstance(e, LLMError) else type(e).__name__

def _llm(prompt, user, only=None):
    """Gemini first. The others only if it fails. only="Gemini" asks
    just that one, so a benchmark never mixes models.

    Returns (parsed JSON dict, provider) or raises LLMError with every reason.
    """
    reasons = []
    for name, call in _providers():
        if only and name != only: continue
        try:
            found = re.search(r"\{.*\}", call(prompt, user), re.S)
            if not found: raise LLMError("reply was not JSON")
            return json.loads(found.group(0)), name
        except Exception as e:
            reasons.append(f"{name}: {_reason(e)}")
    raise LLMError("; ".join(reasons))

def has_key():
    """Any provider key set?"""
    return bool(_key("GEMINI_API_KEY") or _key("GROQ_API_KEY"))

UNANSWERABLE = ["weather", "driver name", "driver's name", "license plate", "passenger name", "traffic camera", "accident"]

# No-key demo is picky: every word has to match a rule it knows.
_STOP = set("a an and are at average avg by did do does each for from happened has have how i in is it many me much of on per show "
            "that the there this to total trip trips was were what when which who with taxi compare top most all across".split())
_KNOWN = set("borough boroughs longest revenue income money made day daily tip tips rate card payment payments rush hour hours "
             "weekend weekends weekday weekdays zone zones area areas neighborhood neighborhoods pickup fare fares type types".split())
CANNOT = ("No LLM key is set, and the demo rules do not cover this question. "
          "Add GEMINI_API_KEY or GROQ_API_KEY to answer it.")

BN_WORDS = {"বরো": "borough", "আয়": "revenue", "রাজস্ব": "revenue", "টিপ": "tip", "জোন": "zone",
            "এলাকা": "zone", "ঘণ্টা": "hour", "ভাড়া": "fare", "পেমেন্ট": "payment", "সপ্তাহান্ত": "weekend",
            "সবচেয়ে লম্বা": "longest", "দীর্ঘতম": "longest", "দৈনিক": "daily", "প্রতিদিন": "daily",
            "মোট ট্রিপ": "total trips", "কতগুলো ট্রিপ": "how many trips", "রাশ": "rush", "আবহাওয়া": "weather"}

def fallback_sql(question, memory=None):
    """No key? Fall back to simple rules (labelled as demo in the UI).
    Bangla words get mapped onto the same English rules."""
    q = question.lower()
    for bn, en in BN_WORDS.items():
        q = q.replace(bn, f" {en} ")
    q = re.sub(r"[^a-z ]", " ", q) if detect_language(question) == "bn" else q
    if any(w in q for w in UNANSWERABLE):
        return None, "The trip data has no information about that, so this cannot be answered from the dataset."
    if set(re.findall(r"[a-z]+", q)) - _STOP - _KNOWN:
        return None, CANNOT
    if q.strip().startswith(("show that", "by hour", "per hour")) and memory and len(q.split()) <= 6:
        return ("SELECT pickup_hour, count(*) AS trips, avg(duration_min) AS avg_duration_min "
                "FROM trips GROUP BY pickup_hour ORDER BY pickup_hour"), None
    if "longest" in q and "borough" in q:
        return ("SELECT pickup_borough, avg(duration_min) AS avg_duration_min, count(*) AS trips "
                "FROM trips GROUP BY pickup_borough ORDER BY avg_duration_min DESC"), None
    if "revenue" in q or "income" in q or "money" in q:
        if "day" in q or "daily" in q:
            return ("SELECT pickup_date, sum(total_amount) AS revenue, count(*) AS trips "
                    "FROM trips GROUP BY pickup_date ORDER BY pickup_date"), None
        return ("SELECT pickup_borough, sum(total_amount) AS revenue, count(*) AS trips "
                "FROM trips GROUP BY pickup_borough ORDER BY revenue DESC"), None
    if "tip" in q:
        return ("SELECT pickup_borough, avg(tip_amount/NULLIF(fare_amount,0)) AS tip_rate, avg(tip_amount) AS avg_tip, count(*) AS trips "
                "FROM trips WHERE payment_label='Credit card' GROUP BY pickup_borough ORDER BY tip_rate DESC"), None
    if "rush" in q:
        return ("SELECT pickup_hour, count(*) AS trips FROM trips "
                "WHERE weekday < 5 AND pickup_hour IN (7,8,16,17,18) GROUP BY pickup_hour ORDER BY pickup_hour"), None
    if "weekend" in q:
        return ("SELECT is_weekend, count(*) AS trips, avg(total_amount) AS avg_total, avg(duration_min) AS avg_duration_min "
                "FROM trips GROUP BY is_weekend ORDER BY is_weekend"), None
    if "payment" in q:
        return ("SELECT payment_label, count(*) AS trips, avg(total_amount) AS avg_total FROM trips "
                "GROUP BY payment_label ORDER BY trips DESC"), None
    if "zone" in q or "area" in q or "neighborhood" in q:
        return ("SELECT pickup_zone, count(*) AS trips, avg(total_amount) AS avg_total FROM trips "
                "GROUP BY pickup_zone ORDER BY trips DESC LIMIT 15"), None
    if "hour" in q:
        return ("SELECT pickup_hour, count(*) AS trips, avg(total_amount) AS avg_total FROM trips "
                "GROUP BY pickup_hour ORDER BY pickup_hour"), None
    if "fare" in q:
        return ("SELECT pickup_borough, avg(fare_amount) AS avg_fare, count(*) AS trips FROM trips "
                "GROUP BY pickup_borough ORDER BY avg_fare DESC"), None
    if "how many" in q or "total trips" in q or "count" in q:
        return "SELECT count(*) AS trips, sum(total_amount) AS revenue FROM trips", None
    return None, CANNOT

class Memory:
    """Remember the last 5 turns, just enough for follow-ups."""
    def __init__(self, max_turns=5):
        self.turns, self.max_turns = [], max_turns
    def add(self, question, sql, summary, answer=""):
        self.turns.append({"question": question, "sql": sql, "summary": summary, "answer": " ".join(str(answer).split())[:400]})
        self.turns = self.turns[-self.max_turns:]
    def reset(self): self.turns = []
    def context(self):
        return "\n".join(f"Q: {t['question']}\nSQL: {t['sql']}\nResult: {t['summary']}" + (f"\nAnswer: {t['answer']}" if t["answer"] else "") for t in self.turns)

def run_sql(con, sql, seconds=QUERY_SECONDS):
    """Run the checked SQL, kill it if it runs too long."""
    cur = con.cursor()
    timer = threading.Timer(seconds, cur.interrupt); timer.start()
    try:
        return cur.execute(sql).fetchdf()
    except Exception as e:
        if "interrupt" in f"{type(e).__name__} {e}".lower():
            raise TimeoutError(f"query stopped after {seconds} seconds; use a simpler query")
        raise
    finally:
        timer.cancel(); cur.close()

def _readable(df):
    """Table for the LLM: weekday names, and numbers already rounded, so the
    headline and the bullets cannot round the same value differently."""
    from viz.charts import day_names
    d = day_names(df)
    return d.round({c: 2 if d[c].abs().max() >= 0.1 else 4 for c in d.select_dtypes("float")})

def _explain(question, df, lang=None, only=None):
    lang = lang or detect_language(question)
    """Last step: turn the result into a readable answer + caption."""
    if len(df) == 0:
        return ("কোনো row পাওয়া যায়নি। আরেকটু বড় পরিসরে প্রশ্ন করুন।" if lang == "bn"
                else "The query returned no rows. Try a wider question."), "", ""
    note = ""
    if has_key():
        try:
            d, _ = _llm("Explain the query result in Markdown: one bold headline sentence, then 2-3 bullets on the main "
                        "comparison or pattern. Use only the numbers given and do not guess causes. Show at most 2 decimals. "
                        "If a number looks impossible (for example a very large cost per mile), say so instead of presenting it as fact. " + LANG_RULE[lang] + " "
                        'Output JSON {"answer": "...", "caption": "one sentence saying what a chart of this shows"}',
                        f"Question: {question}\nRows: {len(df)}\nResult:\n{_readable(df.head(40)).to_csv(index=False)}", only)
            if d.get("answer"): return d["answer"], d.get("caption", ""), ""
            note = "LLM explanation was empty; showing plain numbers."
        except LLMError as e:
            note = f"LLM explanation failed ({e}); showing plain numbers."
    first = ", ".join(f"{k} = {v:,.2f}" if isinstance(v, float) else f"{k} = {v}" for k, v in df.iloc[0].to_dict().items())
    if lang == "bn":
        return f"ফলাফলে {len(df)}টি row আছে। প্রথম row: {first}।", "", note
    return f"The result has {len(df)} row(s). First row: {first}.", "", note

def narrate(task, data_text, lang='en'):
    """Ask the LLM to comment on a table (presets, model results, anomalies)."""
    d, provider = _llm("You are a careful data analyst writing for a taxi operations manager. Use only the numbers given. "
                       "Never call a trip fraud; say unusual. State uncertainty when the data cannot show a cause. " + LANG_RULE.get(lang, LANG_RULE["en"]) + " "
                       'Output JSON {"answer": "Markdown with a short heading and 3-5 bullets"}',
                       f"Task: {task}\nData:\n{data_text}")
    if not d.get("answer"): raise LLMError("empty explanation")
    return d["answer"], provider

def explain_trips(trips, typical, lang="en"):
    """One request, one sentence for each unusual trip. Returns ({row number: text}, provider)."""
    d, provider = _llm("You explain unusual taxi trips to an operations manager. For every row write ONE short sentence, at most 25 words: "
                       "which values are unusual next to the typical trip, and what could be checked. Use only the numbers given. "
                       "Never call a trip fraud. " + LANG_RULE.get(lang, LANG_RULE["en"]) + ' Output JSON {"trips": {"1": "...", "2": "..."}} with every row number.',
                       f"Typical trip (median): {json.dumps(typical, default=str)}\nUnusual trips:\n{trips.to_csv()}")
    texts = d.get("trips")
    if not isinstance(texts, dict) or not texts: raise LLMError("empty explanation")
    return {int(k): str(v) for k, v in texts.items() if str(k).isdigit()}, provider

def ask(con, schema, question, memory=None, filters_text="", explain=True, only=None):
    """Whole flow in one call. Returns sql, df, answer, provider, timing etc.
    explain=False skips the written answer, for tests that only need the SQL."""
    t0 = time.time()
    lang = detect_language(question)
    out = {"question": question, "sql": None, "df": None, "answer": "", "caption": "", "note": "",
           "metric": None, "provider": NO_KEY, "seconds": 0, "retries": 0, "error": None, "language": lang}
    def done(**kw):
        out.update(kw); out["seconds"] = round(time.time() - t0, 2); return out
    prompt = system_prompt(schema)
    history = memory.context() if memory and memory.turns else ""
    user = ((f"Conversation so far:\n{history}\n\n" if history else "")
            + (f"Active dashboard filters, apply them in WHERE unless the question overrides them: {filters_text}\n" if filters_text else "")
            + f"Question: {question}")
    live = has_key()
    if live:
        # With a key, failures are shown as-is. No quietly swapping in a canned answer.
        try: d, out["provider"] = _llm(prompt, user, only)
        except LLMError as e:
            return done(provider="none", error=str(e), answer=f"The LLM could not answer: {e}. Please try again.")
        sql, unanswerable, out["metric"] = d.get("sql"), d.get("unanswerable"), d.get("main_metric")
    else:
        sql, unanswerable = fallback_sql(question, memory.turns if memory else None)
    if unanswerable: return done(answer=str(unanswerable))
    for attempt in range(2):
        try:
            sql = validate_sql(sql); df = run_sql(con, sql); break
        except Exception as e:
            error = str(e)
        if attempt == 1 or not live:
            return done(sql=sql, error=error, answer=f"Query failed after {out['retries']} retry: {error}")
        out["retries"] = 1
        try:
            d, out["provider"] = _llm(prompt, user + f"\nYour SQL failed: {sql}\nError: {error}\nReturn corrected JSON.", only)
            sql, out["metric"] = d.get("sql"), d.get("main_metric")
        except LLMError as e:
            return done(sql=sql, error=f"{error}; retry failed: {e}", answer=f"Query failed: {error}. The retry also failed: {e}.")
    answer, caption, note = _explain(question, df, lang, only) if explain else ("", "", "")
    if memory is not None:
        memory.add(question, sql, f"{len(df)} rows; first rows {df.head(3).to_dict('records')}", answer)
    return done(sql=sql, df=df, answer=answer, caption=caption, note=note)

PRESET_TASKS = {
    "Dataset Overview": "Summarise the size, money, trip length and busiest and quietest pickup zones.",
    "Weekday vs Weekend": "Compare weekday and weekend trips. Tips are card tips only.",
    "Anomaly Report": "Point out the most unusual trips and say which number makes each one unusual."}

def preset_insights(con, where="TRUE", params=()):
    """Preset tables come from SQL + filters. LLM only writes the words."""
    run = lambda sql: con.cursor().execute(sql.replace("{W}", where), list(params)).fetchdf()
    zones = "SELECT pickup_zone AS item, count(*) AS trips, avg(total_amount) AS avg_total, avg(duration_min) AS avg_duration_min FROM trips WHERE {W} GROUP BY 1"
    return {
        "Dataset Overview": pd.concat([
            run("""SELECT 'All trips' AS item, count(*) AS trips, avg(total_amount) AS avg_total,
                avg(duration_min) AS avg_duration_min FROM trips WHERE {W}"""),
            run(zones + " ORDER BY trips DESC LIMIT 5"), run(zones + " HAVING count(*) >= 30 ORDER BY trips LIMIT 5")], ignore_index=True),
        "Weekday vs Weekend": run("""SELECT CASE WHEN is_weekend THEN 'Weekend' ELSE 'Weekday' END AS day_type,
            count(*) AS trips, count(*) / count(DISTINCT pickup_date) AS trips_per_day, avg(total_amount) AS avg_total,
            avg(duration_min) AS avg_duration_min, avg(tip_amount) FILTER (WHERE payment_label='Credit card') AS avg_card_tip
            FROM trips WHERE {W} GROUP BY 1 ORDER BY 1"""),
        "Anomaly Report": run("""SELECT pickup_zone, dropoff_zone, duration_min, trip_distance, total_amount, speed_mph
            FROM trips WHERE ({W}) AND (speed_mph > 60 OR total_amount > 300) ORDER BY total_amount DESC LIMIT 20""")}

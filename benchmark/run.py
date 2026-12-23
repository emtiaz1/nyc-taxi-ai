"""Benchmark: 10 questions and 20 informal phrasings, about 40 LLM requests.
The last 10 phrasings (new = true) were written after the prompt rules and are scored apart.
questions.json holds 15; run(ids=None) asks them all.
An answer is correct when its result matches the checked gold SQL."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from data_layer.core import ensure_data, connect, schema_dict
from llm.pipeline import ask, has_key, Memory, PROVIDERS

def _match(gold, got):
    if gold is None: return got is None
    if got is None or len(gold) != len(got): return False
    # Every gold column must appear in the answer, whatever its name or position; extra columns are fine.
    # Rows are compared in sorted order, so a different ORDER BY is not marked wrong.
    keys = [c for c in gold if gold[c].dtype.kind not in "fiu"]
    def tidy(df, cols): return df.sort_values(cols, key=lambda s: s.astype(str)) if cols else df
    for combo in ([k for k in got if _same(gold[keys[0]], got[k])] if keys else [None]):
        g, a = tidy(gold, keys[:1]), tidy(got, [combo] if combo else [])
        nums = [c for c in a if a[c].dtype.kind in "fiu"]
        if all(any(np.allclose(g[c].astype(float), a[n].astype(float), rtol=0.01, equal_nan=True) for n in nums)
               for c in gold if c not in keys): return True
    return False

def _same(x, y):
    """Same set of labels, compared as text (True/'True', dates as YYYY-MM-DD)."""
    text = lambda s: sorted(str(v)[:10] if "-" in str(v)[:10] and str(v)[:4].isdigit() else str(v) for v in s)
    return text(x) == text(y)

def _follow_up_memory(con):
    """One real earlier turn, so 'show that by hour' has a clear meaning."""
    sql = "SELECT count(*) AS trips FROM trips"
    mem = Memory(); mem.add("How many trips were there in total?", sql, str(con.execute(sql).fetchdf().to_dict("records")))
    return mem

# Simple, filtered, time, ranking, follow-up, unanswerable and Bangla.
REPORT_IDS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12)

class RateLimited(RuntimeError):
    """The model could not be reached (limit, key, network). No answer is not a
    wrong answer, so stop instead of scoring it."""

def _ask(*args, wait=60, tries=3, progress=print, **kw):
    """ask(), but wait and try again when the model could not be reached."""
    for i in range(tries):
        r = ask(*args, **kw)
        trouble = f"{r['error']} {r['note']}"
        if "key" in trouble and "no G" in trouble: raise RateLimited(f"This model has no API key set ({r['error']}).")
        if not any(t in trouble for t in ("HTTP 4", "HTTP 5", "timed out", "ConnectionError")): return r
        if i < tries - 1:
            progress(f"No reply from the model, waiting {wait} s ({i + 1} of {tries - 1})"); time.sleep(wait)
    raise RateLimited(f"The model did not reply, probably its free limit is used up. Nothing was scored. Try later or pick another model. ({trouble.strip()})")

def run(con=None, pause=0, progress=print, only="Gemini", ids=REPORT_IDS, saved=None):
    """pause = seconds between questions, for free-tier rate limits.
    saved = dict that keeps every answer, so a stopped run can go on. Wrong answers stay too.
    only = the one provider to test, so the score belongs to one model."""
    if con is None:
        trip, zone, _ = ensure_data(); con = connect(trip, zone)
    schema = schema_dict(con)
    qs = json.load(open(os.path.join(os.path.dirname(__file__), "questions.json"), encoding="utf-8"))
    if ids: qs = [q for q in qs if q["id"] in ids]
    results = []
    for i, q in enumerate(qs):
        if saved is not None and q["id"] in saved: results.append(saved[q["id"]]); continue
        if i and pause: time.sleep(pause)
        # Every question starts clean; only the follow-up gets an earlier turn.
        mem = _follow_up_memory(con) if q["type"] == "follow-up" else Memory()
        t0 = time.time(); r = _ask(con, schema, q["question"], mem, progress=progress, only=only)
        gold = con.execute(q["gold_sql"]).fetchdf() if q["gold_sql"] else None
        ok = _match(gold, r["df"]) if q["gold_sql"] else (r["df"] is None and r["error"] is None)
        results.append({"id": q["id"], "type": q["type"], "question": q["question"],
            "correct": bool(ok), "provider": r["provider"], "retries": r["retries"],
            "seconds": round(time.time()-t0,2), "sql": r["sql"],
            "answer": r["answer"], "error": r["error"],
            "format_ok": bool(r["answer"]) and r["error"] is None and not r["note"],
            "completeness_1_to_5": None})   # a team member reads the answer and fills this in
        if saved is not None: saved[q["id"]] = results[-1]
        progress(f"Benchmark {i + 1}/{len(qs)} {'OK' if ok else 'WRONG'}: {q['question']}")
    acc = sum(x["correct"] for x in results)/len(results)
    llm_run = all(x["provider"] in PROVIDERS for x in results)
    if not llm_run: print("NOT AN LLM BENCHMARK: at least one answer did not come from an LLM. Do not report it as LLM accuracy.")
    out = {"llm_benchmark": llm_run, "tested_provider": only, "accuracy": acc, "n": len(results), "results": results}
    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "results", "results.json"), "w"), indent=1)
    print(f"Accuracy {acc:.0%} ({sum(x['correct'] for x in results)}/{len(results)})")
    return out
def run_phrasings(con=None, pause=0, progress=print, only="Gemini", saved=None):
    """Task B1: does the LLM map informal wording to the right columns? Needs an LLM key."""
    if not has_key(): print("Phrasing test skipped: no LLM key."); return None
    if con is None:
        trip, zone, _ = ensure_data(); con = connect(trip, zone)
    here, schema, rows = os.path.dirname(os.path.abspath(__file__)), schema_dict(con), []
    for i, p in enumerate(json.load(open(os.path.join(here, "phrasings.json"), encoding="utf-8"))):
        if saved is not None and p["question"] in saved: rows.append(saved[p["question"]]); continue
        if i and pause: time.sleep(pause)
        r = _ask(con, schema, p["question"], progress=progress, explain=False, only=only); sql = (r["sql"] or "").lower()
        missing = [c for c in p["must_use"] if not any(x in sql for x in c.split("|"))]
        rows.append({**p, "ok": not missing and r["error"] is None, "missing": missing, "sql": r["sql"], "provider": r["provider"],
                     "reason": None if r["sql"] else r["answer"]})
        if saved is not None: saved[p["question"]] = rows[-1]
        progress(f"Phrasing {i+1} {'OK' if rows[-1]['ok'] else 'MISSING ' + str(missing)}: {p['question']}")
    json.dump(rows, open(os.path.join(here, "results", "phrasings.json"), "w"), indent=1)
    print(f"Columns identified: {sum(x['ok'] for x in rows)}/{len(rows)}")
    return rows

if __name__ == "__main__":
    run(pause=8); run_phrasings(pause=5)

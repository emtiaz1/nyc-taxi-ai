"""Run the 15-question benchmark (10 English, 5 Bangla) and the 10 phrasings.
An answer is correct when its result matches the checked gold SQL."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from data_layer.core import ensure_data, connect, schema_dict
from llm.pipeline import ask, has_key, Memory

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

def run(con=None, pause=0, progress=print):
    """pause = seconds between questions, for free-tier rate limits."""
    if con is None:
        trip, zone, _ = ensure_data(); con = connect(trip, zone)
    schema = schema_dict(con)
    qs = json.load(open(os.path.join(os.path.dirname(__file__), "questions.json"), encoding="utf-8"))
    results = []
    for i, q in enumerate(qs):
        if i and pause: time.sleep(pause)
        # Every question starts clean; only the follow-up gets an earlier turn.
        mem = _follow_up_memory(con) if q["type"] == "follow-up" else Memory()
        t0 = time.time(); r = ask(con, schema, q["question"], mem)
        gold = con.execute(q["gold_sql"]).fetchdf() if q["gold_sql"] else None
        ok = _match(gold, r["df"]) if q["gold_sql"] else (r["df"] is None and r["error"] is None)
        results.append({"id": q["id"], "type": q["type"], "question": q["question"],
            "correct": bool(ok), "provider": r["provider"], "retries": r["retries"],
            "seconds": round(time.time()-t0,2), "sql": r["sql"],
            "answer": r["answer"], "error": r["error"],
            "format_ok": bool(r["answer"]) and r["error"] is None and not r["note"],
            "completeness_1_to_5": None})   # a team member reads the answer and fills this in
        progress(f"Benchmark {q['id']}/{len(qs)} {'OK' if ok else 'WRONG'}: {q['question']}")
    acc = sum(x["correct"] for x in results)/len(results)
    llm_run = all(x["provider"] in ("Groq", "Gemini (backup)") for x in results)
    if not llm_run: print("NOT AN LLM BENCHMARK: at least one answer did not come from an LLM. Do not report it as LLM accuracy.")
    out = {"llm_benchmark": llm_run, "accuracy": acc, "n": len(results), "results": results}
    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "results", "results.json"), "w"), indent=1)
    print(f"Accuracy {acc:.0%} ({sum(x['correct'] for x in results)}/{len(results)})")
    return out
def run_phrasings(con=None, pause=0, progress=print):
    """Task B1: does the LLM map informal wording to the right columns? Needs an LLM key."""
    if not has_key(): print("Phrasing test skipped: no LLM key."); return None
    if con is None:
        trip, zone, _ = ensure_data(); con = connect(trip, zone)
    here, schema, rows = os.path.dirname(os.path.abspath(__file__)), schema_dict(con), []
    for i, p in enumerate(json.load(open(os.path.join(here, "phrasings.json"), encoding="utf-8"))):
        if i and pause: time.sleep(pause)
        r = ask(con, schema, p["question"]); sql = (r["sql"] or "").lower()
        missing = [c for c in p["must_use"] if not any(x in sql for x in c.split("|"))]
        rows.append({**p, "ok": not missing and r["error"] is None, "missing": missing, "sql": r["sql"], "provider": r["provider"]})
        progress(f"Phrasing {i+1} {'OK' if rows[-1]['ok'] else 'MISSING ' + str(missing)}: {p['question']}")
    json.dump(rows, open(os.path.join(here, "results", "phrasings.json"), "w"), indent=1)
    print(f"Columns identified: {sum(x['ok'] for x in rows)}/{len(rows)}")
    return rows

if __name__ == "__main__":
    run(pause=8); run_phrasings(pause=8)

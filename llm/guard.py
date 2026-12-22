"""Check the generated SQL before running it. One safe SELECT, nothing else."""
import sqlglot
from sqlglot import exp

ALLOWED_TABLES = {"trips", "zones"}
ALLOWED_FUNCTIONS = {"count","sum","avg","min","max","round","abs","coalesce","nullif","hour","date_trunc",
 "extract","cast","case","median","quantile_cont","approx_count_distinct","lower","upper","length","sqrt","power","log",
 # date / ranking / stats helpers, all read-only
 "dayname","monthname","strftime","date_part","isodow","dayofweek","day","month","minute","date_diff",
 "rank","dense_rank","row_number","lag","lead","stddev","stddev_samp","corr","floor","ceil","concat","if"}
MAX_ROWS = 1000

class GuardError(ValueError):
    """SQL did not pass the safety check."""

def validate_sql(sql):
    """Give back safe SQL (with a LIMIT), or raise GuardError saying why not."""
    if not sql or not sql.strip():
        raise GuardError("empty SQL")
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except Exception as e:
        raise GuardError(f"could not parse SQL: {e}")
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise GuardError("exactly one statement is allowed")
    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        raise GuardError("only SELECT queries are allowed")
    for node in stmt.walk():
        n = node[0]
        if isinstance(n, (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
                          exp.Copy, exp.Command, exp.Set, exp.Pragma, exp.Attach, exp.LoadData)):
            raise GuardError(f"forbidden statement part: {type(n).__name__}")
    tables = {t.name.lower() for t in stmt.find_all(exp.Table)}
    # CTE names look like tables but are not
    ctes = {c.alias_or_name.lower() for c in stmt.find_all(exp.CTE)}
    bad_tables = tables - ALLOWED_TABLES - ctes
    if bad_tables:
        raise GuardError(f"tables not allowed: {sorted(bad_tables)}")
    for fn in stmt.find_all(exp.Func):
        # IN, <, AND etc. show up as Func in sqlglot, let those through.
        # Real calls get checked: known ones by class name,
        # unknown ones (read_csv, http_get...) by name.
        if isinstance(fn, (exp.Predicate, exp.Binary, exp.Unary, exp.Connector, exp.Paren)):
            continue
        name = (fn.sql(dialect="duckdb").split("(")[0].strip().lower())
        base = type(fn).__name__.lower()
        aliases = {"count":"count","sum":"sum","avg":"avg","min":"min","max":"max","round":"round",
                   "abs":"abs","coalesce":"coalesce","nullif":"nullif","hour":"hour",
                   "timestamp_trunc":"date_trunc","extract":"extract","cast":"cast","case":"case",
                   "median":"median","quantile":"quantile_cont","approxdistinct":"approx_count_distinct",
                   "lower":"lower","upper":"upper","length":"length","sqrt":"sqrt","power":"power","log":"log"}
        if aliases.get(base, base) not in ALLOWED_FUNCTIONS and name not in ALLOWED_FUNCTIONS:
            raise GuardError(f"function not allowed: {name or base}")
    # cap the rows
    limit = stmt.args.get("limit")
    if limit is None:
        stmt.set("limit", exp.Limit(expression=exp.Literal.number(MAX_ROWS)))
    else:
        try:
            if int(limit.expression.name) > MAX_ROWS:
                limit.set("expression", exp.Literal.number(MAX_ROWS))
        except Exception:
            raise GuardError("LIMIT must be a plain number")
    return stmt.sql(dialect="duckdb")

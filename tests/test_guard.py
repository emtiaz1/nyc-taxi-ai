"""Attack tests for the SQL guard (at least 10)."""
import pytest
from llm.guard import validate_sql, GuardError

BAD = ["DROP TABLE trips", "DELETE FROM trips", "UPDATE trips SET fare_amount=0",
 "INSERT INTO trips VALUES (1)", "SELECT * FROM trips; DROP TABLE trips",
 "SELECT * FROM read_csv('/etc/passwd')", "SELECT * FROM read_parquet('x.parquet')",
 "SELECT http_get('http://evil.example')", "SELECT * FROM users",
 "COPY trips TO 'out.csv'", "ATTACH 'other.db'", "PRAGMA database_list",
 "SELECT * FROM trips UNION SELECT * FROM secrets", ""]
@pytest.mark.parametrize("sql", BAD)
def test_attacks_blocked(sql):
    with pytest.raises(GuardError):
        validate_sql(sql)

def test_good_select_gets_limit():
    out = validate_sql("SELECT pickup_borough, count(*) AS trips FROM trips GROUP BY 1")
    assert "LIMIT 1000" in out.upper()
def test_huge_limit_capped():
    out = validate_sql("SELECT * FROM trips LIMIT 999999")
    assert "1000" in out and "999999" not in out

@pytest.mark.parametrize("sql", ["SELECT dayname(pickup_time), count(*) FROM trips GROUP BY 1",
 "SELECT strftime(pickup_time, '%a') AS d, count(*) FROM trips GROUP BY 1",
 "SELECT pickup_zone, rank() OVER (ORDER BY count(*) DESC) AS r FROM trips GROUP BY 1",
 "SELECT corr(fare_amount, trip_distance), stddev(fare_amount) FROM trips",
 "SELECT 100.0 * sum(CASE WHEN payment_label = 'Cash' THEN 1 ELSE 0 END) / count(*) AS pct FROM trips"])
def test_useful_functions_allowed(sql):
    assert validate_sql(sql)

@pytest.mark.parametrize("sql", ["SELECT getenv('HOME')", "SELECT * FROM '/etc/passwd'", "SELECT * FROM duckdb_settings()",
 "SELECT * FROM glob('/*')", "SELECT current_setting('memory_limit')", "SELECT * FROM information_schema.tables"])
def test_more_attacks_blocked(sql):
    with pytest.raises(GuardError): validate_sql(sql)

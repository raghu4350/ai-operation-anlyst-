# Regional KPI summary via DuckDB — runs SQL directly against the CSV
# without loading into pandas first. Lightweight, no server required.

from pathlib import Path
import duckdb

DEFAULT_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "synthetic_tickets.csv"


def regional_summary(csv_path=None):
    """Return a DataFrame of breach rate and aging KPIs grouped by region."""
    target_path = Path(csv_path) if csv_path is not None else DEFAULT_CSV_PATH
    con = duckdb.connect()  # in-process database, no external server
    return con.execute(
        """
        SELECT
            region,
            COUNT(*) AS total_tickets,
            SUM(sla_breach) AS breaches,
            ROUND(100.0 * SUM(sla_breach) / COUNT(*), 2) AS breach_rate_pct,
            ROUND(AVG(aging_days), 2) AS avg_aging_days
        FROM read_csv_auto(?)
        GROUP BY region
        ORDER BY breach_rate_pct DESC
        """,
        [target_path.as_posix()],
    ).fetchdf()


if __name__ == "__main__":
    print(regional_summary().to_string(index=False))

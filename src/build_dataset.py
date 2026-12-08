from pathlib import Path
import duckdb

SQL_PATH = Path("sql/build_features.sql")
OUTPUT_PATH = Path("data/processed/orders_features.parquet")


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    query = SQL_PATH.read_text(encoding="utf-8")

    con = duckdb.connect(database=":memory:")
    con.execute(f"COPY ({query.rstrip(';')}) TO '{OUTPUT_PATH.as_posix()}' (FORMAT PARQUET);")

    summary = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_orders,
            ROUND(AVG(is_delayed) * 100, 2) AS delay_rate_pct,
            MIN(purchase_ts) AS min_date,
            MAX(purchase_ts) AS max_date
        FROM read_parquet('{OUTPUT_PATH.as_posix()}')
        """
    ).fetchone()
    con.close()

    print(f"Saved dataset to {OUTPUT_PATH}")
    print(
        f"Rows: {summary[0]:,} | Delay Rate: {summary[1]}% | "
        f"Range: {summary[2]} to {summary[3]}"
    )


if __name__ == "__main__":
    main()
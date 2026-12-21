"""Build the local DuckDB database from the theLook eCommerce CSV export.

    uv run python -m ecommerce_assistant.setup_db           # build the database
    uv run python -m ecommerce_assistant.setup_db parquet   # export Parquet for the evaluator

Reads the CSV files in config.CSV_DIR (ECOM_CSV_DIR) and writes config.DB_PATH
(ECOM_DB_PATH). Only the tables the tools use are loaded: `users` (contact
details) and `events` are left out. Re-run it to rebuild from scratch.
"""

import json
import sys
from datetime import datetime, timezone

import duckdb

from ecommerce_assistant import config

TS = "TIMESTAMPTZ"

# Column types for each table. The CSVs are read as text and cast explicitly,
# so the schema doesn't depend on type guessing.
SCHEMAS = {
    "orders": {
        "order_id": "BIGINT", "user_id": "BIGINT", "status": "VARCHAR", "gender": "VARCHAR",
        "created_at": TS, "returned_at": TS, "shipped_at": TS, "delivered_at": TS, "num_of_item": "BIGINT",
    },
    "order_items": {
        "id": "BIGINT", "order_id": "BIGINT", "user_id": "BIGINT", "product_id": "BIGINT",
        "inventory_item_id": "BIGINT", "status": "VARCHAR", "created_at": TS, "shipped_at": TS,
        "delivered_at": TS, "returned_at": TS, "sale_price": "DOUBLE",
    },
    "products": {
        "id": "BIGINT", "cost": "DOUBLE", "category": "VARCHAR", "name": "VARCHAR", "brand": "VARCHAR",
        "retail_price": "DOUBLE", "department": "VARCHAR", "sku": "VARCHAR", "distribution_center_id": "BIGINT",
    },
    "inventory_items": {
        "id": "BIGINT", "product_id": "BIGINT", "created_at": TS, "sold_at": TS, "cost": "DOUBLE",
        "product_category": "VARCHAR", "product_name": "VARCHAR", "product_brand": "VARCHAR",
        "product_retail_price": "DOUBLE", "product_department": "VARCHAR", "product_sku": "VARCHAR",
        "product_distribution_center_id": "BIGINT",
    },
    "distribution_centers": {"id": "BIGINT", "name": "VARCHAR", "latitude": "DOUBLE", "longitude": "DOUBLE"},
}


def _column(name: str, kind: str) -> str:
    # The export writes timestamps like "2023-04-05 14:47:00 UTC" (sometimes with fractional seconds)
    if kind == TS:
        return f"CAST(REPLACE({name}, ' UTC', '+00') AS {TS}) AS {name}"
    return f"CAST({name} AS {kind}) AS {name}"


def build() -> None:
    missing = [t for t in SCHEMAS if not (config.CSV_DIR / t).exists()]
    if missing:
        sys.exit(f"Missing CSV files in {config.CSV_DIR}: {', '.join(missing)}. Set ECOM_CSV_DIR to the export folder.")

    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.DB_PATH.with_suffix(".duckdb.tmp")
    tmp.unlink(missing_ok=True)

    conn = duckdb.connect(str(tmp))
    conn.execute("SET TimeZone = 'UTC'")
    counts = {}
    for table, columns in SCHEMAS.items():
        print(f"Loading {table}...", end=" ", flush=True)
        path = str(config.CSV_DIR / table).replace("'", "''")
        select = ", ".join(_column(name, kind) for name, kind in columns.items())
        conn.execute(
            f"CREATE TABLE {table} AS SELECT {select} "
            f"FROM read_csv('{path}', header = true, all_varchar = true)"
        )
        counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"{counts[table]:,} rows")

    conn.execute("CREATE TABLE db_info (built_at VARCHAR, source VARCHAR, row_counts VARCHAR)")
    conn.execute(
        "INSERT INTO db_info VALUES (?, ?, ?)",
        [datetime.now(timezone.utc).isoformat(timespec="seconds"), config.CSV_DIR.name, json.dumps(counts)],
    )
    conn.close()
    tmp.replace(config.DB_PATH)  # only replace the old database once the new one is complete
    print(f"\nDatabase ready at {config.DB_PATH}")


def export_parquet() -> None:
    """Write each table to config.PARQUET_DIR as Parquet, plus manifest.json.

    These are the files published to the Hugging Face bucket that the LangSmith
    evaluator reads, so the agent and the evaluator see the same data.
    """
    if not config.DB_PATH.exists():
        sys.exit(f"No database at {config.DB_PATH}. Build it first: uv run python -m ecommerce_assistant.setup_db")
    out = config.PARQUET_DIR
    out.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(config.DB_PATH), read_only=True)
    conn.execute("SET TimeZone = 'UTC'")
    built_at = conn.execute("SELECT built_at FROM db_info").fetchone()[0]
    counts = {}
    for table in SCHEMAS:
        path = str(out / f"{table}.parquet").replace("'", "''")
        conn.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
        counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"{table}.parquet: {counts[table]:,} rows")
    conn.close()
    manifest = {"built_at": built_at, "source": "theLook eCommerce CSV export", "row_counts": counts}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nParquet files ready in {out}")


if __name__ == "__main__":
    if sys.argv[1:] == ["parquet"]:
        export_parquet()
    elif sys.argv[1:]:
        sys.exit("Usage: python -m ecommerce_assistant.setup_db [parquet]")
    else:
        build()

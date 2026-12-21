"""Read-only access to the theLook eCommerce data in a local DuckDB database.

Build the database once from the CSV export (config.CSV_DIR):

    uv run python -m ecommerce_assistant.setup_db

Tables the tools use:
- orders(order_id, user_id, status, gender, created_at, returned_at, shipped_at,
  delivered_at, num_of_item)
- order_items(id, order_id, user_id, product_id, inventory_item_id, status,
  created_at, shipped_at, delivered_at, returned_at, sale_price)
- products(id, cost, category, name, brand, retail_price, department, sku,
  distribution_center_id)
- inventory_items(id, product_id, created_at, sold_at, cost, product_category,
  product_name, product_brand, product_retail_price, product_department,
  product_sku, product_distribution_center_id)
- distribution_centers(id, name, latitude, longitude)
The export also has users (contact details) and events, which no tool reads, so
they aren't loaded.
"""

import json
import logging
from datetime import date, datetime
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import duckdb

from ecommerce_assistant import config

logger = logging.getLogger(__name__)

UNAVAILABLE = "The store database is unavailable right now. Please try again."


class QueryError(RuntimeError):
    """A database call failed. The message is safe to show the model."""


def query(sql: str, **params) -> list[dict]:
    """Run a parameterized query and return rows as plain dicts.

    Reference values as $name in the SQL and pass them as keyword arguments.
    Never format values into the SQL string.
    """
    try:
        conn = connect(str(config.DB_PATH))
    except FileNotFoundError as e:
        logger.error(
            "No database at %s. Build it with `uv run python -m ecommerce_assistant.setup_db`.", config.DB_PATH
        )
        raise QueryError(UNAVAILABLE) from e
    try:
        # A cursor per query: the agent can run tools in parallel threads
        result = conn.cursor().execute(sql, params)
        columns = [col[0] for col in result.description]
        return [{col: _plain(value) for col, value in zip(columns, row)} for row in result.fetchall()]
    except duckdb.Error as e:
        logger.exception("Database query failed")
        raise QueryError(UNAVAILABLE) from e


@lru_cache(maxsize=4)
def connect(db_path: str) -> duckdb.DuckDBPyConnection:
    """One shared read-only connection per database file."""
    if not Path(db_path).exists():
        raise FileNotFoundError(db_path)
    conn = duckdb.connect(db_path, read_only=True)
    # Timestamps are stored in UTC. GLOBAL so the per-query cursors get it too.
    conn.execute("SET GLOBAL TimeZone = 'UTC'")
    return conn


def db_info() -> dict | None:
    """When the database was built, from which export, and row counts. None if it isn't built yet."""
    if not config.DB_PATH.exists():
        return None
    row = connect(str(config.DB_PATH)).cursor().execute("SELECT built_at, source, row_counts FROM db_info").fetchone()
    return {"built_at": row[0], "source": row[1], "row_counts": json.loads(row[2])}


def _plain(value):
    """Turn database values into JSON-friendly ones for the model."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value

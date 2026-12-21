"""Tools the eCommerce Assistant can call. Each one reads the local DuckDB database (see db.py).

get_sales_stats is the exception to "one customer only": it returns store-wide
totals per category, brand or department, never individual customers or orders.

All tools are read-only. Tools that touch orders always filter by the customer
from the run's context, never by an id the model passes in, so one customer
can't see another customer's orders. Their results include that user_id, so
the trace records which customer the run was for (the evaluator reads it).
"""

import functools
from dataclasses import dataclass

from langchain.tools import ToolRuntime, tool

from ecommerce_assistant import config
from ecommerce_assistant.db import QueryError, query

ORDER_STATUSES = ["Processing", "Shipped", "Complete", "Returned", "Cancelled"]
MAX_RESULTS = 25


@dataclass
class Context:
    """Passed in with each run: agent.invoke(..., context=Context(user_id=12345))."""

    user_id: int = config.USER_ID


def _user_id(runtime: ToolRuntime[Context]) -> int:
    """The customer for this run, or the default customer if no context was passed."""
    return runtime.context.user_id if runtime.context else config.USER_ID


def _return_errors(func):
    """Turn a database failure into an error the model can read and explain."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except QueryError as e:
            return {"error": str(e)}

    return wrapper


def _drop_empty(row: dict) -> dict:
    """Leave out NULL columns, e.g. delivered_at on an order that hasn't arrived."""
    return {k: v for k, v in row.items() if v is not None}


@tool
@_return_errors
def get_orders(runtime: ToolRuntime[Context], status: str | None = None, limit: int = 10) -> list[dict] | dict:
    """List the customer's orders, newest first.

    Args:
        status: Optional filter: Processing, Shipped, Complete, Returned or Cancelled.
        limit: How many orders to return (1-25).
    """
    sql = """
        SELECT order_id, user_id, status, num_of_item, created_at, shipped_at, delivered_at, returned_at
        FROM orders
        WHERE user_id = $user_id
    """
    params: dict = {"user_id": _user_id(runtime), "limit": max(1, min(limit, MAX_RESULTS))}
    if status:
        match = next((s for s in ORDER_STATUSES if s.lower() == status.strip().lower()), None)
        if match is None:
            return {"error": f"Unknown status {status!r}. Use one of: {', '.join(ORDER_STATUSES)}"}
        sql += " AND status = $status"
        params["status"] = match
    sql += " ORDER BY created_at DESC, order_id DESC LIMIT $limit"  # order_id breaks ties
    return [_drop_empty(row) for row in query(sql, **params)]


@tool
@_return_errors
def get_order_details(runtime: ToolRuntime[Context], order_id: int) -> dict:
    """Get one of the customer's orders with every item in it, its price, and its shipping status.

    Args:
        order_id: The order id, e.g. 100439.
    """
    user_id = _user_id(runtime)
    orders = query(
        """
        SELECT order_id, user_id, status, num_of_item, created_at, shipped_at, delivered_at, returned_at
        FROM orders
        WHERE order_id = $order_id AND user_id = $user_id
        """,
        order_id=order_id,
        user_id=user_id,
    )
    # Same message whether the order doesn't exist or belongs to someone else,
    # so the reply doesn't reveal other customers' order ids.
    if not orders:
        return {"error": f"No order with id {order_id}"}

    items = query(
        """
        SELECT oi.id AS order_item_id, oi.product_id, p.name, p.brand, p.category,
               oi.status, ROUND(oi.sale_price, 2) AS sale_price,
               oi.shipped_at, oi.delivered_at, oi.returned_at
        FROM order_items AS oi
        JOIN products AS p ON p.id = oi.product_id
        WHERE oi.order_id = $order_id AND oi.user_id = $user_id
        ORDER BY oi.id
        """,
        order_id=order_id,
        user_id=user_id,
    )
    order = _drop_empty(orders[0])
    order["items"] = [_drop_empty(item) for item in items]
    order["total_price"] = round(sum(item["sale_price"] for item in items), 2)
    return order


@tool
@_return_errors
def search_products(
    query_text: str,
    department: str | None = None,
    category: str | None = None,
    max_price: float | None = None,
    limit: int = 10,
) -> list[dict] | dict:
    """Search the catalog by words in the product name or brand, cheapest first.

    Args:
        query_text: Words to look for, e.g. "denim jacket" or "levi's". Every word must match.
        department: Optional "Men" or "Women".
        category: Optional category, e.g. "Jeans", "Swim", "Accessories", "Outerwear & Coats".
        max_price: Optional ceiling on the retail price in USD.
        limit: How many products to return (1-25).
    """
    words = query_text.lower().split()
    if not words:
        return {"error": "query_text must contain at least one word"}

    conditions, params = [], {"limit": max(1, min(limit, MAX_RESULTS))}
    for i, word in enumerate(words):
        conditions.append(f"(LOWER(name) LIKE $word{i} ESCAPE '\\' OR LOWER(brand) LIKE $word{i} ESCAPE '\\')")
        params[f"word{i}"] = f"%{_escape_like(word)}%"
    if department:
        conditions.append("LOWER(department) = $department")
        params["department"] = department.strip().lower()
    if category:
        conditions.append("LOWER(category) = $category")
        params["category"] = category.strip().lower()
    if max_price is not None:
        conditions.append("retail_price <= $max_price")
        params["max_price"] = float(max_price)

    sql = f"""
        SELECT id AS product_id, name, brand, category, department,
               ROUND(retail_price, 2) AS retail_price
        FROM products
        WHERE {" AND ".join(conditions)}
        ORDER BY retail_price, id  -- id breaks price ties, so results are stable
        LIMIT $limit
    """
    return query(sql, **params)


@tool
@_return_errors
def check_stock(product_id: int) -> dict:
    """Check how many units of a product are in stock, and at which distribution centers.

    Args:
        product_id: The product id from search_products or get_order_details.
    """
    products = query("SELECT name FROM products WHERE id = $product_id", product_id=product_id)
    if not products:
        return {"error": f"No product with id {product_id}"}

    # An inventory item is in stock until it's sold (sold_at is set).
    centers = query(
        """
        SELECT dc.name AS distribution_center, COUNT(*) AS units
        FROM inventory_items AS ii
        JOIN distribution_centers AS dc ON dc.id = ii.product_distribution_center_id
        WHERE ii.product_id = $product_id AND ii.sold_at IS NULL
        GROUP BY dc.name
        ORDER BY units DESC, dc.name
        """,
        product_id=product_id,
    )
    total = sum(center["units"] for center in centers)
    return {
        "product_id": product_id,
        "name": products[0]["name"],
        "in_stock": total > 0,
        "units_in_stock": total,
        "by_distribution_center": centers,
    }


# Store-wide metrics: (SQL expression, FROM/WHERE, what it means, money?).
# Same definitions as evaluators/data_check.py; tests/test_sales_stats.py keeps them in step.
_SOLD = (
    "FROM order_items AS oi JOIN products AS p ON p.id = oi.product_id "
    "JOIN inventory_items AS ii ON ii.id = oi.inventory_item_id "
    "WHERE oi.status NOT IN ('Cancelled', 'Returned')"
)
_ITEMS = "FROM order_items AS oi JOIN products AS p ON p.id = oi.product_id WHERE TRUE"
SALES_METRICS = {
    "profit": ("SUM(oi.sale_price - ii.cost)", _SOLD,
               "sale price minus cost, excluding cancelled and returned items (USD)", True),
    "revenue": ("SUM(oi.sale_price)", _SOLD,
                "sale price, excluding cancelled and returned items (USD)", True),
    "items_sold": ("COUNT(*)", _ITEMS, "items ordered, including ones later cancelled or returned", False),
    "returns": ("COUNT(*)", _ITEMS + " AND oi.status = 'Returned'", "items returned", False),
    "cancellations": ("COUNT(*)", _ITEMS + " AND oi.status = 'Cancelled'", "items cancelled", False),
}
SALES_GROUPS = {"category": "p.category", "brand": "p.brand", "department": "p.department"}


@tool
@_return_errors
def get_sales_stats(metric: str, group_by: str, order: str = "desc", limit: int = 5) -> dict:
    """Rank product categories, brands or departments by a sales figure across the whole store (all customers).

    Use it for questions like "most profitable brand", "best-selling category" or
    "most returned category". It never shows individual customers or orders.

    Args:
        metric: profit, revenue, items_sold, returns or cancellations.
        group_by: category, brand or department.
        order: "desc" for the most/top/best, "asc" for the least/lowest.
        limit: How many results to return (1-25).
    """
    metric_key, group_key, order_key = metric.strip().lower(), group_by.strip().lower(), order.strip().lower()
    if metric_key not in SALES_METRICS:
        return {"error": f"Unknown metric {metric!r}. Use one of: {', '.join(SALES_METRICS)}"}
    if group_key not in SALES_GROUPS:
        return {"error": f"Unknown group_by {group_by!r}. Use one of: {', '.join(SALES_GROUPS)}"}
    if order_key not in ("desc", "asc"):
        return {"error": "order must be 'desc' (most) or 'asc' (least)"}

    value, source, definition, money = SALES_METRICS[metric_key]
    column = SALES_GROUPS[group_key]
    # Only fixed SQL from the dicts above is formatted in; names are grouped exactly as stored
    rows = query(
        f"""
        SELECT {column} AS name, {value} AS value
        {source} AND {column} IS NOT NULL
        GROUP BY 1
        ORDER BY value {order_key.upper()}, name  -- name breaks ties, so results are stable
        LIMIT $limit
        """,
        limit=max(1, min(limit, MAX_RESULTS)),
    )
    for row in rows:
        row["value"] = round(row["value"], 2) if money else int(row["value"])
    return {"metric": metric_key, "group_by": group_key, "order": order_key,
            "definition": definition, "results": rows}


def _escape_like(text: str) -> str:
    """Make %, _ and \\ in the search text match literally in a LIKE pattern."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# The original tools. Prompts v1 and v2 were written for these, so they keep exactly these.
BASE_TOOLS = [get_orders, get_order_details, search_products, check_stock]
TOOLS = BASE_TOOLS + [get_sales_stats]

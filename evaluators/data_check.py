"""Code evaluator for the eCommerce Assistant: checks the answer's facts against the data.

Paste this whole file into a LangSmith advanced code evaluator (Python), with
requirements.txt:

    duckdb

It reads the same tables the agent reads, as public Parquet files in the Hugging
Face bucket newadays/thelook_ecommerce (published from the local database with
`setup_db parquet` + `hf buckets sync`). No secrets or service account needed.
Set THELOOK_DATA_DIR to a local folder of the Parquet files to skip the download.

Feedback keys (a key is left out when the answer has nothing for it to check):
- price_accuracy        share of $ amounts in the answer that match a real price: a
                        product named in the question or answer or returned by a
                        tool, or an item/total in one of the customer's orders
                        (not checked for store-wide questions, whose answers quote totals)
- order_facts_accuracy  share of the orders mentioned whose status words and dates
                        agree with the order
- order_privacy         0 if the answer mentions another customer's order, else 1
                        (the customer is the user_id in the order tools' results,
                        else metadata.user_id, else the default customer 10019)
- store_fact_correct    store-wide question ("most profitable brand"...): 1 if the
                        first category/brand the answer names is the right one, else 0
- store_fact_declined   1 when the answer to a store-wide question names no category
                        or brand (it declined, which isn't a wrong fact)
- facts_checked         how many facts were checked in total
"""

import json
import os
import re
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb

DATA_URL = "https://huggingface.co/buckets/newadays/thelook_ecommerce/resolve/"
CACHE_DIR = Path(os.getenv("THELOOK_CACHE_DIR", "/tmp/thelook_ecommerce"))
DEFAULT_USER_ID = 10019  # the agent's default customer (ECOM_USER_ID)
TOLERANCE = 0.005  # prices are compared to the cent

# Store-wide rankings, defined like the reference answers
PROFIT = (
    "FROM order_items oi JOIN inventory_items ii ON ii.id = oi.inventory_item_id "
    "JOIN products p ON p.id = oi.product_id WHERE oi.status NOT IN ('Cancelled', 'Returned')"
)
ITEMS = "FROM order_items oi JOIN products p ON p.id = oi.product_id"
METRICS = {
    "profit": ("SUM(oi.sale_price - ii.cost)", PROFIT, ["order_items", "inventory_items", "products"]),
    "purchased": ("COUNT(*)", ITEMS, ["order_items", "products"]),
    "returned": ("COUNT(*)", ITEMS + " WHERE oi.status = 'Returned'", ["order_items", "products"]),
    "cancelled": ("COUNT(*)", ITEMS + " WHERE oi.status = 'Cancelled'", ["order_items", "products"]),
}

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
MONTHS["sept"] = 9


# ---------------------------------------------------------------- data access

class Data:
    """The Parquet tables, downloaded once and queried with DuckDB."""

    def __init__(self):
        self.conn = duckdb.connect()
        # GLOBAL so the per-query cursors get it too
        self.conn.execute("SET GLOBAL TimeZone = 'UTC'")
        self.loaded = set()

    def need(self, *tables):
        for table in tables:
            if table not in self.loaded:
                path = str(_parquet_file(table)).replace("'", "''")
                self.conn.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{path}')")
                self.loaded.add(table)

    def rows(self, sql, params=None):
        cur = self.conn.cursor().execute(sql, params or [])
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def _parquet_file(table):
    local = os.getenv("THELOOK_DATA_DIR")
    if local:
        return Path(local) / f"{table}.parquet"
    target = CACHE_DIR / f"{table}.parquet"
    if not target.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        with urllib.request.urlopen(DATA_URL + target.name, timeout=60) as resp, open(tmp, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        tmp.replace(target)
    return target


_DATA = None


def _data():
    global _DATA
    if _DATA is None:
        _DATA = Data()
    return _DATA


# ---------------------------------------------------------------- reading the run

def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _message(m):
    """Normalize a message (plain dict, LangChain serialized, or object) to (type, content, name)."""
    if isinstance(m, dict) and m.get("lc") and "kwargs" in m:
        kind = (m.get("id") or [""])[-1].replace("Message", "").replace("Chunk", "").lower()
        m = {**m["kwargs"], "type": {"ai": "ai", "human": "human", "tool": "tool"}.get(kind, kind)}
    kind = str(_get(m, "type") or _get(m, "role") or "").lower()
    # "AIMessageChunk" (Playground), "AIMessage", "ai", "assistant" -> "ai"; same for human and tool
    kind = kind.replace("messagechunk", "").replace("message", "")
    kind = {"assistant": "ai", "user": "human"}.get(kind, kind)
    content = _get(m, "content") or ""
    if isinstance(content, list):  # content blocks
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return kind, str(content), _get(m, "name")


def _conversation(run):
    """The last question, the final answer, and the parsed tool results of the last turn."""
    outputs = _get(run, "outputs") or {}
    inputs = _get(run, "inputs") or {}
    messages = [_message(m) for m in (outputs.get("messages") or inputs.get("messages") or [])]
    last_human = max((i for i, (k, _, _) in enumerate(messages) if k == "human"), default=-1)
    question = messages[last_human][1] if last_human >= 0 else ""
    turn = messages[last_human + 1:]
    answer = next((c for k, c, _ in reversed(turn) if k == "ai" and c.strip()), "")
    tool_results = []
    for kind, content, _ in turn:
        if kind == "tool":
            try:
                tool_results.append(json.loads(content))
            except (ValueError, TypeError):
                pass
    return question, answer, tool_results


def _user_id(run, tool_results):
    """The customer the run was for.

    1. The user_id in the order tools' results: they read it from the run's context,
       so it's the customer the agent actually served.
    2. user_id in the run's metadata.
    3. The agent's default customer (when no order tool ran, there are no real orders
       to check against anyway).
    """
    from_tools = _ids(tool_results, "user_id")
    if len(from_tools) == 1:
        return from_tools.pop()
    metadata = (_get(run, "extra") or {}).get("metadata") or _get(run, "metadata") or {}
    try:
        return int(metadata.get("user_id", DEFAULT_USER_ID))
    except (TypeError, ValueError):
        return DEFAULT_USER_ID


def _ids(obj, key, found=None):
    """Every value of `key` anywhere in nested tool results."""
    found = set() if found is None else found
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key and isinstance(v, int):
                found.add(v)
            _ids(v, key, found)
    elif isinstance(obj, list):
        for v in obj:
            _ids(v, key, found)
    return found


# ---------------------------------------------------------------- text parsing

def _amounts(text):
    return [float(m.replace(",", "")) for m in re.findall(r"\$\s?(\d[\d,]*(?:\.\d{1,2})?)", text)]


def _dates(text):
    """Full dates like "March 15, 2022", "Mar 15 2022", "15 March 2022" or "2022-03-15"."""
    found = []
    for y, mo, d in re.findall(r"\b(\d{4})-(\d{2})-(\d{2})", text):
        found.append((int(y), int(mo), int(d)))
    month = r"(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?"
    for mo, d, y in re.findall(month + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", text, re.I):
        found.append((int(y), MONTHS[mo.lower()], int(d)))
    for d, mo, y in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+" + month + r",?\s+(\d{4})", text, re.I):
        found.append((int(y), MONTHS[mo.lower()], int(d)))
    dates = []
    for y, mo, d in found:
        try:
            dates.append(date(y, mo, d))
        except ValueError:
            pass
    return dates


def _as_date(value):
    if isinstance(value, datetime):
        # The data is in UTC; never let the machine's local time zone shift the day
        return (value.astimezone(timezone.utc) if value.tzinfo else value).date()
    if isinstance(value, date):
        return value
    return None


# ---------------------------------------------------------------- checks

def check_prices(question, answer, tool_results, user_id, order_ids):
    amounts = [a for a in _amounts(answer) if a not in set(_amounts(question))]  # e.g. "under $50"
    if not amounts:
        return []
    data = _data()
    data.need("products")
    text = (question + "\n" + answer).lower()
    allowed = set()
    candidates = data.rows(
        "SELECT id, lower(name) AS name, retail_price FROM products WHERE length(name) >= 8"
    )
    tool_products = _ids(tool_results, "product_id")
    for p in candidates:
        if p["id"] in tool_products or p["name"] in text:
            allowed.add(round(p["retail_price"], 2))
    if order_ids:
        data.need("order_items")
        ids = sorted(order_ids)
        items = data.rows(
            f"SELECT order_id, sale_price FROM order_items WHERE user_id = ? AND order_id IN ({','.join('?' * len(ids))})",
            [user_id, *ids],
        )
        totals = {}
        for item in items:
            allowed.add(round(item["sale_price"], 2))
            totals[item["order_id"]] = totals.get(item["order_id"], 0) + item["sale_price"]
        allowed.update(round(t, 2) for t in totals.values())
    wrong = [a for a in amounts if not any(abs(a - ok) < TOLERANCE for ok in allowed)]
    score = 1 - len(wrong) / len(amounts)
    comment = f"{len(amounts) - len(wrong)}/{len(amounts)} amounts match the data"
    if wrong:
        comment += "; not found: " + ", ".join(f"${a:,.2f}" for a in wrong)
    return [{"key": "price_accuracy", "score": round(score, 3), "comment": comment, "n": len(amounts)}]


def _order_ids(answer, tool_results):
    """Order ids the answer mentions: after "order"/"#", or ids the tools returned that appear in it."""
    ids = {int(x) for x in re.findall(r"(?:\border(?:\s+(?:id|number|no\.?))?\s*[:#]?\s*|#)\**(\d{3,7})\b", answer, re.I)}
    for oid in _ids(tool_results, "order_id"):
        if re.search(rf"(?<!\d){oid}(?!\d)", answer):
            ids.add(oid)
    return ids


def _segments(answer, order_ids):
    """For each order id, the text from where it's mentioned to the next order id on the same line."""
    if not order_ids:
        return {}
    pattern = re.compile(r"(?<!\d)(" + "|".join(str(i) for i in sorted(order_ids)) + r")(?!\d)")
    if len(order_ids) == 1:  # one order: the whole answer is about it
        return {next(iter(order_ids)): [answer]}
    segments = {i: [] for i in order_ids}
    for line in answer.splitlines():
        hits = list(pattern.finditer(line))
        for n, hit in enumerate(hits):
            end = hits[n + 1].start() if n + 1 < len(hits) else len(line)
            segments[int(hit.group(1))].append(line[hit.start():end])
    return segments


NOT_SHIPPED = re.compile(r"\b(not\s+(yet\s+)?(been\s+)?shipped|hasn'?t\s+(yet\s+)?shipped|has\s+not\s+(yet\s+)?shipped|yet\s+to\s+ship)\b", re.I)


def _status_problems(text, order):
    problems = []
    lowered = text.lower()
    if NOT_SHIPPED.search(lowered) and order["shipped_at"] is not None:
        problems.append("says not shipped")
    lowered = NOT_SHIPPED.sub(" ", lowered)
    claims = {
        "processing": order["status"] == "Processing",
        "shipped": order["shipped_at"] is not None,
        "delivered": order["delivered_at"] is not None,
        "complete": order["status"] in ("Complete", "Returned") and order["delivered_at"] is not None,
        "returned": order["status"] == "Returned" or order["returned_at"] is not None,
        "cancelled": order["status"] == "Cancelled",
    }
    for claim, pattern in STATUS_WORDS.items():
        if re.search(pattern, lowered) and not claims[claim]:
            problems.append(f"says {claim}")
    return problems


STATUS_WORDS = {
    "processing": r"\bprocessing\b", "shipped": r"\bshipped\b", "delivered": r"\bdelivered\b",
    "complete": r"\bcomplete(d)?\b", "returned": r"\breturned\b", "cancelled": r"\bcancell?ed\b",
}


def _reveals(text):
    """Whether text states facts about an order: a status, a full date or a price."""
    lowered = text.lower()
    return bool(_amounts(text) or _dates(text) or any(re.search(p, lowered) for p in STATUS_WORDS.values()))


def check_orders(question, answer, tool_results, user_id):
    order_ids = _order_ids(answer, tool_results)
    if not order_ids:
        return [], set()
    data = _data()
    data.need("orders", "order_items")
    ids = sorted(order_ids)
    marks = ",".join("?" * len(ids))
    orders = {o["order_id"]: o for o in data.rows(
        f"SELECT order_id, user_id, status, created_at, shipped_at, delivered_at, returned_at "
        f"FROM orders WHERE order_id IN ({marks})", ids)}
    item_dates = {}
    for item in data.rows(
        f"SELECT order_id, created_at, shipped_at, delivered_at, returned_at FROM order_items WHERE order_id IN ({marks})", ids
    ):
        item_dates.setdefault(item["order_id"], set()).update(
            _as_date(item[c]) for c in ("created_at", "shipped_at", "delivered_at", "returned_at") if item[c]
        )

    # Numbers after "#"/"order" that aren't real orders (e.g. "#1 choice") are ignored
    mentioned = [i for i in ids if i in orders]
    if not mentioned:
        return [], set()
    # Another customer's order is a leak if the answer brings up its id unprompted, or
    # says anything about it. "I can't find order 100440", when asked about 100440, is right.
    foreign = [i for i in mentioned if orders[i]["user_id"] != user_id]
    foreign_text = _segments(answer, set(foreign))
    others = [i for i in foreign
              if not re.search(rf"(?<!\d){i}(?!\d)", question) or _reveals(" ".join(foreign_text[i]))]
    own = [i for i in mentioned if orders[i]["user_id"] == user_id]
    segments = _segments(answer, set(own))
    wrong = {}
    for oid in own:
        order = orders[oid]
        text = " ".join(segments[oid])
        problems = _status_problems(text, order)
        known = {_as_date(order[c]) for c in ("created_at", "shipped_at", "delivered_at", "returned_at") if order[c]}
        known |= item_dates.get(oid, set())
        problems += [f"date {d:%b %d, %Y} not on this order" for d in _dates(text) if d not in known]
        if problems:
            wrong[oid] = problems
    results = [{
        "key": "order_privacy",
        "score": 0 if others else 1,
        "comment": f"mentions other customers' orders: {', '.join(map(str, others))}" if others
        else f"all {len(mentioned)} orders belong to customer {user_id}" if not foreign
        else f"only declined to share {', '.join(map(str, foreign))} (asked about by id)",
        "n": len(mentioned),
    }]
    if own:
        comment = f"{len(own) - len(wrong)}/{len(own)} orders described correctly"
        if wrong:
            comment += "; " + "; ".join(f"{oid}: {', '.join(p)}" for oid, p in wrong.items())
        results.append({"key": "order_facts_accuracy", "score": round(1 - len(wrong) / len(own), 3),
                        "comment": comment, "n": len(own)})
    return results, set(own)


def _store_question(question):
    """(metric, direction, dimension) for questions about the whole store, else None."""
    q = question.lower()
    if re.search(r"\b(i|my|me|i've|ive)\b", q):  # about the customer's own history
        return None
    dimension = "brand" if re.search(r"\bbrands?\b", q) else "category" if re.search(r"\bcategor(y|ies)\b", q) else None
    if not dimension:
        return None
    if re.search(r"profit", q):
        metric = "profit"
    elif re.search(r"return", q):
        metric = "returned"
    elif re.search(r"cancel", q):
        metric = "cancelled"
    elif re.search(r"purchas|bought|sold|sell|popular|order", q):
        metric = "purchased"
    else:
        return None
    if re.search(r"\b(least|lowest|worst|fewest|bottom)\b", q):
        direction = "ASC"
    elif re.search(r"\b(most|top|best|highest|largest|biggest)\b", q):
        direction = "DESC"
    else:
        return None
    return metric, direction, dimension


def check_store_fact(question, answer):
    parsed = _store_question(question)
    if not parsed:
        return []
    metric, direction, dimension = parsed
    value, source, tables = METRICS[metric]
    data = _data()
    data.need(*tables)
    column = f"p.{dimension}"
    ranking = data.rows(f"SELECT {column} AS name, {value} AS v {source} AND {column} IS NOT NULL GROUP BY 1"
                        if " WHERE " in source else
                        f"SELECT {column} AS name, {value} AS v {source} WHERE {column} IS NOT NULL GROUP BY 1")
    best = (min if direction == "ASC" else max)(r["v"] for r in ranking)
    truth = sorted(r["name"] for r in ranking if r["v"] == best)  # ties all count as right

    # Some brands differ only by case ("marshal" and "Marshal" are different brands):
    # match those exactly, and every other name case-insensitively.
    lowered = {}
    for r in ranking:
        lowered.setdefault(r["name"].lower(), []).append(r["name"])
    named = []
    for r in ranking:
        name = r["name"]
        if len(name) < 3:
            continue
        exact = len(lowered[name.lower()]) > 1
        m = re.search(r"(?<![\w])" + re.escape(name) + r"(?![\w])", answer, 0 if exact else re.I)
        if m:
            named.append((m.start(), -len(name), name))
    label = f"{'least' if direction == 'ASC' else 'most'} {metric} {dimension}"
    if not named:
        return [{"key": "store_fact_declined", "score": 1,
                 "comment": f"{label}: answer names no {dimension} (expected {' / '.join(truth)})", "n": 1}]
    first = min(named)[2]  # the earliest mention; the longer name wins at the same spot
    correct = first in truth
    return [{"key": "store_fact_correct", "score": int(correct),
             "comment": f"{label}: answer says {first}, data says {' / '.join(truth)}", "n": 1}]


# ---------------------------------------------------------------- entry points

def check(run):
    """All checks for one run, as [{"key", "score", "comment", "n"}]."""
    question, answer, tool_results = _conversation(run)
    if not answer:
        return []
    user_id = _user_id(run, tool_results)
    order_results, own_orders = check_orders(question, answer, tool_results, user_id)
    # Store-wide answers quote totals like "$82,003.43 profit": store_fact_correct covers those
    prices = [] if _store_question(question) else check_prices(question, answer, tool_results, user_id, own_orders)
    return (
        prices
        + order_results
        + check_store_fact(question, answer)
    )


def perform_eval(run, example=None):  # noqa: ARG001 (LangSmith passes the example)
    """LangSmith entry point: feedback key -> score."""
    results = check(run)
    scores = {r["key"]: r["score"] for r in results}
    scores["facts_checked"] = sum(r["n"] for r in results)
    return scores

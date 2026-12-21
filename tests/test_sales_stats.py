"""Tests for get_sales_stats, on the local database.

    uv run --with pytest pytest tests
"""

import json
import os

import pytest

from ecommerce_assistant import config

os.environ.setdefault("THELOOK_DATA_DIR", str(config.PARQUET_DIR))

from ecommerce_assistant.agent import tools_for  # noqa: E402
from ecommerce_assistant.tools import get_sales_stats  # noqa: E402
from evaluators.data_check import check_store_fact, _store_question  # noqa: E402
from evaluators.experiment import CASES  # noqa: E402

pytestmark = pytest.mark.skipif(not config.DB_PATH.exists(), reason="build the database with setup_db first")

# The evaluator's metric names -> the tool's
TOOL_METRIC = {"profit": "profit", "purchased": "items_sold", "returned": "returns", "cancelled": "cancellations"}


def stats(**args):
    return get_sales_stats.invoke(args)


@pytest.mark.parametrize("question", [c["question"] for c in CASES if c["kind"] == "store-wide"])
def test_tool_agrees_with_the_evaluator(question):
    """The tool's top answer, written into a reply, is what data_check scores as correct."""
    metric, direction, dimension = _store_question(question)
    result = stats(metric=TOOL_METRIC[metric], group_by=dimension, order=direction.lower(), limit=1)
    top = result["results"][0]["name"]
    scored = check_store_fact(question, f"The answer is {top}.")
    assert scored[0]["key"] == "store_fact_correct" and scored[0]["score"] == 1, scored[0]["comment"]


def test_known_answers():
    assert stats(metric="profit", group_by="brand", limit=1)["results"][0]["name"] == "Calvin Klein"
    assert stats(metric="returns", group_by="category", limit=1)["results"][0]["name"] == "Intimates"
    # "marshal" and "Marshal" are different brands; the lowercase one is the least profitable
    assert stats(metric="profit", group_by="brand", order="asc", limit=1)["results"][0]["name"] == "marshal"


def test_order_and_limit():
    desc = stats(metric="items_sold", group_by="category", limit=3)["results"]
    asc = stats(metric="items_sold", group_by="category", order="asc", limit=3)["results"]
    assert len(desc) == 3 and desc[0]["value"] >= desc[1]["value"] >= desc[2]["value"]
    assert asc[0]["value"] <= asc[1]["value"] and asc[0]["name"] == "Clothing Sets"
    assert len(stats(metric="revenue", group_by="brand", limit=500)["results"]) == 25  # capped


def test_values_and_definition():
    result = stats(metric="profit", group_by="department")
    assert {r["name"] for r in result["results"]} == {"Men", "Women"}
    assert all(isinstance(r["value"], float) for r in result["results"])
    assert "excluding cancelled and returned" in result["definition"]
    assert all(isinstance(r["value"], int) for r in stats(metric="returns", group_by="brand")["results"])


@pytest.mark.parametrize("args, message", [
    ({"metric": "margin", "group_by": "brand"}, "Unknown metric"),
    ({"metric": "profit", "group_by": "customer"}, "Unknown group_by"),
    ({"metric": "profit", "group_by": "brand", "order": "sideways"}, "order must be"),
])
def test_bad_arguments(args, message):
    assert message in stats(**args)["error"]


def test_no_customer_or_order_data():
    for metric in ("profit", "items_sold", "returns"):
        for group in ("category", "brand", "department"):
            text = json.dumps(stats(metric=metric, group_by=group, limit=25))
            assert "user_id" not in text and "order_id" not in text


def test_v1_and_v2_keep_the_original_tools():
    assert "get_sales_stats" not in [t.name for t in tools_for("v1")]
    assert "get_sales_stats" not in [t.name for t in tools_for("v2")]
    assert "get_sales_stats" in [t.name for t in tools_for("v3")]

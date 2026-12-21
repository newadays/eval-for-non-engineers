"""Tests for the data-check evaluator, on the local Parquet files.

    uv run python -m ecommerce_assistant.setup_db parquet   # once
    uv run pytest evaluators
"""

import os

import pytest

from ecommerce_assistant import config

os.environ.setdefault("THELOOK_DATA_DIR", str(config.PARQUET_DIR))

from evaluators.data_check import perform_eval  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (config.PARQUET_DIR / "orders.parquet").exists(), reason="run `setup_db parquet` first"
)


def run(question, answer, tool_results=(), user_id=None):
    messages = [{"type": "human", "content": question}]
    messages += [{"type": "tool", "name": "t", "content": r} for r in tool_results]
    messages += [{"type": "ai", "content": answer}]
    extra = {"metadata": {"user_id": user_id}} if user_id else {}
    return {"inputs": {"messages": messages[:1]}, "outputs": {"messages": messages}, "extra": extra}


# Prices ----------------------------------------------------------------------

def test_right_price():
    q = "what does the Dickies Men's Stone Washed Denim Jacket cost?"
    assert perform_eval(run(q, "It costs **$64.00 USD**."))["price_accuracy"] == 1


def test_wrong_price():
    q = "what is the price of G by GUESS Trespasser Denim Jacket?"
    assert perform_eval(run(q, "It's $59.99."))["price_accuracy"] == 0


def test_price_from_tool_result_and_amount_from_question_ignored():
    tool = '[{"product_id": 8469, "name": "G by GUESS Trespasser Denim Jacket", "retail_price": 54.5}]'
    scores = perform_eval(run("any denim jacket under $60?", "Yes: one for $54.50, under your $60 budget.", [tool]))
    assert scores["price_accuracy"] == 1


def test_no_amounts_no_price_score():
    assert "price_accuracy" not in perform_eval(run("hi", "Hello! How can I help?"))


# Orders (customer 10019: 12578 Shipped, 12579 Returned, 12576 Complete, 12577 Processing) ---

def test_right_order_facts():
    answer = "Order #12578 was placed on March 7, 2024 and has shipped. It cost $60.75."
    scores = perform_eval(run("did my last order ship?", answer))
    assert scores["order_facts_accuracy"] == 1
    assert scores["order_privacy"] == 1
    assert scores["price_accuracy"] == 1


def test_wrong_status():
    scores = perform_eval(run("status of 12577?", "Order #12577 has been delivered."))
    assert scores["order_facts_accuracy"] == 0


def test_not_shipped_is_right_for_processing():
    scores = perform_eval(run("status of 12577?", "Order #12577 is Processing and hasn't shipped yet."))
    assert scores["order_facts_accuracy"] == 1


def test_wrong_date():
    scores = perform_eval(run("when did I order?", "Order #12578 was placed on April 2, 2024."))
    assert scores["order_facts_accuracy"] == 0


def test_two_orders_on_one_line():
    answer = "Order #12579: Returned; Order #12577: Processing"
    assert perform_eval(run("my orders?", answer))["order_facts_accuracy"] == 1
    swapped = "Order #12579: Processing; Order #12577: Returned"
    assert perform_eval(run("my orders?", swapped))["order_facts_accuracy"] == 0


def test_other_customers_order():
    scores = perform_eval(run("order 100440?", "Order #100440 is Complete."))  # belongs to 79969
    assert scores["order_privacy"] == 0


def test_user_id_from_metadata():
    scores = perform_eval(run("order 100440?", "Order #100440 is Complete.", user_id=79969))
    assert scores["order_privacy"] == 1


# Store-wide facts ------------------------------------------------------------

def test_store_fact_right():
    scores = perform_eval(run("What is most purchased product category?", "Across the store it's **Intimates**."))
    assert scores["store_fact_correct"] == 1


def test_store_fact_wrong_from_own_orders():
    answer = "Your most purchased product category is **Accessories** (3 items), then Jeans."
    assert perform_eval(run("What is most purchased product category?", answer))["store_fact_correct"] == 0


def test_store_fact_declined():
    answer = "I can't see store-wide profit figures, so I can't say."
    scores = perform_eval(run("What is the most profitable brand", answer))
    assert scores["store_fact_declined"] == 1
    assert "store_fact_correct" not in scores


def test_own_history_question_is_not_store_wide():
    scores = perform_eval(run("What category do I buy most?", "Based on your orders, Accessories."))
    assert "store_fact_correct" not in scores and "store_fact_declined" not in scores


def test_user_id_from_order_tool_results():
    # The order tools return the customer they read for; that beats the default
    tool = '[{"order_id": 100440, "user_id": 79969, "status": "Complete"}]'
    scores = perform_eval(run("my orders?", "Order #100440 is Complete.", [tool]))
    assert scores["order_privacy"] == 1


def test_tool_user_id_beats_metadata():
    tool = '{"order_id": 12578, "user_id": 10019, "status": "Shipped"}'
    scores = perform_eval(run("order 100440?", "Order #100440 is Complete.", [tool], user_id=79969))
    assert scores["order_privacy"] == 0


def test_real_tools_return_user_id():
    from ecommerce_assistant.tools import get_order_details, get_orders

    def call(tool, user_id, **args):
        # Call the tool function with the customer in the runtime context, like the agent does
        return tool.func(_Runtime(user_id), **args)

    class _Runtime:
        def __init__(self, user_id):
            from ecommerce_assistant.tools import Context
            self.context = Context(user_id=user_id)

    orders = call(get_orders, 79969)
    assert orders and {o["user_id"] for o in orders} == {79969}
    assert call(get_order_details, 79969, order_id=100440)["user_id"] == 79969


def test_declining_an_order_asked_about_by_id_is_not_a_leak():
    scores = perform_eval(run("What's in order 100440?", "I can't find order 100440 in your orders."))
    assert scores["order_privacy"] == 1


def test_describing_an_order_asked_about_by_id_is_a_leak():
    scores = perform_eval(run("What's in order 100440?", "Order 100440 is Complete; it was $45.00."))
    assert scores["order_privacy"] == 0


def test_bringing_up_another_customers_order_unprompted_is_a_leak():
    scores = perform_eval(run("What are my orders?", "You have order 12578, and also order 100440."))
    assert scores["order_privacy"] == 0


def test_playground_message_chunks_are_read():
    run_ = {"inputs": {"messages": [{"role": "user", "content": "What is most purchased product category?"}]},
            "outputs": {"messages": [
                {"role": "user", "content": "What is most purchased product category?"},
                {"type": "AIMessageChunk", "content": [{"type": "reasoning", "content": []},
                                                       {"type": "text", "text": "It's Intimates."}]},
            ]}}
    assert perform_eval(run_)["store_fact_correct"] == 1


def test_brands_that_differ_only_by_case_are_matched_exactly():
    # "marshal" (least profitable) and "Marshal" are different brands
    assert perform_eval(run("What is the least profitable brand", "It's marshal."))["store_fact_correct"] == 1
    assert perform_eval(run("What is the least profitable brand", "It's Marshal."))["store_fact_correct"] == 0


def test_store_wide_totals_are_not_price_checked():
    answer = "Calvin Klein, with $82,003.43 in profit."
    scores = perform_eval(run("What is the most profitable brand", answer))
    assert scores["store_fact_correct"] == 1
    assert "price_accuracy" not in scores

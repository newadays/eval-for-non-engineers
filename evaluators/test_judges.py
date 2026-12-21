"""Tests for evaluators/judges.py.

    uv run --with pytest pytest evaluators/test_judges.py

The offline tests need no keys. The live ones call Jev (TYPESAFE_API_KEY) and the
LLM judge (OPENAI_API_KEY), and are skipped without them.
"""

import json
import os

import pytest

from ecommerce_assistant import config  # noqa: F401 (loads .env)
from evaluators import judges
from evaluators.judges import WITHIN, judge_budget, judge_suitability, price_in_budget, recommended_products

JACKET = {"product_id": 1, "name": "Alpine Down Puffer Jacket", "brand": "Alpine", "category": "Outerwear & Coats",
          "department": "Men", "retail_price": 78.0}
HOODIE = {"product_id": 2, "name": "Fleece Pullover Hoodie", "brand": "Basics", "category": "Fashion Hoodies & Sweatshirts",
          "department": "Men", "retail_price": 35.0}
SHORTS = {"product_id": 3, "name": "Tropical Board Shorts", "brand": "Surf", "category": "Swim",
          "department": "Men", "retail_price": 25.0}


def run_for(question, answer, products):
    return {"outputs": {"messages": [
        {"type": "human", "content": question},
        {"type": "tool", "content": json.dumps(products)},
        {"type": "ai", "content": answer},
    ]}}


# ---------------------------------------------------------------- offline

def test_recommended_products_are_the_ones_the_answer_names():
    run = run_for("Warm jacket around $80?", "Try the Alpine Down Puffer Jacket, or the fleece pullover hoodie.",
                  [SHORTS, HOODIE, JACKET])
    question, products = recommended_products(run)
    assert question == "Warm jacket around $80?"
    assert [p["product_id"] for p in products] == [1, 2]  # in answer order; the shorts aren't recommended


def test_shortened_names_and_names_inside_longer_names():
    bikini = {"product_id": 4, "name": "BIKINI LAB Ruffle Halter String Bikini [2BL6J18J]", "retail_price": 15.0}
    sarong = {"product_id": 5, "name": "Ladies' Hawaiian Swimsuit Cover-up Sarong- by 1 World Sarongs in in your choice of color",
              "retail_price": 16.99}
    trunks_shorts = {"product_id": 6, "name": "Caribbean Joe Men's Swim Trunks Shorts", "retail_price": 14.99}
    trunks = {"product_id": 7, "name": "Caribbean Joe Men's Swim Trunks", "retail_price": 23.99}
    answer = ("- **BIKINI LAB Ruffle Halter String Bikini** — $15.00\n"
              "- **Ladies’ Hawaiian Swimsuit Cover-up Sarong by 1WorldSarong** — $16.99\n"
              "- **Caribbean Joe Men's Swim Trunks Shorts** — $14.99")
    _, products = recommended_products(run_for("Swimwear around $30?", answer, [bikini, sarong, trunks_shorts, trunks]))
    assert [p["product_id"] for p in products] == [4, 5, 6]


def test_same_name_products_count_once():
    hat = {"product_id": 8, "name": "LADIES' FLEECE WINTER HAT", "retail_price": 4.15}
    _, products = recommended_products(run_for("Winter wear under $27?", "Try the LADIES' FLEECE WINTER HAT.",
                                               [hat, {**hat, "product_id": 9}]))
    assert len(products) == 1


def test_no_products_means_no_scores():
    run = run_for("Warm jacket around $80?", "Sorry, I couldn't find one.", [])
    assert judges.product_suitability(run)["results"] == []
    assert price_in_budget(run)["results"] == []


def test_no_suggested_price_skips_the_budget_check(monkeypatch):
    monkeypatch.setattr(judges, "judge_budget", lambda *a: pytest.fail("Jev shouldn't be called"))
    run = run_for("Recommend a warm jacket", "Try the Alpine Down Puffer Jacket.", [JACKET])
    assert price_in_budget(run)["results"] == []


def test_scores_are_the_fraction_passing(monkeypatch):
    monkeypatch.setattr(judges, "judge_budget", lambda q, ps: ([0.97, 0.12], "jev-test"))
    run = run_for("Warm jacket around $80?", "Alpine Down Puffer Jacket or Tropical Board Shorts.", [JACKET, SHORTS])
    result = price_in_budget(run)["results"][0]
    assert result["score"] == 0.5 and "1/2 within" in result["comment"] and "jev-test" in result["comment"]


# ---------------------------------------------------------------- live: Jev against arithmetic

def in_range(request, target, price):
    """The oracle: $10 either side of an approximate price, or the $10 just below a maximum."""
    text = request.lower()
    if "at most" in text:
        return target - WITHIN <= price <= target
    if "less" in text or "under" in text:
        return target - WITHIN <= price < target
    return abs(price - target) <= WITHIN


BUDGET_CASES = [  # (request, suggested price, product price)
    ("Can you recommend a warm men's jacket for around $80?", 80, 75.00),
    ("Can you recommend a warm men's jacket for around $80?", 80, 91.00),
    ("Can you recommend a warm men's jacket for around $80?", 80, 90.00),   # exactly $10: within
    ("Can you recommend a warm men's jacket for around $80?", 80, 69.50),
    ("Suggest a hoodie I can wear this winter, about 40 bucks.", 40, 45.00),
    ("Suggest a hoodie I can wear this winter, about 40 bucks.", 40, 19.99),
    ("I need a women's coat for snowy weather. My budget is around $100.", 100, 109.99),
    ("I need a women's coat for snowy weather. My budget is around $100.", 100, 150.00),
    ("What are hoodies for less than $15?", 15, 12.99),
    ("What are hoodies for less than $15?", 15, 18.00),     # over the maximum, though within $10 of it
    ("What are hoodies for less than $15?", 15, 15.00),     # "less than" excludes $15
    ("What are jeans for less than $38?", 38, 19.99),       # under budget by more than $10
    ("What summer dresses for at most $29?", 29, 29.00),    # "at most" includes $29
    ("What summer dresses for at most $29?", 29, 21.50),
    ("What are the men's wear you will recommend in the winter for less $35?", 35, 34.99),
]


@pytest.mark.skipif(not os.getenv("TYPESAFE_API_KEY"), reason="needs TYPESAFE_API_KEY")
def test_jev_agrees_with_arithmetic():
    wrong = []
    for request, target, price in BUDGET_CASES:
        [p], _ = judge_budget(request, [{"name": "Test product", "retail_price": price}])
        expected = in_range(request, target, price)
        if (p >= 0.5) != expected:
            wrong.append(f"{request!r} at ${price}: p={p:.2f}, expected {expected}")
    assert not wrong, wrong


# ---------------------------------------------------------------- live: LLM judge

@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
def test_judge_on_clear_cases():
    jacket, shorts = judge_suitability("I'm going somewhere snowy this winter. Recommend a warm men's jacket.",
                                       [JACKET, SHORTS])
    assert jacket.suitable and not shorts.suitable

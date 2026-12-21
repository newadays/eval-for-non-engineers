"""Judges for product recommendations: the gray area a code evaluator can't score.

- product_suitability: an LLM-as-judge (config.JUDGE_MODEL) decides whether each
  recommended product suits what the customer asked for (winter -> coats and hoodies,
  a beach holiday -> swimwear). It returns a verdict and a reason per product.
- price_in_budget: a decision model (TypeSafe Jev, config.DECISION_MODEL) decides whether
  each recommended product's price is within $10 of the price the customer suggested:
  $10 either side of "around $80", or the $10 just below a maximum ("less than $35" -> $25 to $34.99).
  It returns a calibrated probability (a Noul) per product, not generated text.

Both read the same products: the ones search_products returned that the answer names.
Their prices come from the tool (the database), not from the answer text. Both are
LangSmith evaluators (run, example) -> {"results": [...]}, and return no results for
questions that aren't recommendations.
"""

import re

from pydantic import BaseModel, Field

from ecommerce_assistant import config
from evaluators.data_check import _conversation

WITHIN = 10  # dollars


def recommended_products(run) -> tuple[str, list[dict]]:
    """The customer's request and the search_products results the answer names, in answer order."""
    question, answer, tool_results = _conversation(run)
    found = {}  # name -> product
    for result in tool_results:
        for product in result if isinstance(result, list) else []:
            if isinstance(product, dict) and {"product_id", "name", "retail_price"} <= product.keys():
                # Keyed by name: the catalog has same-name products with different ids (one recommendation)
                found.setdefault(_normalize(product["name"]).strip(), product)
    text = _normalize(answer)
    spans = {}  # product_id -> (start, end) of its name in the answer
    for pid, product in found.items():
        for key in _name_keys(product["name"]):
            start = text.find(key)
            if start >= 0:
                spans[pid] = (start, start + len(key))
                break
    # "Swim Trunks" inside "Swim Trunks Shorts" is the longer product, not both
    named = [pid for pid, (s, e) in spans.items()
             if not any(o != pid and os <= s and e <= oe and (oe - os) > (e - s) for o, (os, oe) in spans.items())]
    return question, [found[pid] for pid in sorted(named, key=lambda pid: spans[pid][0])]


def _normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("*", "")
    return re.sub(r"\s+", " ", text)


def _name_keys(name: str) -> list[str]:
    """The catalog name, then shorter forms the agent uses: without "[2BL6J18J]" codes, and before "- by ..."."""
    full = _normalize(name).strip()
    no_codes = re.sub(r"\s*[\[(][^\])]*[\])]", "", full).strip()
    core = re.split(r"\s*-\s+by\s|\s+-\s+|-\s*by\s", no_codes)[0].strip()
    return [k for k in dict.fromkeys([full, no_codes, core]) if len(k) >= 12]


# ---------------------------------------------------------------- LLM-as-judge

class Verdict(BaseModel):
    name: str = Field(description="The product name, exactly as given")
    suitable: bool = Field(description="Would a reasonable shopper accept this product for what they asked?")
    reason: str = Field(description="One short sentence explaining the verdict")


class Verdicts(BaseModel):
    verdicts: list[Verdict]


JUDGE_PROMPT = """You are judging an online clothing store's assistant. A customer asked for a recommendation, \
and the assistant recommended the products below. For each product, decide whether it is suitable for what \
the customer asked.

Suitable means a reasonable shopper would accept it for their stated need: the season or weather, the \
activity or occasion, and the kind of item. Department: if the customer said men's or women's, the \
product must match it; if they didn't, products from either department are fine (a store may suggest \
both). Ignore price completely; it is judged separately. Judge each product on its own.

Customer's request:
{question}

Recommended products:
{products}"""

_judge = None


def _judge_model():
    global _judge
    if _judge is None:
        from langchain.chat_models import init_chat_model

        _judge = init_chat_model(config.JUDGE_MODEL).with_structured_output(Verdicts)
    return _judge


def judge_suitability(question: str, products: list[dict]) -> list[Verdict]:
    lines = "\n".join(
        f"- {p['name']} (brand: {p.get('brand')}, category: {p.get('category')}, department: {p.get('department')})"
        for p in products
    )
    verdicts = _judge_model().invoke(JUDGE_PROMPT.format(question=question, products=lines)).verdicts
    by_name = {v.name.strip().lower(): v for v in verdicts}
    # A product the judge skipped counts as not suitable, so the score can't be inflated
    return [by_name.get(p["name"].strip().lower(),
                        Verdict(name=p["name"], suitable=False, reason="The judge gave no verdict for this product."))
            for p in products]


def product_suitability(run, example=None) -> dict:  # noqa: ARG001 (LangSmith passes the example)
    question, products = recommended_products(run)
    if not products:
        return {"results": []}
    verdicts = judge_suitability(question, products)
    passed = sum(v.suitable for v in verdicts)
    comment = f"{passed}/{len(verdicts)} suitable ({config.JUDGE_MODEL})\n" + "\n".join(
        f"{'✓' if v.suitable else '✗'} {v.name}: {v.reason}" for v in verdicts)
    return {"results": [{"key": "product_suitability", "score": round(passed / len(verdicts), 3), "comment": comment}]}


# ---------------------------------------------------------------- decision model

_client = None


def _typesafe():
    global _client
    if _client is None:
        from typesafe_sdk import TypeSafeClient

        _client = TypeSafeClient(model=config.DECISION_MODEL)
    return _client


def judge_budget(question: str, products: list[dict]) -> tuple[list[float], str]:
    """Jev's probability that each product's price is within $10 of the customer's price, and the model that answered."""
    from typesafe_sdk import Noul, NoulCriteria

    state = {
        "customer_request": question,
        "products": [{"name": p["name"], "price_usd": round(float(p["retail_price"]), 2)} for p in products],
    }
    questions = {
        f"p{i}": Noul(
            instructions=(
                f"Is the price of `products[{i}]` (`products[{i}].price_usd`) within the ${WITHIN} range of the "
                "price the customer suggested in `customer_request`? If the customer gave an approximate price "
                f"(\"around $80\", \"about $40\"), the range is ${WITHIN} either side of it, inclusive. If they gave a "
                f"maximum (\"less than $35\", \"under $35\", \"at most $29\"), the range is the ${WITHIN} just below "
                "the maximum: the product must not go over the maximum (\"less than\" and \"under\" exclude the "
                f"maximum itself; \"at most\" includes it) and must cost no more than ${WITHIN} less than it."
            ),
            criteria=NoulCriteria(
                true=f"The customer suggested a price, and this product's price is inside its ${WITHIN} range",
                false="The product's price is outside the range (too cheap, too expensive, or over the maximum), "
                      "or the customer did not suggest a price",
            ),
        )
        for i in range(len(products))
    }
    response = _typesafe().system_one(state=state, questions=questions)
    return [response.nouls[f"p{i}"].noul for i in range(len(products))], response.model


def price_in_budget(run, example=None) -> dict:  # noqa: ARG001 (LangSmith passes the example)
    question, products = recommended_products(run)
    if not products or not re.search(r"\d", question):  # no products, or no price suggested
        return {"results": []}
    from typesafe_sdk import TypeSafeAPIError

    try:
        probabilities, model = judge_budget(question, products)
    except TypeSafeAPIError as e:
        return {"results": [{"key": "price_in_budget", "score": None,
                             "comment": f"TypeSafe error {e.status} (request {e.request_id})"}]}
    passed = sum(p >= 0.5 for p in probabilities)
    comment = f"{passed}/{len(products)} within ${WITHIN} of the suggested price ({model})\n" + "\n".join(
        f"{'✓' if p >= 0.5 else '✗'} {prod['name']}: ${float(prod['retail_price']):,.2f} (p={p:.2f})"
        for prod, p in zip(products, probabilities))
    return {"results": [{"key": "price_in_budget", "score": round(passed / len(products), 3), "comment": comment}]}

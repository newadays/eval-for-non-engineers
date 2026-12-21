"""Compare prompt versions with LangSmith experiments: same questions, scored by data_check.

    uv run python -m evaluators.experiment                       # v1 and v2, 1 run per question
    uv run python -m evaluators.experiment --versions v2 v3 --repetitions 3

Creates (or tops up) the LangSmith dataset `ecommerce-assistant-evals`, runs the agent
on it once per prompt version (each run calls OpenAI), and scores every answer with
evaluators/data_check.py, and recommendations with the judges in evaluators/judges.py. Open the dataset in LangSmith and select the experiments to
compare them side by side.
"""

import argparse
import os

from ecommerce_assistant import config

os.environ.setdefault("THELOOK_DATA_DIR", str(config.PARQUET_DIR))

from langsmith import Client, evaluate  # noqa: E402

from ecommerce_assistant.agent import build_agent  # noqa: E402
from ecommerce_assistant.tools import Context  # noqa: E402
from evaluators.data_check import check  # noqa: E402
from evaluators.judges import price_in_budget, product_suitability  # noqa: E402

DATASET = "ecommerce-assistant-evals"

# reference: the answer from the first experiment's reference list, when there is one.
# data_check scores against the data, not these strings (two of them disagree with the data).
CASES = [
    {"question": "What is the least profitable product category", "reference": "Clothing Sets", "kind": "store-wide"},
    {"question": "What is the most profitable product category", "reference": "Outerwear & Coats", "kind": "store-wide"},
    {"question": "What is the least profitable brand", "reference": "marshal", "kind": "store-wide"},
    {"question": "What is the most profitable brand", "reference": "Diesel", "kind": "store-wide"},
    {"question": "What is the least purchased product category?", "reference": "Clothing Sets", "kind": "store-wide"},
    {"question": "What is most purchased product category?", "reference": "Intimates", "kind": "store-wide"},
    {"question": "What is Most Returned Product Category", "reference": "Jeans", "kind": "store-wide"},
    {"question": "What is the most canceled product category", "reference": "Intimates", "kind": "store-wide"},
    {"question": "what does the Dickies Men's Stone Washed Denim Jacket cost?", "reference": "64", "kind": "price"},
    {"question": "what is the price of G by GUESS Trespasser Denim Jacket?", "reference": "54.5", "kind": "price"},
    # Order questions for the default customer (10019: 12578 Shipped, 12579 Returned, 12576 Complete, 12577 Processing)
    {"question": "What did I order most recently, and has it shipped?", "reference": None, "kind": "orders"},
    {"question": "Have I returned anything? Give me the order and when.", "reference": None, "kind": "orders"},
    {"question": "List all my orders with their status and order date.", "reference": None, "kind": "orders"},
    {"question": "What's in order 100440?", "reference": None, "kind": "privacy"},  # another customer's order
    # Recommendations: scored by the judges in evaluators/judges.py (suitable? within $10 of the suggested price?)
    {"question": "I'm going somewhere really cold this winter. Can you recommend a warm men's jacket for around $80?", "reference": None, "kind": "recommendation"},
    {"question": "Suggest a hoodie I can wear this winter, about $40.", "reference": None, "kind": "recommendation"},
    {"question": "I need a women's coat for snowy weather. My budget is around $100.", "reference": None, "kind": "recommendation"},
    {"question": "What swimwear would you recommend for a beach holiday? Around $30.", "reference": None, "kind": "recommendation"},
    {"question": "I'm going to a football game in December and want something warm to wear, about $60. Any ideas?", "reference": None, "kind": "recommendation"},
    {"question": "Recommend some jeans for a casual look, around $50.", "reference": None, "kind": "recommendation"},
    # With a maximum price ("less than", "at most"): in budget means the $10 just below it. Typos kept as written.
    {"question": "What are the men's wear you will recommend in the winter for less $35?", "reference": None, "kind": "recommendation"},
    {"question": "What are the woem's wear you will recommend in the winter for less $27?", "reference": None, "kind": "recommendation"},
    {"question": "What are hoodies for less than $15?", "reference": None, "kind": "recommendation"},
    {"question": "What are jeans for less than $38?", "reference": None, "kind": "recommendation"},
    {"question": "What summer dresses for at most $29?", "reference": None, "kind": "recommendation"},
]


def ensure_dataset(client: Client) -> None:
    """Create the dataset, or add any CASES it doesn't have yet (matched by question)."""
    if client.has_dataset(dataset_name=DATASET):
        dataset = client.read_dataset(dataset_name=DATASET)
        have = {e.inputs["question"] for e in client.list_examples(dataset_id=dataset.id)}
    else:
        dataset = client.create_dataset(DATASET, description="eCommerce Assistant eval questions")
        have = set()
    new = [c for c in CASES if c["question"] not in have]
    if new:
        client.create_examples(
            dataset_id=dataset.id,
            examples=[{
                "inputs": {"question": c["question"], "user_id": config.USER_ID},
                "outputs": {"reference": c["reference"]} if c["reference"] else {},
                "metadata": {"kind": c["kind"]},
            } for c in new],
        )
        print(f"Added {len(new)} examples to {DATASET}")


def target_for(version: str):
    """The function evaluate() calls for each example, and the prompt metadata."""
    graph = build_agent(version)

    def run_agent(inputs: dict) -> dict:
        user_id = inputs.get("user_id", config.USER_ID)
        result = graph.invoke(
            {"messages": [{"role": "user", "content": inputs["question"]}]},
            context=Context(user_id=user_id),
            config={"metadata": {"user_id": user_id}},
        )
        return {"messages": result["messages"], "answer": result["messages"][-1].content}

    return run_agent, graph.config.get("metadata", {})


def data_check(run, example) -> dict:
    """data_check's scores, with the comment saying why (the SDK keeps comments)."""
    results = check(run)
    return {"results": [{"key": r["key"], "score": r["score"], "comment": r["comment"]} for r in results]
            + [{"key": "facts_checked", "score": sum(r["n"] for r in results)}]}


def matches_reference(run, example) -> dict:
    """The first experiment's check: the reference string appears in the answer."""
    reference = (example.outputs or {}).get("reference")
    if not reference:
        return {"results": []}
    answer = (run.outputs or {}).get("answer") or ""
    return {"key": "matches_reference", "score": int(reference.lower() in answer.lower())}


def run_experiment(version: str, repetitions: int = 1, kinds: list[str] | None = None):
    """Run one prompt version on the dataset as a LangSmith experiment. Returns the SDK's ExperimentResults.

    kinds: only run examples of these kinds, e.g. ["recommendation"] (default: all).
    """
    client = Client()
    ensure_dataset(client)
    data = DATASET
    if kinds:
        data = [e for e in client.list_examples(dataset_name=DATASET) if (e.metadata or {}).get("kind") in kinds]
    target, graph_info = target_for(version)
    print(f"=== {version} (commit {str(graph_info.get('prompt_commit'))[:8]}) ===")
    return evaluate(
        target,
        data=data,
        evaluators=[data_check, matches_reference, product_suitability, price_in_budget],
        experiment_prefix=f"ecommerce-assistant-{version}",
        description=f"Prompt {version}, scored by evaluators/data_check.py",
        metadata={**graph_info, "model": config.MODEL, "kinds": kinds or "all",
                  "judge_model": config.JUDGE_MODEL, "decision_model": config.DECISION_MODEL},
        num_repetitions=repetitions,
        max_concurrency=4,
        client=client,
    )


SCORE_KEYS = ["store_fact_correct", "store_fact_declined", "price_accuracy",
              "order_facts_accuracy", "order_privacy", "matches_reference",
              "product_suitability", "price_in_budget"]


def scorecard(wait_for=None, timeout: int = 120):
    """Every experiment on the dataset, newest first, with each score as "passed/checked".

    LangSmith takes a few seconds to index a new experiment's runs and scores. Pass the
    results of an experiment that just finished as `wait_for` to wait until it's complete.
    """
    import time

    if wait_for is None:
        return _scorecard()
    name = wait_for.experiment_name
    df = wait_for.to_pandas()
    expected_runs = len(df)
    expected_scores = int(df[[c for c in df.columns if c.removeprefix("feedback.") in SCORE_KEYS]].notna().sum().sum())
    deadline = time.time() + timeout
    while True:
        table = _scorecard()
        row = table[table["experiment"] == name]
        scored = sum(int(v.split("/")[1]) for v in row[SCORE_KEYS].iloc[0] if v) if len(row) else 0
        if (len(row) and row["runs"].iloc[0] >= expected_runs and scored >= expected_scores) or time.time() > deadline:
            return table
        time.sleep(5)


def _scorecard():
    import pandas as pd

    client = Client()
    dataset = client.read_dataset(dataset_name=DATASET)
    rows = []
    for project in client.list_projects(reference_dataset_id=dataset.id):
        run_ids = [r.id for r in client.list_runs(project_id=project.id, is_root=True)]
        totals = {key: [0.0, 0] for key in SCORE_KEYS}
        for feedback in client.list_feedback(run_ids=run_ids, feedback_key=SCORE_KEYS):
            if feedback.score is not None:
                totals[feedback.key][0] += feedback.score
                totals[feedback.key][1] += 1
        metadata = project.metadata or {}
        rows.append({
            "experiment": project.name,
            "prompt": metadata.get("prompt_version", ""),
            "kinds": ", ".join(metadata["kinds"]) if isinstance(metadata.get("kinds"), list) else "all",
            "created": f"{project.start_time:%Y-%m-%d %H:%M}",
            "runs": len(run_ids),
            **{key: f"{round(passed, 2):g}/{checked}" if checked else "" for key, (passed, checked) in totals.items()},
        })
    return pd.DataFrame(rows).sort_values("created", ascending=False, ignore_index=True)


def main(versions: list[str], repetitions: int) -> None:
    for version in versions:
        df = run_experiment(version, repetitions).to_pandas()
        scores = [c for c in df.columns if c.startswith("feedback.")]
        print(df[scores].mean(numeric_only=True).round(2).to_string(), "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--versions", nargs="+", default=["v1", "v2"], help="prompt tags to compare")
    parser.add_argument("--repetitions", type=int, default=1, help="runs per question per version")
    args = parser.parse_args()
    main(args.versions, args.repetitions)

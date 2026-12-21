"""Run the data-check evaluator on recent traces, and optionally save the scores to LangSmith.

    uv run python -m evaluators.run_on_traces [--limit 20]          # print only
    uv run python -m evaluators.run_on_traces [--limit 20] --post   # also save as feedback

Use --post when the online evaluator can't run (it needs LangSmith Sandboxes). Each
score is saved on its trace under the same feedback key the online evaluator uses,
with a comment saying why. Traces that already have data-check feedback are skipped,
so it's safe to re-run.

Uses the local Parquet files (data/parquet) unless THELOOK_DATA_DIR is set, so it
checks the same data the agent read.
"""

import argparse
import os

from ecommerce_assistant import config

os.environ.setdefault("THELOOK_DATA_DIR", str(config.PARQUET_DIR))

from langsmith import Client  # noqa: E402

from evaluators.data_check import _conversation, check  # noqa: E402

FEEDBACK_KEYS = ["price_accuracy", "order_facts_accuracy", "order_privacy",
                 "store_fact_correct", "store_fact_declined", "facts_checked"]
SOURCE = {"evaluator": "data_check", "runner": "evaluators.run_on_traces"}


def main(limit: int, post: bool) -> None:
    client = Client()
    runs = list(client.list_runs(project_name=os.getenv("LANGSMITH_PROJECT"), is_root=True, limit=limit))
    already = set()
    if post and runs:
        already = {f.run_id for f in client.list_feedback(run_ids=[r.id for r in runs], feedback_key=FEEDBACK_KEYS)}

    saved = skipped = 0
    for run in runs:
        run_dict = {"inputs": run.inputs, "outputs": run.outputs, "extra": run.extra}
        question, answer, _ = _conversation(run_dict)
        if not answer:
            continue
        results = check(run_dict)
        print(f"\nQ: {question[:100]}")
        print(f"A: {answer[:160].replace(chr(10), ' ')}")
        for r in results or [{"key": "(nothing to check)", "score": "", "comment": ""}]:
            print(f"   {r['key']:22} {r['score']!s:6} {r['comment']}")

        if not post:
            continue
        if run.id in already:
            skipped += 1
            continue
        for r in results:
            client.create_feedback(run.id, key=r["key"], score=r["score"], comment=r["comment"],
                                   source_info=SOURCE)
        client.create_feedback(run.id, key="facts_checked", score=sum(r["n"] for r in results),
                               source_info=SOURCE)
        saved += 1

    if post:
        print(f"\nSaved feedback on {saved} traces ({skipped} already had it).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=20, help="how many recent traces to check")
    parser.add_argument("--post", action="store_true", help="save the scores to LangSmith as feedback")
    args = parser.parse_args()
    main(args.limit, args.post)

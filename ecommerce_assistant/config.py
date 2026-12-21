"""Settings for the ecommerce assistant.

Everything here can be overridden with an environment variable (or a .env file)
so the same code runs locally, in notebooks, and in containers.
"""

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# The improving_evals folder (the project root)
ROOT = Path(__file__).resolve().parent.parent

# The local DuckDB database the tools read. Build it from the CSV export with:
#   uv run python -m ecommerce_assistant.setup_db
DB_PATH = Path(os.getenv("ECOM_DB_PATH", ROOT / "data" / "thelook.duckdb"))

# The theLook eCommerce CSV export the database is built from (one file per table, no extension).
CSV_DIR = Path(os.getenv("ECOM_CSV_DIR", ROOT.parent / "workhelio_demo_ecommerce_data"))

# Parquet copies of the tables, published to the Hugging Face bucket the evaluator reads:
#   uv run python -m ecommerce_assistant.setup_db parquet
#   hf buckets sync ./data/parquet hf://buckets/newadays/thelook_ecommerce
PARQUET_DIR = Path(os.getenv("ECOM_PARQUET_DIR", ROOT / "data" / "parquet"))
HF_BUCKET = os.getenv("ECOM_HF_BUCKET", "newadays/thelook_ecommerce")

# The customer the assistant is helping. Tools only read this customer's orders.
# 10019 has 4 orders covering the Complete, Shipped, Processing and Returned statuses.
USER_ID = int(os.getenv("ECOM_USER_ID", "10019"))

# Set ECOM_TODAY=YYYY-MM-DD to pin "today" so evals give the same answer every run.
TODAY = date.fromisoformat(os.getenv("ECOM_TODAY", date.today().isoformat()))

MODEL = os.getenv("ECOM_MODEL", "openai:gpt-5.5")

# Judges for product recommendations (evaluators/judges.py):
# an LLM-as-judge for "is this product suitable?" and a TypeSafe decision model for "is it in budget?"
# (needs TYPESAFE_API_KEY). jev-latest still points to 1.14, so the newest Jev is pinned.
JUDGE_MODEL = os.getenv("ECOM_JUDGE_MODEL", "openai:gpt-5.6-luna")
DECISION_MODEL = os.getenv("ECOM_DECISION_MODEL", "jev-1.16.0")

# Prompts are versioned in LangSmith (see prompts.py): one prompt, one tagged commit per version.
PROMPT_NAME = os.getenv("ECOM_PROMPT_NAME", "ecommerce-assistant")

# "langsmith" pulls the prompt by tag; "local" uses the copies in prompts.py (offline).
PROMPT_SOURCE = os.getenv("ECOM_PROMPT_SOURCE", "langsmith")

# The tag the default `agent` graph uses (v3 adds the store-wide get_sales_stats tool).
# Studio also exposes each version as its own graph, e.g. ecommerce_assistant_v1.
PROMPT_VERSION = os.getenv("ECOM_PROMPT_VERSION", "v3")

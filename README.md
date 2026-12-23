# Evals for Non-engineers

Understand generative AI agents, evals, and how they work, in 15 minutes.

This repo is the companion code for the Medium article [*Evals for Non-engineers*](https://medium.com/@gbenga-awodokun/evals-for-non-engineers-1888d8e212cb). Most eval tutorials are written by engineers and get deep into the weeds. This one is for analysts, product managers and anyone else who wants to understand how an AI agent is tested and improved, using a small, realistic example.

## The example: an eCommerce Assistant

Imagine an assistant for **theLook**, an online clothing store. It helps a signed-in customer with their orders and with finding products, and it answers questions about the store's overall sales.

The agent is a **prompt plus tools**:

| Part | What it is |
|---|---|
| Instructions (system prompt) | *"You are the eCommerce Assistant for theLook, an online clothing store. You help one signed-in customer with their own orders and with finding products..."* |
| `get_orders` | List the customer's own orders |
| `get_order_details` | Items, prices and shipping dates of one order |
| `search_products` | Search the catalog for products and prices |
| `check_stock` | Check whether a product is in stock, by distribution center |
| `get_sales_stats` *(added later)* | Rank categories, brands or departments by profit, revenue, items sold, returns or cancellations |

The data is the public [theLook eCommerce](https://console.cloud.google.com/marketplace/product/bigquery-public-data/thelook-ecommerce) dataset, stored locally in DuckDB. The tables are `orders`, `order_items`, `products`, `inventory_items` and `distribution_centers`.

## The basics: what is an eval?

An **evaluation (eval)** compares what you expected an AI agent to do with what it actually did. It's like software testing, with one difference: large language models are **non-deterministic**. Ask the same question twice and you get two slightly different answers. So you can't just check for one exact string. You need evals to take an agent from a demo to production.

In this repo, we ask the agent business questions and compare its answers with **SQL queries written by an analyst**.

## Three kinds of evaluator

### 1. Human review

Start by reading the results yourself. As an analyst, it was clear straight away that the first version of the agent gave wrong answers to store-wide questions like *"What is the most profitable product category?"*.

### 2. Code evaluator

Some answers are deterministic: a product's price is a number, and the most profitable category is a fact in the data. [`evaluators/data_check.py`](evaluators/data_check.py) checks the facts in each answer against the database:

| Feedback key | What it measures |
|---|---|
| `price_accuracy` | Share of `$` amounts in the answer that match a real price |
| `order_facts_accuracy` | Share of the orders mentioned whose status and dates are right |
| `order_privacy` | 0 if the answer mentions another customer's order, else 1 |
| `store_fact_correct` | For store-wide questions, 1 if the category or brand named is the right one |
| `store_fact_declined` | 1 if the agent declined to answer a store-wide question |
| `facts_checked` | How many facts were checked |

The file is self-contained, so you can paste it into a LangSmith code evaluator. It reads the same tables as the agent, from public Parquet files in the Hugging Face bucket [`newadays/thelook_ecommerce`](https://huggingface.co/buckets/newadays/thelook_ecommerce).

### 3. LLM as a judge, and decision models

Some qualities are a judgment call, like whether a recommended product suits the request. Human experts can review these, but not at scale. [`evaluators/judges.py`](evaluators/judges.py) scores product recommendations two ways:

- **`product_suitability`**: an **LLM-as-judge** (OpenAI GPT 5.6) decides whether each recommended product suits what the customer asked for. For example, winter calls for coats and hoodies, and a beach holiday calls for swimwear.
- **`price_in_budget`**: a **decision model** (TypeSafe Jev) decides whether each product's price is within $10 of the customer's budget. For clear yes/no questions like this, a decision model is cheaper than an LLM, and it returns a calibrated probability rather than generated text.

## Improving the agent: check the simplest layer first

When an eval fails, work up this hierarchy and fix the lowest layer that's broken before you touch the next one:

**Data → Prompt → Tools & workflow → Model → Hyperparameters**

| Layer | The question to ask |
|---|---|
| Data quality | Does the agent have the right information? |
| Prompting | Are the instructions clear enough? |
| Tools & workflow | Can the agent act correctly, and in the right order? |
| Model | Is the model capable enough for the task? |
| Hyperparameters | Do settings like temperature materially change the behavior? |

How each layer played out in this project:

**Data.** Before blaming the prompt, confirm the answer exists in the data. These are the analyst's reference queries:

```sql
-- Most profitable product category  ->  Outerwear & Coats, 552027.87
SELECT
    p.category,
    ROUND(SUM(oi.sale_price - ii.cost), 2) AS profit
FROM order_items AS oi
JOIN products        AS p  ON p.id  = oi.product_id
JOIN inventory_items AS ii ON ii.id = oi.inventory_item_id
WHERE oi.status NOT IN ('Cancelled', 'Returned')
  AND p.category IS NOT NULL
GROUP BY p.category
ORDER BY profit DESC
LIMIT 1;

-- Most cancelled product category  ->  Intimates, 2038
SELECT
    p.category,
    COUNT(*) AS cancellations
FROM order_items AS oi
JOIN products AS p ON p.id = oi.product_id
WHERE oi.status = 'Cancelled'
  AND p.category IS NOT NULL
GROUP BY p.category
ORDER BY cancellations DESC
LIMIT 1;
```

**Prompt.** The system prompt went through three versions. Each one is a tagged commit of the LangSmith prompt `ecommerce-assistant`, and the seed copies are kept in [`ecommerce_assistant/prompts.py`](ecommerce_assistant/prompts.py):

| Version | Change |
|---|---|
| v1 | Original prompt, the baseline |
| v2 | Separates store-wide questions from the customer's own orders, improves price lookups, and has the assistant introduce itself |
| v3 | Answers store-wide questions with the new `get_sales_stats` tool, giving the figure and its definition instead of declining |

**Tools.** Prompt changes alone didn't fix store-wide questions, because the agent had no tool that could see store-wide sales. Adding `get_sales_stats` was the next layer up.

**Model.** Changing the model affects latency, cost and quality. A common approach is to *cascade down* from the biggest model to smaller, cheaper ones that still pass. The project started on GPT 5.6, and GPT 5.5 proved good enough, so the agent uses GPT 5.5.

**Hyperparameters.** Settings like temperature come last. A lower temperature gives more deterministic output.

## Eval-driven development

1. **Define success.** Write business questions, with reference answers from SQL.
2. **Run the agent.** Ask every test question and record the answers.
3. **Evaluate.** Use human review, code checks and LLM judges.
4. **Find the failures.** Check the simplest layer first: data → prompt → tools → model.
5. **Improve.** Change one thing, then run the evals again.

Repeat until the evals pass.

---

## Run it yourself

### Prerequisites

- Python 3.10+ and [uv](https://docs.astral.sh/uv/)
- An OpenAI API key, for the agent and the LLM judge
- A [LangSmith](https://smith.langchain.com) API key, for prompts, tracing and experiments
- A [TypeSafe](https://typesafe.ai) API key, for the `price_in_budget` decision model (optional)

### Setup

```bash
uv sync
cp .env.example .env   # then fill in your keys
```

`.env`:

```
OPENAI_API_KEY=
TYPESAFE_API_KEY=
LANGSMITH_API_KEY=
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=ecommerce-assistant
```

### Build the database

The agent reads `data/thelook.duckdb`, which is built from the theLook CSV export:

```bash
ECOM_CSV_DIR=/path/to/thelook_csv_export uv run python -m ecommerce_assistant.setup_db
```

To refresh the Parquet copies that the evaluator reads, export them and sync them to the Hugging Face bucket:

```bash
uv run python -m ecommerce_assistant.setup_db parquet
hf buckets sync ./data/parquet hf://buckets/newadays/thelook_ecommerce
```

### Push the prompt versions to LangSmith (once)

```bash
uv run python -m ecommerce_assistant.prompts push
```

To work offline without LangSmith prompts, set `ECOM_PROMPT_SOURCE=local`.

### Chat with the agent

```bash
uv run langgraph dev
```

LangGraph Studio opens with one graph per prompt version: `ecommerce_assistant` (v3 by default), plus `ecommerce_assistant_v1`, `_v2` and `_v3`.

### Run the evals

```bash
# Compare prompt versions as LangSmith experiments (each run calls OpenAI)
uv run python -m evaluators.experiment --versions v1 v2 v3 --repetitions 3

# Score recent traces with the code evaluator (add --post to save the scores to LangSmith)
uv run python -m evaluators.run_on_traces --limit 20

# Unit tests
uv run pytest
```

`evaluators.experiment` creates the LangSmith dataset `ecommerce-assistant-evals` and runs each prompt version on it. It scores every answer with the code evaluator, and every recommendation with the judges. To compare versions side by side, open the dataset in LangSmith and select the experiments.

### Configuration

Every setting in [`ecommerce_assistant/config.py`](ecommerce_assistant/config.py) can be overridden with an environment variable:

| Variable | Default | Purpose |
|---|---|---|
| `ECOM_MODEL` | `openai:gpt-5.5` | The agent's model |
| `ECOM_JUDGE_MODEL` | `openai:gpt-5.6-luna` | The LLM-as-judge |
| `ECOM_DECISION_MODEL` | `jev-1.16.0` | The TypeSafe decision model |
| `ECOM_PROMPT_VERSION` | `v3` | The prompt version the default graph uses |
| `ECOM_PROMPT_SOURCE` | `langsmith` | `local` uses the prompt copies in `prompts.py` |
| `ECOM_USER_ID` | `10019` | The signed-in customer |
| `ECOM_TODAY` | today | Pins "today" so evals give the same answer every run |
| `ECOM_DB_PATH` | `data/thelook.duckdb` | The local database |

## Project layout

```
ecommerce_assistant/   the agent: prompt loading, tools, database access, config
evaluators/            data_check (code), judges (LLM + decision model), experiment runner
tests/                 tests for the get_sales_stats tool
data/                  thelook.duckdb and Parquet exports
notebook.ipynb         walkthrough notebook
langgraph.json         graphs for LangGraph Studio
```

## Credits

- Hierarchy of improvements: Hamel Husain, illustration by Laurie Voss
- Header illustration: Macrovector on Freepik.com
- theLook eCommerce overview: Chisom Nnamani

Happy evaling!

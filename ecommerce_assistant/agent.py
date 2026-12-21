"""The eCommerce Assistant agent. It answers questions from the local theLook eCommerce database.

The system prompt is loaded from LangSmith by tag (see prompts.py), and one graph
is built per version so experiments can compare them:
- agent_v1, agent_v2, agent_v3: a fixed prompt version each
- agent: the version set by ECOM_PROMPT_VERSION (default v3)

Each version also has its own tool set: v1 and v2 keep the original four tools so
their results stay comparable with earlier experiments; v3 on adds get_sales_stats.
"""

from langchain.agents import create_agent

from ecommerce_assistant import config
from ecommerce_assistant.prompts import load_prompt
from ecommerce_assistant.tools import BASE_TOOLS, TOOLS, Context

# Prompt versions written before get_sales_stats existed
BASE_TOOL_VERSIONS = {"v1", "v2"}


def tools_for(version: str) -> list:
    return BASE_TOOLS if version in BASE_TOOL_VERSIONS else TOOLS


def build_agent(version: str):
    """Build the agent with one prompt version (a LangSmith tag such as v1, v2 or v3)."""
    system_prompt, prompt_info = load_prompt(version)
    tools = tools_for(version)
    agent = create_agent(
        model=config.MODEL,
        tools=tools,
        system_prompt=system_prompt,
        context_schema=Context,
    )
    # Tag every run with the prompt version, where it came from, its LangSmith commit, and the tools
    return agent.with_config({"metadata": {**prompt_info, "tools": [t.name for t in tools]}})


agent_v1 = build_agent("v1")
agent_v2 = build_agent("v2")
agent_v3 = build_agent("v3")
agent = build_agent(config.PROMPT_VERSION)

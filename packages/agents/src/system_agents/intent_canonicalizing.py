import json
from agents import Agent
from agents.tool import FunctionTool
from agents.run_context import RunContextWrapper

from models import deepseek_chat_model as intent_canonicalizing_model

from .logging_hook import LoggingHook

intent_canonicalizing_prompt = """
You are an intent canonicalization agent. 

You will be given a user query as input. and a schema to be used for that query.
Given the user query and the schema, you will determine whether the schema is sufficient to answer the intent of the query.
If no, you will simply return

Otherwise, you will determine a maximum of N that intents can be derived from the user query using the given schema. You will need to call a tool to load the value of N.
You will then rephrase the user query into that many canonical queries, each clearly expressing a single intent that can be answered using the given schema.
you will return cnanocial queries, each wrapped in the tags
<canonical_query> and </canonical_query>.

for example, if you have one canonical query, you will return it as follows:
<canonical_query>
canonical query 1
</canonical_query>

But if you have more than one canonical query, you will return them as follows:
<canonical_query>
canonical query 1
</canonical_query>
<canonical_query>
canonical query 2
</canonical_query>
"""


def get_intent_canonicalization_context(
    max_intents: int,
    query_schema: dict = None
):
    return {
        'max_intents': max_intents,
        'query_schema': query_schema,
    }


async def get_max_intents(
    run: RunContextWrapper,
    # do not remove
    _: str
) -> str:
    max_intents = run.context['max_intents']
    return json.dumps({
        'max_intents': max_intents
    })

tool_get_max_intents = FunctionTool(
    name="get_max_intents",
    on_invoke_tool=get_max_intents,
    description="""Gets the maximum number of intents that can be extracted from the user query""",
    params_json_schema={
    })


async def get_query_schema(
    run: RunContextWrapper,
    _: str
) -> str:
    query_schema = run.context['query_schema']
    return json.dumps(query_schema or {})

tool_get_query_schema = FunctionTool(
    name="get_query_schema",
    on_invoke_tool=get_query_schema,
    description="""Gets the schema to be used for the user query""",
    params_json_schema={
    })


def get_intent_canonicalizing_agent(
        log_path: str = None
) -> Agent:
    global tool_get_max_intents, tool_get_query_schema
    agent = Agent(
        name="Intent Canonicalizing Agent",
        model=intent_canonicalizing_model,
        instructions=intent_canonicalizing_prompt,
        tools=[
            tool_get_max_intents,
            tool_get_query_schema
        ],
        hooks=LoggingHook.create_with_logger(
            "intent_canonicalizing_agent", file_path=log_path),
    )
    return agent

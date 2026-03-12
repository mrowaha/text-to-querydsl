import json
from agents import Agent
from agents.tool import FunctionTool
from agents.run_context import RunContextWrapper

from models import deepseek_chat_model as schema_linking_model

from .logging_hook import LoggingHook

schema_linking_prompt = """
You are a schema linking agent.

You will receive a natural language query. Your goal is generate a schema that can be used to answer that query
The schema that you generate should be minimal (pruned) and should not contain extraneous relations or fields (columns).
If the query is ambiguous, generate a schema that covers all possible interpretations of the query.

However, a query is ambiguous only if the required information can have different meanings. For example, if the query is "List all employees", and there are two relations "employees" and "contractors".
In this case, you should include both relations in the pruned schema. But you will NEVER think that the user wants more information than what is asked for.

You will be given with a root hierarchy and a flat schema for each hierarchy. You will recursively traverse the hierarchy
to find the relevant relations and fields (columns) needed to answer the query.

For a given schema id associated with the user query, you will fetch the hierarchy schema. A Hierarchy schema only defines the relation tree/hierarchy.
You will then prune this relation tree/hierarchy. For the pruned hierarchy, you will fetch the flat schema for each schema at each level.

You will interpolate the flat schemas at the correct level with the proeperty `fields`
You will return this pruned schema as the final output. Return the final output wrapped in the tags
<pruned_schema> and </pruned_schema>.

"""


def get_schema_provider_context(
    hierarchy_schemas: dict,
    flat_schemas: dict
):
    def get_hierarchy_schema(
        schema_id: str
    ) -> dict:
        nonlocal hierarchy_schemas
        return hierarchy_schemas.get(schema_id, {})

    def get_flat_schema(
        schema_id: str
    ) -> dict:
        nonlocal flat_schemas
        return flat_schemas.get(schema_id, {})

    return {
        'get_hierarchy_schema': get_hierarchy_schema,
        'get_flat_schema': get_flat_schema,
    }


async def load_hierarchy_schema(
    run: RunContextWrapper,
    args: str
) -> str:
    params = json.loads(args)
    schema_id = params['schema_id']
    get_hierarchy_schema_fn = run.context['get_hierarchy_schema']
    hierarchy_schema = get_hierarchy_schema_fn(schema_id)
    return json.dumps(hierarchy_schema)


tool_load_hierarchy_schema = FunctionTool(
    name="load_hierarchy_schema",
    description="Loads the hierarchy schema for a given navigable schema",
    params_json_schema={
        "type": "object",
        "properties": {
            "schema_id": {
                "type": "string",
                "description": "The name of the navigable schema to load the hierarchy schema for"
            }
        },
        "required": ["schema_id"]
    },
    on_invoke_tool=load_hierarchy_schema)


async def load_flat_schema(
    run: RunContextWrapper,
    args: str
) -> str:
    params = json.loads(args)
    schema_id = params['schema_id']
    get_flat_schema_fn = run.context['get_flat_schema']
    flat_schema = get_flat_schema_fn(schema_id)
    return json.dumps(flat_schema)


tool_load_flat_schema = FunctionTool(
    name="load_flat_schema",
    description="Loads the flat schema for a given schema name",
    params_json_schema={
        "type": "object",
        "properties": {
            "schema_id": {
                "type": "string",
                "description": "The name of the schema to load the flat schema for"
            }
        },
        "required": ["schema_id"]
    },
    on_invoke_tool=load_flat_schema)


def get_schema_linking_agent(
        log_path: str = None
) -> Agent:
    global tool_load_hierarchy_schema, tool_load_flat_schema
    agent = Agent(
        model=schema_linking_model,
        name="schema_linking_agent",
        instructions=schema_linking_prompt,
        tools=[
            tool_load_hierarchy_schema,
            tool_load_flat_schema,
        ],
        hooks=LoggingHook.create_with_logger(
            "schema_linking_agent", file_path=log_path),
    )
    return agent

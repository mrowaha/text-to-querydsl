import asyncio

import re
import json
from typing import Tuple, Iterator, Dict, Any
import argparse
from pathlib import Path
import datetime

from agents import Runner
from openai.types.responses.response_input_item_param import Message
from openai.types.responses import ResponseTextDeltaEvent

from system_agents.schema_linking import (
    get_schema_linking_agent,
    get_schema_provider_context
)
from dataset import file_names
from . import arg


def load_datasets(dataset_dir: Path) -> Tuple[dict, dict, str]:

    all_flat_schemas: dict = {}
    all_hierarchy_schemas: dict = {}
    root_hierarchy_schema_id = None

    seen_uuids = set()
    schema_file = dataset_dir / file_names.schema

    if not schema_file.exists():
        raise FileNotFoundError(
            f"Missing {file_names.schema} in {dataset_dir}")

    with schema_file.open() as f:
        schema = json.load(f)
        if not isinstance(schema, dict):
            raise TypeError(
                f"{schema_file} must contain a JSON object")
        uuids = schema.keys()
        for uuid in uuids:
            if uuid in seen_uuids:
                raise ValueError(
                    f"Duplicate schema UUID {uuid} found in {schema_file}")
            seen_uuids.add(uuid)

        # get root hierarchy schema
        root_schema = None
        for schema_id, schema in schema.items():
            if schema.get("root", False):
                root_schema = schema
                root_hierarchy_schema_id = schema_id
                assert "hierarchy" in root_schema, \
                    f"Root schema must contain 'hierarchy' property in {schema_file}"
                all_hierarchy_schemas[schema_id] = root_schema["hierarchy"]
                del root_schema["hierarchy"]
                del root_schema["root"]

            all_flat_schemas[schema_id] = schema

        if root_schema is None:
            raise ValueError(
                f"No root schema found in {schema_file}")

    return all_flat_schemas, all_hierarchy_schemas, root_hierarchy_schema_id


def query_generator(dataset_dir: Path, root_schema_id: str) -> Iterator[Dict[str, Any]]:
    with open(dataset_dir / file_names.queries, "r", encoding="utf-8") as f:
        data = json.load(f)

    for query_id, query_obj in data.items():
        yield {
            "id": query_id,
            **query_obj,
            "query": f"hierarchy-schema-id: {root_schema_id}\n" + query_obj['query'],
        }


async def main(
    *,
    dataset_dir: Path,
):
    flat_schemas, hierarchy_schemas, root_hierarchy_schema_id = load_datasets(
        dataset_dir)

    pruned_schemas = {}
    logs_dir = dataset_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    schema_linking_agent = get_schema_linking_agent(
        logs_dir /
        f"schema_linking_agent_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    for query_obj in query_generator(dataset_dir, root_hierarchy_schema_id):
        print(
            f"Processing query id={query_obj['id']}, query={query_obj['query']}")
        result = Runner.run_streamed(
            input=[
                Message(
                    role="user",
                    type="message",
                    content=[
                        {
                            'text': query_obj['query'],
                            'type': 'input_text'
                        }
                    ]
                )
            ],
            starting_agent=schema_linking_agent,
            context=get_schema_provider_context(
                hierarchy_schemas,
                flat_schemas
            ),
            max_turns=50
        )

        # print("=== Run starting ===\n\n")
        async for event in result.stream_events():
            pass
        #     if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
        #         print(event.data.delta, end="", flush=True)
        #     elif event.type == "agent_updated_stream_event":
        #         print(f"Agent updated: {event.new_agent.name}")
        #     elif event.type == "run_item_stream_event":
        #         if event.item.type == "tool_call_item":
        #             tool_call = event.item.raw_item
        #             if tool_call.type == 'function_call':
        #                 tool_name = tool_call.name
        #                 tool_args = tool_call.arguments
        #                 print(
        #                     f"\n-- Tool called: {tool_name}, args: {tool_args}")
        #         elif event.item.type == "tool_call_output_item":
        #             print(f"-- Tool output: {event.item.output}")
        # print("\n\n=== Run complete ===")

        final_output = result.final_output_as(str)
        match = re.search(r"<pruned_schema>(.*?)</pruned_schema>",
                          final_output, re.DOTALL)

        if match:
            pruned_schema_str = match.group(1).strip()
            try:
                pruned_schema = json.loads(pruned_schema_str)
                pruned_schemas[query_obj['id']] = pruned_schema
            except json.JSONDecodeError:
                raise ValueError(
                    f"Failed to parse pruned schema JSON for query id={query_obj['id']}")
        else:
            raise ValueError(
                f"Pruned schema tags not found in output for query id={query_obj['id']}")

        # brief pause between queries to avoid rate limits
        await asyncio.sleep(5)

    output_file = dataset_dir / file_names.prune_results
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(pruned_schemas, f, indent=2)
    print(f"Pruned schemas written to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Schema Linker Agent")
    parser.add_argument(
        "--dataset",
        type=arg.dir,
        required=True,
        help="Path to the dataset directory"
    )
    args = parser.parse_args()
    asyncio.run(main(
        dataset_dir=args.dataset,
    ))

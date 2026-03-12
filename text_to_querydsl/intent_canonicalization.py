import asyncio

import re
from typing import Iterator, Dict, Any
import json
import argparse
from pathlib import Path
import datetime

from agents import Runner
from openai.types.responses.response_input_item_param import Message
from openai.types.responses import ResponseTextDeltaEvent

from system_agents import (
    get_intent_canonicalizing_agent,
    get_intent_canonicalization_context
)

from dataset import file_names


from . import arg


def load_datasets(dataset_dir: Path):
    schema_file = dataset_dir / file_names.prune_results
    if not schema_file.exists():
        raise FileNotFoundError(
            f"Missing {file_names.prune_results} in {dataset_dir}")

    with schema_file.open() as f:
        schema = json.load(f)
    return schema


def query_generator(dataset_dir: Path) -> Iterator[Dict[str, Any]]:
    with open(dataset_dir / file_names.queries, "r", encoding="utf-8") as f:
        data = json.load(f)

    for query_id, query_obj in data.items():
        yield {
            "id": query_id,
            **query_obj
        }


async def main(
    *, dataset: Path
):
    schema = load_datasets(dataset)

    intents = {}
    logs_dir = dataset / "logs"
    logs_dir.mkdir(exist_ok=True)
    intent_canonicalizing_agent = get_intent_canonicalizing_agent(
        logs_dir /
        f"intent_canonicalizing_agent_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    for query_obj in query_generator(dataset):
        print(
            f"Processing query id={query_obj['id']}, query={query_obj['query']}")

        query_schema = schema.get(query_obj['id'], {})
        result = Runner.run_streamed(
            input=[
                Message(
                    role="user",
                    type="message",
                    content=[
                        {
                            'text': f"""
{query_obj['query']}
<output of schema linking describing ambuigities if any>
The query is ambiguous in one sense: "shipped from Germany" could mean:
1. Orders that were physically shipped from Germany (shipping origin)
2. Orders shipped to customers in Germany (shipping destination)
For the query "Show me orders shipped from Germany", we need:
Order schema (to get order information and shippingAddress)
Customer schema (potentially, if we need customer information or if shipping is based on customer location)
                            """,
                            'type': 'input_text'
                        }
                    ]
                )
            ],
            starting_agent=intent_canonicalizing_agent,
            context=get_intent_canonicalization_context(
                5,
                query_schema
            ),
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
        matches = re.findall(
            r"<canonical_query>(.*?)</canonical_query>", final_output, re.DOTALL)
        intents[query_obj['id']] = [match.strip() for match in matches]
        await asyncio.sleep(5)

    output_file = dataset / file_names.intents
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(intents, f, indent=2)
    print(f"Canonical intents written to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Intent Canonicalization Agent"
    )
    parser.add_argument(
        "--dataset",
        type=arg.dir,
        required=True,
        help="Path to the dataset directory containing queries.json",
    )

    args = parser.parse_args()

    asyncio.run(
        main(
            dataset=args.dataset,
        )
    )

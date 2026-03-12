import asyncio
import re
from typing import Iterator, Dict, Any
import json
from pathlib import Path
import datetime

from agents import Runner
from openai.types.responses.response_input_item_param import Message
from openai.types.responses import ResponseTextDeltaEvent

from system_agents import (
    get_query_generation_agent,
    get_query_generation_context
)

from dataset import file_names


def load_datasets(dataset_dir: Path):
    schema_file = dataset_dir / file_names.prune_results
    intents_file = dataset_dir / file_names.intents

    if not schema_file.exists():
        raise FileNotFoundError(
            f"Missing {file_names.prune_results} in {dataset_dir}")

    if not intents_file.exists():
        raise FileNotFoundError(
            f"Missing {file_names.intents} in {dataset_dir}")
    with schema_file.open() as f:
        schema = json.load(f)

    with intents_file.open() as f:
        intents = json.load(f)

    return schema, intents


def query_generator(dataset_dir: Path) -> Iterator[Dict[str, Any]]:
    with open(dataset_dir / file_names.queries, "r", encoding="utf-8") as f:
        data = json.load(f)

    for query_id, query_obj in data.items():
        yield {
            "id": query_id,
            **query_obj
        }


async def main(
        *,
        dataset: Path
):
    schema, intents = load_datasets(dataset)

    queries = {}
    logs_dir = dataset / "logs"
    logs_dir.mkdir(exist_ok=True)

    query_agent = get_query_generation_agent(
        logs_dir /
        f"querydsl_generation_agent_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    for query_obj in query_generator(dataset):
        print(
            f"Processing query id={query_obj['id']}, query={query_obj['query']}")

        query_schema = schema.get(query_obj['id'], {})
        canonical_intents = intents.get(query_obj['id'], [])
        canonical_queries = []
        for idx, canonical_intent in enumerate(canonical_intents):
            print(f"  Canonical intent {idx + 1}: {canonical_intent}")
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
                starting_agent=query_agent,
                context=get_query_generation_context(
                    query_schema,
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
            match = re.search(r"<querydsl>(.*?)</querydsl>",
                              final_output, re.DOTALL)
            if match:
                canonical_query = match.group(1).strip()
                canonical_queries.append(canonical_query)
                print(
                    f"\nExtracted QueryDSL for canonical intent {idx + 1}:\n{canonical_query}\n")
            else:
                print(
                    f"[ERROR] Could not find QueryDSL in the output for canonical intent {idx + 1}")

        queries[query_obj['id']] = {
            "original_query": query_obj['query'],
            "canonical_intents": canonical_intents,
            "canonical_queries": canonical_queries
        }

    output_file = dataset / file_names.generated
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(queries, f, indent=2)
    print(f"Wrote queries with schema to {output_file}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to the dataset directory containing queries.json, pruned_schemas.json, and canonical_intents.json"
    )
    args = parser.parse_args()

    asyncio.run(main(dataset=args.dataset))

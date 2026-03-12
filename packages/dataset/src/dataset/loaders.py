from pathlib import Path
import json

from .files import file_names


def get_dataset_entries(
    dataset_dir: Path,
):
    dataset_entries = [
        d for d in dataset_dir.iterdir()
        if d.is_dir()
    ]
    return dataset_entries


def get_dataset_query_key(
        dataset_entry: Path,
        query_id: str
) -> str:
    return f"{dataset_entry.name}_{query_id}"


def load_pruned_schemas(
    dataset_dir: Path,
    *,
    evaluted: bool = True
) -> tuple[dict, dict]:
    gt_schema = {}
    eval_schema = {}

    for dataset_entry in get_dataset_entries(dataset_dir):
        gt_pruned_schema_path = dataset_entry / file_names.queries
        with open(gt_pruned_schema_path, "r") as f:
            pruned_schema = json.load(f)
            for query_id, query_pruned_schema in pruned_schema.items():
                if "pruned_schema" not in query_pruned_schema:
                    raise ValueError(
                        f"Missing 'pruned_schema' in query {query_id}, dataset {dataset_entry.name} "
                        f"of {gt_pruned_schema_path}"
                    )
                gt_schema[get_dataset_query_key(
                    dataset_entry, query_id)] = query_pruned_schema["pruned_schema"]

        if not evaluted:
            continue

        eval_schema_path = dataset_entry / file_names.prune_results
        if not eval_schema_path.exists():
            raise FileNotFoundError(
                f"Evaluation pruned schema file not found: {eval_schema_path}"
            )
        with open(eval_schema_path, "r") as f:
            eval_data = json.load(f)
            for query_id, query_predicted_schema in eval_data.items():
                eval_schema[get_dataset_query_key(
                    dataset_entry, query_id)] = query_predicted_schema
    return gt_schema, eval_schema


def load_evaluated_intents(
    dataset_dir: Path
):
    evaluated_intents = {}

    for dataset_entry in get_dataset_entries(dataset_dir):
        intents_path = dataset_entry / file_names.intents
        if not intents_path.exists():
            raise FileNotFoundError(
                f"Evaluated intents file not found: {intents_path}"
            )
        with open(intents_path, "r") as f:
            intents_data = json.load(f)
            for query_id, query_intents in intents_data.items():
                evaluated_intents[get_dataset_query_key(
                    dataset_entry, query_id)] = query_intents
    return evaluated_intents


def load_querydsls(
        dataset_dir: Path,
        *,
        evaluated: bool = True
) -> tuple[dict, dict[str, list]]:
    gt_querydsls = {}
    eval_querydsls = {}

    for dataset_entry in get_dataset_entries(dataset_dir):
        queries_file = dataset_entry / file_names.queries
        with open(queries_file, "r") as f:
            queries_data = json.load(f)
            for query_id, query_obj in queries_data.items():
                if "query_dsl" not in query_obj:
                    raise ValueError(f"Missing query_dsl for query {query_id}")
                gt_querydsls[get_dataset_query_key(
                    dataset_entry, query_id)] = query_obj["query_dsl"]

        if not evaluated:
            continue

        generated_file = dataset_entry / file_names.generated
        if not generated_file.exists():
            raise FileNotFoundError(
                f"Generated queries file not found: {generated_file}"
            )
        with open(generated_file, "r") as f:
            generated_data = json.load(f)
            for query_id, query_obj in generated_data.items():
                if "canonical_queries" not in query_obj:
                    raise ValueError(
                        f"Missing generated_query_dsl for query {query_id}")
                for gen_query in query_obj["canonical_queries"]:
                    if type(gen_query) == str:
                        gen_query = json.loads(gen_query)
                    key = get_dataset_query_key(
                        dataset_entry, query_id)
                    if key not in eval_querydsls:
                        eval_querydsls[key] = []
                    eval_querydsls[key].append(gen_query)

    return gt_querydsls, eval_querydsls


def load_schemas(
        dataset_dir: Path,
) -> dict:
    schemas = {}

    for dataset_entry in get_dataset_entries(dataset_dir):
        schema_path = dataset_entry / file_names.schema
        with open(schema_path, "r") as f:
            schema_data = json.load(f)
            schemas[dataset_entry.name] = list(
                schema_data.values())
    return schemas


def parse_schema_into_hierarchy_and_flat(schemas: list) -> dict | None:
    hierarchy_schema = []
    flat_schema = []

    for schema in schemas:
        flat_schema.append(schema)
        if schema.get("root", False):
            root_schema = schema.get("hierarchy", {})
            hierarchy_schema.append(root_schema)

    if len(hierarchy_schema) == 0:
        raise ValueError("No root schema found in the provided schema data")

    return hierarchy_schema, flat_schema

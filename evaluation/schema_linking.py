from pathlib import Path

from querydsl import QueryDslSchema
from dataset import load_pruned_schemas


DATASETS_DIR = Path("dataset")


def hierarchy_precision_recall(gt_schema: QueryDslSchema, eval_schema: QueryDslSchema):
    gt_paths = gt_schema.get_flattened_hierarchy_paths()
    eval_paths = eval_schema.get_flattened_hierarchy_paths()

    intersection = gt_paths & eval_paths

    recall = len(intersection) / len(gt_paths) if gt_paths else 1.0
    precision = len(intersection) / len(eval_paths) if eval_paths else 1.0

    return {
        "hierarchy_recall": recall,
        "hierarchy_precision": precision,
        "gt_paths": gt_paths,
        "eval_paths": eval_paths,
        "matched_paths": intersection
    }


def flat_schema_precision_recall(gt_schema: QueryDslSchema, eval_schema: QueryDslSchema):
    gt_fields = gt_schema.get_flattened_fields()
    eval_fields = eval_schema.get_flattened_fields()

    intersection = gt_fields & eval_fields

    recall = len(intersection) / len(gt_fields) if gt_fields else 1.0
    precision = len(intersection) / len(eval_fields) if eval_fields else 1.0

    return {
        "flat_recall": recall,
        "flat_precision": precision,
        "gt_fields": gt_fields,
        "eval_fields": eval_fields,
        "matched_fields": intersection
    }


def evaluate_schema_pair(gt_schema: QueryDslSchema, eval_schema: QueryDslSchema):
    hierarchy_metrics = hierarchy_precision_recall(gt_schema, eval_schema)
    flat_metrics = flat_schema_precision_recall(gt_schema, eval_schema)

    return {
        **hierarchy_metrics,
        **flat_metrics
    }


def batch_evaluate_schemas(gt_schemas, eval_schemas):
    results = []

    for qid, gt_entry in gt_schemas.items():
        if qid not in eval_schemas:
            continue

        metrics = evaluate_schema_pair(
            QueryDslSchema(gt_entry),
            QueryDslSchema(eval_schemas[qid])
        )
        results.append(metrics)
    if not results:
        return {}

    def avg(key):
        return sum(r[key] for r in results) / len(results)

    return {
        "hierarchy_recall": avg("hierarchy_recall"),
        "hierarchy_precision": avg("hierarchy_precision"),
        "flat_recall": avg("flat_recall"),
        "flat_precision": avg("flat_precision"),
        "num_queries": len(results)
    }


def main():
    global DATASETS_DIR

    gt_schema, eval_schema = load_pruned_schemas(
        DATASETS_DIR, evaluted=True)

    gt_keys = set(gt_schema.keys())
    eval_keys = set(eval_schema.keys())
    if gt_keys != eval_keys:
        missing_in_eval = gt_keys - eval_keys
        missing_in_gt = eval_keys - gt_keys
        raise ValueError(
            f"Mismatch in schema keys between ground truth and evaluation.\n"
            f"Missing in eval: {missing_in_eval}\n"
            f"Missing in gt: {missing_in_gt}"
        )

    results = batch_evaluate_schemas(gt_schema, eval_schema)
    print("=== Schema Linking Evaluation ===")
    print(results)
    print("=================================")


if __name__ == "__main__":
    main()

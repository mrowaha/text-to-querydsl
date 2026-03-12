from typing import Dict, List
from pathlib import Path
from collections import Counter

from querydsl import QueryDslConstraintExtractor, Constraint
from dataset import load_evaluated_intents, load_querydsls

DATASETS_DIR = Path("dataset")


def get_intents_frequency(
    data: Dict[str, Dict],
) -> Counter:
    freq = Counter()
    for _, intents in data.items():
        freq[len(intents)] += 1

    return freq


def f1(pred_constraints, gold_constraints):
    Cp = set(pred_constraints)
    Cg = set(gold_constraints)

    if not Cp and not Cg:
        return 1.0
    if not Cp or not Cg:
        return 0.0

    inter = Cp & Cg
    precision = len(inter) / len(Cp)
    recall = len(inter) / len(Cg)

    return (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )


def evaluate_query_constraints(
    ground_truth: List[Constraint],
    generated: List[List[Constraint]]
):

    if not generated:
        return {
            "best_f1": 0.0,
            "num_generated": 0,
            "matched": False,
        }

    f1_scores = [
        f1(gen, ground_truth)
        for gen in generated
    ]

    best_f1 = max(f1_scores)

    return {
        "best_f1": best_f1,
        "num_generated": len(generated),
        "matched": best_f1 > 0.0,
        "exact_match": best_f1 == 1.0,
    }


def evaluate_batch(
    prepared_queries,
    generated_queries,
    invalid_generated_queries
):

    total = 0
    matched = 0
    exact = 0
    f1_sum = 0.0
    missing = 0
    invalid = 0

    for key, gold_constraints in prepared_queries.items():
        total += 1

        gen_constraints = generated_queries.get(key, [])
        invalid_count = len(invalid_generated_queries.get(key, []))
        invalid += invalid_count

        if not gen_constraints:
            missing += 1
            continue

        eval_result = evaluate_query_constraints(
            gold_constraints,
            gen_constraints
        )

        f1_sum += eval_result["best_f1"]
        matched += int(eval_result["matched"])
        exact += int(eval_result["exact_match"])

    return {
        "num_queries": total,
        "coverage": matched / total if total else 0.0,
        "exact_match_rate": exact / total if total else 0.0,
        "mean_best_f1": f1_sum / total if total else 0.0,
        "missing_generation_rate": missing / total if total else 0.0,
        "invalid_generation_count": invalid,
    }


def main():
    global DATASETS_DIR
    intents_per_query = load_evaluated_intents(
        DATASETS_DIR)
    intent_counts = get_intents_frequency(
        intents_per_query)

    gt_queries, eval_queries = load_querydsls(
        DATASETS_DIR)
    prepared_queries = {}
    for qid, canonical_queries in gt_queries.items():
        extractor = QueryDslConstraintExtractor(
            query_dsl=canonical_queries
        )
        constraints = extractor.extract()
        prepared_queries[qid] = sorted(constraints)

    generated_queries = {}
    invalid_generated_queries = {}
    for qid, canonical_queries in eval_queries.items():
        for gen_query in canonical_queries:
            try:
                extractor = QueryDslConstraintExtractor(
                    query_dsl=gen_query
                )
                constraints = extractor.extract()
                if qid not in generated_queries:
                    generated_queries[qid] = []
                generated_queries[qid].append(sorted(constraints))
            except Exception:
                # failed to walk the generated querydsl because of invalid structure
                if qid not in invalid_generated_queries:
                    invalid_generated_queries[qid] = []
                invalid_generated_queries[qid].append(gen_query)

    print("=== QueryDSL Generation Evaluation ===")
    print(f"Valid generated queries: {len(generated_queries)}")
    print(f"Invalid generated queries: {len(invalid_generated_queries)}")
    print(f"Intents frequency: {intent_counts}")
    results = evaluate_batch(
        prepared_queries,
        generated_queries,
        invalid_generated_queries
    )
    print(results)
    print("=================================")


if __name__ == "__main__":
    main()

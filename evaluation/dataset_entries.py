from collections import Counter
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
from dataset import load_pruned_schemas, load_schemas, parse_schema_into_hierarchy_and_flat

DATASETS_DIR = Path("dataset")


def compute_max_depth(schema_node, current_depth=1):
    if not schema_node.get("children"):
        return current_depth

    return max(
        compute_max_depth(child, current_depth + 1)
        for child in schema_node["children"]
    )


def average_schema_depth(schemas):
    depths = [compute_max_depth(schema) for schema in schemas]
    return sum(depths) / len(depths), depths


def depth_histogram(depths):
    return dict(Counter(depths))


def average_depth_reduction(full_schemas, pruned_schemas):
    # each full schema corresponds to 5 pruned schemas
    assert len(full_schemas) * 5 == len(pruned_schemas)

    # group pruned schemas by their corresponding full schema
    grouped_pruned = [
        pruned_schemas[i:i + 5]
        for i in range(0, len(pruned_schemas), 5)
    ]

    reductions = []
    for full, pruned_group in zip(full_schemas, grouped_pruned):
        full_depth = compute_max_depth(full)
        pruned_depths = [compute_max_depth(pruned) for pruned in pruned_group]
        avg_pruned_depth = sum(pruned_depths) / len(pruned_depths)
        reductions.append(full_depth - avg_pruned_depth)
    return sum(reductions) / len(reductions), reductions


def evaluate_schema_structure(full_schemas, pruned_schemas):
    avg_full, full_depths = average_schema_depth(full_schemas)
    avg_pruned, pruned_depths = average_schema_depth(pruned_schemas)

    avg_reduction, reductions = average_depth_reduction(
        full_schemas, pruned_schemas
    )

    return {
        "avg_full_depth": avg_full,
        "avg_pruned_depth": avg_pruned,
        "avg_depth_reduction": avg_reduction,
        "full_depth_histogram": depth_histogram(full_depths),
        "pruned_depth_histogram": depth_histogram(pruned_depths)
    }


def analyze_flat_schema(flat_schema):
    fields = flat_schema.get("fields", [])
    field_count = len(fields)
    return field_count


def evaluate_flat_schemas(flat_schemas):
    total_fields = 0

    for schema in flat_schemas:
        field_count = analyze_flat_schema(schema)
        total_fields += field_count

    avg_field_count = total_fields / len(flat_schemas) if flat_schemas else 0

    return avg_field_count


def collect_fields_recursive(schema_node):
    field_count = 0
    field_types = set()

    # Count fields at this node
    for _ in schema_node.get("fields", []):
        field_count += 1

    # Recurse into children
    for child in schema_node.get("children", []):
        c_count = collect_fields_recursive(child)
        field_count += c_count

    return field_count


def evaluate_pruned_schemas(pruned_schemas):
    """
    pruned_schemas: list of pruned schema roots
    returns:
      - avg_field_count: float
      - unique_field_types: set[str]
    """
    total_fields = 0
    for schema in pruned_schemas:
        field_count = collect_fields_recursive(schema)
        total_fields += field_count

    avg_field_count = total_fields / \
        len(pruned_schemas) if pruned_schemas else 0

    return avg_field_count


def plot_depth_linegraph(hist, title="", xlabel="Depth", ylabel="Count"):
    x = sorted(hist.keys())
    y = [hist[d] for d in x]

    plt.figure()
    plt.plot(x, y, marker="o")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.show()


def main():
    global DATASETS_DIR

    schemas = load_schemas(DATASETS_DIR)
    hierarchy_schemas = []
    flat_schemas = []

    for _, dataset_schemas in schemas.items():
        hierarchy, flat = parse_schema_into_hierarchy_and_flat(dataset_schemas)
        hierarchy_schemas += hierarchy
        flat_schemas += flat

    gt_schemas, *_ = load_pruned_schemas(DATASETS_DIR, evaluted=False)
    pruned_schemas = list(gt_schemas.values())

    results = evaluate_schema_structure(
        hierarchy_schemas, pruned_schemas)
    print("=== Hierarchy Schema Structure Evaluation ===")
    print(f"Average Full Schema Depth: {results['avg_full_depth']:.2f}")
    print(f"Average Pruned Schema Depth: {results['avg_pruned_depth']:.2f}")
    print(f"Average Depth Reduction: {results['avg_depth_reduction']:.2f}")
    print("Full Schema Depth Histogram:", results['full_depth_histogram'])
    print("Pruned Schema Depth Histogram:", results['pruned_depth_histogram'])
    print("===================================")

    plot_depth_linegraph(
        results['full_depth_histogram'],
        title="Full Schema Depth Histogram"
    )
    plot_depth_linegraph(
        results['pruned_depth_histogram'],
        title="Pruned Schema Depth Histogram"
    )

    print("=== Flat Schema Evaluation ===")
    avg_field_count = evaluate_flat_schemas(flat_schemas)
    print(f"Average Field Count: {avg_field_count:.2f}")
    avg_fields_pruned = evaluate_pruned_schemas(
        pruned_schemas
    )
    print("Avg fields (pruned):", avg_fields_pruned)
    print("===================================")


if __name__ == "__main__":
    main()

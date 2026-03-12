from collections import namedtuple

file_names = namedtuple(
    "file_names",
    ["schema", "queries", "prune_results", "intents", "generated"]
)(
    schema="schema.json",
    queries="queries.json",
    prune_results="pruned_schemas.json",
    intents="canonical_intents.json",
    generated="queries_with_schema.json"
)

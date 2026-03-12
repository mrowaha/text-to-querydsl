from typing import Self, Set


class QueryDslSchema:
    def __init__(self: Self, schema: dict, prefix: str = ""):
        self.schema = schema
        self.prefix = prefix

    def get_flattened_fields(self: Self) -> Set[str]:
        fields = set()
        name = self.schema["name"]
        current_prefix = f"{self.prefix}.{name}" if self.prefix else name

        for field in self.schema.get("fields", []):
            fields.add(f"{current_prefix}.{field['name']}")

        for child in self.schema.get("children", []):
            child_schema = QueryDslSchema(child, current_prefix)
            fields |= child_schema.get_flattened_fields()

        return fields

    def get_flattened_hierarchy_paths(self: Self) -> Set[str]:
        paths = set()
        name = self.schema["name"]
        current_path = f"{self.prefix}.{name}" if self.prefix else name
        paths.add(current_path)

        for child in self.schema.get("children", []):
            child_schema = QueryDslSchema(child, current_path)
            paths |= child_schema.get_flattened_hierarchy_paths()

        return paths

from typing import Self, Dict, Any, Tuple, Set, Optional

from .querydsl import querydsl_operator

Constraint = Tuple[str, str, str, Any]


class QueryDslConstraintExtractor:
    def __init__(self: Self, query_dsl: Dict):
        self.query_dsl = query_dsl
        self.constraints: Optional[Set:[Constraint]] = None

    def extract(self: Self) -> Set[Constraint]:
        if self.constraints is None:
            self.__extract(
                self.query_dsl
            )
        return self.constraints

    def __extract(self: Self, obj: Any, scope: str = "") -> Set[Constraint]:
        self.constraints = set()
        if "queryDsl" in obj and isinstance(obj["queryDsl"], dict):
            self.__walk(obj["queryDsl"])

        for rel, rel_obj in obj.get("relations", {}).items():
            new_scope = f"{scope}.{rel}" if scope else rel
            self.constraints |= self.__extract(
                rel_obj, new_scope)

        return self.constraints

    def __walk(self: Self, node: Any, scope: str = ""):
        if not isinstance(node, dict):
            return

        for key in querydsl_operator.array:
            if key in node:
                for child in node[key]:
                    self.__walk(child)
                return

        if querydsl_operator.not_ in node:
            self.__walk(node[querydsl_operator.not_])
            return

        if querydsl_operator.exists[0] in node or querydsl_operator.exists[1] in node:
            key = querydsl_operator.exists[0] if querydsl_operator.exists[0] in node else querydsl_operator.exists[1]
            exists_obj = node[key]

            rel = exists_obj["relation"]
            nested = exists_obj["queryDsl"]

            new_scope = f"{scope}.{rel}" if scope else rel
            self.constraints |= self.__extract(
                {"queryDsl": nested},
                new_scope
            )
            return

        for op, payload in node.items():
            if not isinstance(payload, (list, dict)):
                continue

            if isinstance(payload, list):
                field = payload[0]
            else:
                field = payload.get("field")

            value = self.__normalize_value(op, payload)
            self.constraints.add((scope, op, field, value))

    def __normalize_value(self: Self, op: str, payload):
        if isinstance(payload, dict):
            value = payload.get("value")

            # Range operators
            if op in querydsl_operator.between:
                if isinstance(value, (list, tuple)) and len(value) == 2:
                    return (
                        self.__canonicalize_value(value[0]),
                        self.__canonicalize_value(value[1]),
                    )
                return self.__canonicalize_value(value)

            # Set operators
            if op in querydsl_operator.in_:
                return tuple(self.__canonicalize_value(v) for v in value)

            return self.__canonicalize_value(value)

        if isinstance(payload, list):
            value = payload[1] if len(payload) > 1 else None

            # Range operators
            if op in querydsl_operator.between:
                return (
                    self.__canonicalize_value(payload[1]),
                    self.__canonicalize_value(payload[2]),
                )

            # Set operators
            if op in querydsl_operator.in_:
                return tuple(self.__canonicalize_value(v) for v in payload[1])

            return self.__canonicalize_value(value)

        return None

    def __canonicalize_value(self: Self, value: Any):
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value

        if isinstance(value, dict):
            if len(value) != 1:
                return tuple(sorted(value.items()))

            op, args = next(iter(value.items()))

            if args in ({}, None):
                return (op,)

            if isinstance(args, list):
                return (op, tuple(self.__canonicalize_value(a) for a in args))

            return (op, self.__canonicalize_value(args))

        if isinstance(value, list):
            return tuple(self.__canonicalize_value(v) for v in value)

        # Fallback (should not happen)
        return str(value)

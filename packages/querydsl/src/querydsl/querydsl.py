from collections import namedtuple

querydsl_operator = namedtuple(
    "querydsl_operator",
    ["array", "not_", "exists", "between", "in_"]
)(
    array=("must", "should", "must_not", "and", "or"),
    not_="not",
    exists=("exists", "not_exists"),
    between=("between", "notBetween"),
    in_=("in", "notIn")
)

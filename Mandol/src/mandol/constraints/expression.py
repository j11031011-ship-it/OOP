"""Boolean constraint expressions: an opt-in OR/NOT layer over the resolvers.

``QueryConstraints`` composes leaf predicates with AND semantics. This module
adds explicit boolean structure on top of the same leaves:

- ``MetadataPredicate`` — the ``filter_memory_units`` operator vocabulary;
- ``TimePredicate`` — an ordering bound on a timestamp field, normalized by
  ``TimestampNormalizer`` like ``TimeRange``;
- ``SpacePredicate`` — MemorySpace membership;
- ``And`` / ``Or`` / ``Not`` — set intersection, union, and complement against
  the resolvable corpus.

Evaluation produces one ``CandidateSet``, so the planner treats an expression
exactly like any other leaf: it intersects it with sibling constraints and the
selectivity gate still decides push-down versus post-filter. Complement is the
only operation that can widen a set, which is why the gate matters — ``NOT`` of
a narrow predicate is broad and is caught by the same ``too_broad`` rule.

The text parser is deliberately conservative: it accepts a fixed grammar
(``and`` / ``or`` / ``not``, parentheses, comparison operators, ``in``,
``contain``, ``space`` membership) and raises ``ExpressionSyntaxError`` on
anything else instead of guessing. Expressions are never inferred: callers
opt in by constructing ``QueryConstraints(expression=...)`` or calling
``parse_expression`` themselves.
"""

from __future__ import annotations

import re
from abc import ABC
from dataclasses import dataclass
from functools import reduce
from typing import Any, Collection, FrozenSet, List, Optional, Sequence, Tuple

from ..indexes.timestamp_normalizer import TimestampNormalizer
from .candidate_set import CandidateSet
from .query_constraints import TimeRange
from .resolvers import (
    _SUPPORTED_OPERATORS,
    BaseConstraintResolver,
    MetadataConstraintResolver,
    SpaceConstraintResolver,
    TimeRangeConstraintResolver,
)


class ExpressionSyntaxError(ValueError):
    """Raised when the expression text does not match the supported grammar."""


class Expression(ABC):
    """Base class for expression AST nodes."""


@dataclass(frozen=True)
class MetadataPredicate(Expression):
    """One field condition, mirroring ``filter_memory_units`` semantics."""

    field: str
    operator: str
    value: Any

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field.strip():
            raise ValueError("MetadataPredicate.field must be a non-empty string.")
        if self.operator not in _SUPPORTED_OPERATORS:
            raise ValueError(
                f"Unsupported operator {self.operator!r}; expected one of "
                f"{sorted(_SUPPORTED_OPERATORS)}."
            )


@dataclass(frozen=True)
class TimePredicate(Expression):
    """An ordering bound on a timestamp field, normalized before comparison.

    ``gt`` / ``lt`` are resolved exactly by complementing the inclusive
    ``TimeRange`` window over parseable timestamps, so payloads without a
    parsable timestamp never satisfy an ordering predicate.
    """

    operator: str
    value: Any
    field: str = "timestamp"

    def __post_init__(self) -> None:
        if self.operator not in ("gt", "gte", "lt", "lte"):
            raise ValueError(
                f"TimePredicate.operator must be one of gt/gte/lt/lte, got "
                f"{self.operator!r}."
            )
        if not isinstance(self.field, str) or not self.field.strip():
            raise ValueError("TimePredicate.field must be a non-empty string.")


@dataclass(frozen=True)
class SpacePredicate(Expression):
    """MemorySpace membership over one or more space names."""

    space_names: Tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.space_names or not all(
            isinstance(name, str) and name.strip() for name in self.space_names
        ):
            raise ValueError("SpacePredicate.space_names must be non-empty strings.")


@dataclass(frozen=True)
class Not(Expression):
    """Complement of an operand against the resolvable corpus."""

    operand: Expression

    def __post_init__(self) -> None:
        if not isinstance(self.operand, Expression):
            raise TypeError("Not.operand must be an Expression.")


@dataclass(frozen=True)
class And(Expression):
    """Intersection of two or more operands."""

    operands: Tuple[Expression, ...]

    def __post_init__(self) -> None:
        if len(self.operands) < 2 or not all(
            isinstance(node, Expression) for node in self.operands
        ):
            raise ValueError("And requires at least two Expression operands.")


@dataclass(frozen=True)
class Or(Expression):
    """Union of two or more operands."""

    operands: Tuple[Expression, ...]

    def __post_init__(self) -> None:
        if len(self.operands) < 2 or not all(
            isinstance(node, Expression) for node in self.operands
        ):
            raise ValueError("Or requires at least two Expression operands.")


# --------------------------------------------------------------------------- evaluation
def _corpus_set(semantic_map: Any) -> CandidateSet:
    """Return the population that complements range over.

    Matches the population the leaf resolvers observe: the L1 payloads held by
    the map. Cold units are indexed — and therefore readable — but complement
    over them would return UIDs the scan-based resolvers cannot produce.
    """
    return CandidateSet.from_iterable(
        semantic_map.memory_units.keys(),
        source="corpus",
        total=getattr(semantic_map, "total_unit_count", None),
    )


def _resolve_time(node: TimePredicate, semantic_map: Any) -> CandidateSet:
    if TimestampNormalizer().normalize(node.value) is None:
        raise ValueError(
            f"TimePredicate bound is not a recognized timestamp: {node.value!r}."
        )
    if node.operator == "gte":
        return TimeRangeConstraintResolver(
            semantic_map, TimeRange(start=node.value, field=node.field)
        ).resolve()
    if node.operator == "lte":
        return TimeRangeConstraintResolver(
            semantic_map, TimeRange(end=node.value, field=node.field)
        ).resolve()

    unbounded = TimeRangeConstraintResolver(
        semantic_map, TimeRange(field=node.field)
    ).resolve()
    if node.operator == "gt":
        excluded = TimeRangeConstraintResolver(
            semantic_map, TimeRange(end=node.value, field=node.field)
        ).resolve()
    else:
        excluded = TimeRangeConstraintResolver(
            semantic_map, TimeRange(start=node.value, field=node.field)
        ).resolve()
    return unbounded.difference(excluded)


def _evaluate(
    expression: Expression, semantic_map: Any, corpus: CandidateSet
) -> CandidateSet:
    if isinstance(expression, MetadataPredicate):
        return MetadataConstraintResolver(
            semantic_map, {expression.field: {expression.operator: expression.value}}
        ).resolve()
    if isinstance(expression, TimePredicate):
        return _resolve_time(expression, semantic_map)
    if isinstance(expression, SpacePredicate):
        return SpaceConstraintResolver(
            semantic_map, list(expression.space_names)
        ).resolve()
    if isinstance(expression, Not):
        return corpus.difference(_evaluate(expression.operand, semantic_map, corpus))
    if isinstance(expression, And):
        return reduce(
            CandidateSet.intersect,
            (_evaluate(node, semantic_map, corpus) for node in expression.operands),
        )
    if isinstance(expression, Or):
        return reduce(
            CandidateSet.union,
            (_evaluate(node, semantic_map, corpus) for node in expression.operands),
        )
    raise TypeError(f"Unsupported expression node: {type(expression).__name__}.")


def resolve_expression(expression: Expression, semantic_map: Any) -> CandidateSet:
    """Evaluate an expression AST into the UID set that satisfies it."""
    if not isinstance(expression, Expression):
        raise TypeError(
            f"expression must be an Expression, got {type(expression).__name__}."
        )
    return _evaluate(expression, semantic_map, _corpus_set(semantic_map))


class ExpressionConstraintResolver(BaseConstraintResolver):
    """Expose an expression AST as a candidate-set resolver.

    Keeping the expression behind the ``BaseConstraintResolver`` contract lets
    the planner intersect it with metadata/time/space/relation predicates and
    apply the same selectivity and fallback rules without special cases.
    """

    source = "expression"

    def __init__(self, semantic_map: Any, expression: Expression):
        super().__init__(semantic_map)
        self.expression = expression

    def resolve(self) -> CandidateSet:
        """Return the candidate set satisfying the boolean expression."""
        return resolve_expression(self.expression, self.semantic_map)


# --------------------------------------------------------------------------- parser
_OPERATOR_ALIASES = {
    "=": "eq",
    "==": "eq",
    "!=": "ne",
    ">": "gt",
    ">=": "gte",
    "<": "lt",
    "<=": "lte",
}
_KEYWORDS = frozenset({"and", "or", "not", "in", "contain"})
_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<lparen>\()|(?P<rparen>\))|(?P<lbracket>\[)|(?P<rbracket>\])|"
    r"(?P<comma>,)|(?P<op>==|!=|>=|<=|=|>|<)|"
    r"(?P<string>\"[^\"]*\"|'[^']*')|"
    r"(?P<word>[A-Za-z_][A-Za-z0-9_.\-:]*|[0-9][A-Za-z0-9_.\-:]*|-?\d+(?:\.\d+)?)"
    r")"
)


def _tokenize(text: str) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None or match.end() == position:
            raise ExpressionSyntaxError(
                f"Unexpected character at position {position}: {text[position:position + 20]!r}."
            )
        kind = match.lastgroup
        tokens.append((kind, match.group(kind)))
        position = match.end()
    return tokens


def _coerce(text: str) -> Any:
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


class _Parser:
    def __init__(self, tokens: Sequence[Tuple[str, str]], time_fields: FrozenSet[str]):
        self.tokens = list(tokens)
        self.time_fields = time_fields
        self.position = 0

    def parse(self) -> Expression:
        if not self.tokens:
            raise ExpressionSyntaxError("Expression is empty.")
        expression = self._parse_or()
        if self.position != len(self.tokens):
            kind, text = self.tokens[self.position]
            raise ExpressionSyntaxError(f"Unexpected token {text!r} ({kind}).")
        return expression

    def _peek(self) -> Optional[Tuple[str, str]]:
        if self.position >= len(self.tokens):
            return None
        return self.tokens[self.position]

    def _advance(self) -> Tuple[str, str]:
        token = self._peek()
        if token is None:
            raise ExpressionSyntaxError("Unexpected end of expression.")
        self.position += 1
        return token

    def _expect(self, kind: str) -> str:
        actual_kind, text = self._advance()
        if actual_kind != kind:
            raise ExpressionSyntaxError(f"Expected {kind}, got {text!r} ({actual_kind}).")
        return text

    def _accept_keyword(self, word: str) -> bool:
        token = self._peek()
        if token is not None and token[0] == "word" and token[1].lower() == word:
            self.position += 1
            return True
        return False

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._accept_keyword("or"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_unary()]
        while self._accept_keyword("and"):
            operands.append(self._parse_unary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_unary(self) -> Expression:
        if self._accept_keyword("not"):
            return Not(self._parse_unary())
        token = self._peek()
        if token is not None and token[0] == "lparen":
            self.position += 1
            expression = self._parse_or()
            self._expect("rparen")
            return expression
        return self._parse_predicate()

    def _parse_predicate(self) -> Expression:
        kind, field = self._advance()
        if kind != "word" or field.lower() in _KEYWORDS:
            raise ExpressionSyntaxError(f"Expected a field name, got {field!r} ({kind}).")
        token = self._peek()
        if token is None:
            raise ExpressionSyntaxError(f"Missing operator after field {field!r}.")

        if token[0] == "op":
            operator = _OPERATOR_ALIASES[self._advance()[1]]
            return self._build(field, operator, self._parse_value())
        if token[0] == "word":
            keyword = token[1].lower()
            if keyword == "in":
                self.position += 1
                return self._build(field, "in", self._parse_list())
            if keyword == "contain":
                self.position += 1
                return self._build(field, "contain", self._parse_value())
            if keyword == "not":
                self.position += 1
                follow = self._advance()
                if follow[0] == "word" and follow[1].lower() == "in":
                    return self._build(field, "nin", self._parse_list())
                if follow[0] == "word" and follow[1].lower() == "contain":
                    return self._build(field, "not_contain", self._parse_value())
                raise ExpressionSyntaxError(
                    f"Expected 'in' or 'contain' after 'not' on field {field!r}."
                )
        raise ExpressionSyntaxError(f"Unsupported operator {token[1]!r} on field {field!r}.")

    def _parse_value(self) -> Any:
        kind, text = self._advance()
        if kind == "string":
            return text[1:-1]
        if kind == "word":
            return _coerce(text)
        raise ExpressionSyntaxError(f"Expected a value, got {text!r} ({kind}).")

    def _parse_list(self) -> List[Any]:
        self._expect("lbracket")
        values = [self._parse_value()]
        while True:
            kind, text = self._advance()
            if kind == "rbracket":
                return values
            if kind != "comma":
                raise ExpressionSyntaxError(f"Expected ',' or ']', got {text!r} ({kind}).")
            values.append(self._parse_value())

    def _build(self, field: str, operator: str, value: Any) -> Expression:
        if field.lower() == "space":
            if operator == "eq":
                return SpacePredicate((str(value),))
            if operator == "in":
                return SpacePredicate(tuple(str(item) for item in value))
            raise ExpressionSyntaxError(
                "The reserved field 'space' supports '==' and 'in'; use 'not' "
                "for exclusion."
            )
        if field in self.time_fields and operator in ("gt", "gte", "lt", "lte"):
            return TimePredicate(operator=operator, value=value, field=field)
        return MetadataPredicate(field=field, operator=operator, value=value)


def parse_expression(
    text: str,
    *,
    time_fields: Collection[str] = ("timestamp",),
) -> Expression:
    """Parse expression text into an AST.

    Grammar::

        expression := or_expr
        or_expr    := and_expr ("or" and_expr)*
        and_expr   := unary ("and" unary)*
        unary      := "not" unary | "(" expression ")" | predicate
        predicate  := field op value
                    | field "in" "[" value ("," value)* "]"
                    | field "not" "in" "[" value ("," value)* "]"
                    | field "contain" value
                    | field "not" "contain" value

    Operators are ``= / == / != / > / >= / < / <=``; ordering operators on a
    field listed in ``time_fields`` become ``TimePredicate`` nodes, which are
    normalized by ``TimestampNormalizer`` instead of compared as raw strings.
    The reserved field ``space`` produces ``SpacePredicate`` for ``==`` and
    ``in``.
    """
    if not isinstance(text, str) or not text.strip():
        raise ExpressionSyntaxError("Expression text must be a non-empty string.")
    parser = _Parser(_tokenize(text), frozenset(time_fields))
    return parser.parse()

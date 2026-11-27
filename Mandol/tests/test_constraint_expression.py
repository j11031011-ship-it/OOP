"""Tests for the opt-in OR/NOT expression layer.

The expression AST composes the same leaf predicates ``QueryConstraints``
already supports, so the tests check three things: the parser accepts exactly
the documented grammar, evaluation implements set semantics (union, intersection,
complement over parseable units), and the planner/retriever treat an expression
like any other leaf — including the too-broad gate, which ``NOT`` can trip.
"""

from __future__ import annotations

import pytest

from mandol.constraints import (
    And,
    ConstraintAwarePlanner,
    ConstraintInferrer,
    ExpressionSyntaxError,
    MetadataPredicate,
    Not,
    Or,
    QueryConstraints,
    SpacePredicate,
    TimePredicate,
    parse_expression,
    resolve_expression,
)


def _resolved(graph, text: str) -> set:
    return set(resolve_expression(parse_expression(text), graph.semantic_map).uids)


# --------------------------------------------------------------------------- parser
def test_parser_applies_and_before_or():
    expression = parse_expression("a == 1 and b == 2 or c == 3")

    assert isinstance(expression, Or)
    first, second = expression.operands
    assert isinstance(first, And)
    assert [node.field for node in first.operands] == ["a", "b"]
    assert second == MetadataPredicate("c", "eq", 3)


def test_parser_keeps_parenthesised_groups():
    expression = parse_expression("a == 1 and (b == 2 or c == 3)")

    assert isinstance(expression, And)
    _, grouped = expression.operands
    assert isinstance(grouped, Or)


def test_parser_maps_operators_and_keywords():
    assert parse_expression("speaker != bob") == MetadataPredicate("speaker", "ne", "bob")
    assert parse_expression("speaker in [a, b]") == MetadataPredicate(
        "speaker", "in", ["a", "b"]
    )
    assert parse_expression("speaker not in [a, b]") == MetadataPredicate(
        "speaker", "nin", ["a", "b"]
    )
    assert parse_expression("text contain coffee") == MetadataPredicate(
        "text", "contain", "coffee"
    )
    assert parse_expression("text not contain coffee") == MetadataPredicate(
        "text", "not_contain", "coffee"
    )
    assert parse_expression("age >= 30") == MetadataPredicate("age", "gte", 30)
    assert parse_expression('speaker == "speaker a"') == MetadataPredicate(
        "speaker", "eq", "speaker a"
    )


def test_parser_routes_timestamp_ordering_to_time_predicates():
    assert parse_expression("timestamp < 2024-02-01") == TimePredicate(
        "lt", "2024-02-01"
    )
    assert parse_expression("when >= 1700000000", time_fields=("when",)) == (
        TimePredicate("gte", 1700000000, field="when")
    )


def test_parser_maps_space_membership():
    assert parse_expression("space == episodic_memory") == SpacePredicate(
        ("episodic_memory",)
    )
    assert parse_expression("space in [episodic_memory, s-daily]") == SpacePredicate(
        ("episodic_memory", "s-daily")
    )


def test_parser_wraps_not():
    assert parse_expression("not speaker == bob") == Not(
        MetadataPredicate("speaker", "eq", "bob")
    )
    assert isinstance(parse_expression("not (a == 1 and b == 2)"), Not)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "speaker",
        "speaker ==",
        "speaker in []",
        "(speaker == a",
        "speaker == a)",
        "speaker == a extra == b",
        "space != episodic_memory",
        "space contain episodic",
        "speaker xor a",
        "speaker ~ a",
    ],
)
def test_parser_rejects_unsupported_input(text):
    with pytest.raises(ExpressionSyntaxError):
        parse_expression(text)


# --------------------------------------------------------------------------- semantics
def test_or_unions_and_and_intersects(tower_graph_factory):
    graph = tower_graph_factory()

    # speaker_a = {h0, h2, e0}; episodic = {e0, e1}.
    assert _resolved(graph, "speaker == speaker_a or space == episodic_memory") == {
        "h0",
        "h2",
        "e0",
        "e1",
    }
    assert _resolved(
        graph, "speaker == speaker_a and timestamp >= 2024-01-07"
    ) == {"h2", "e0"}


def test_not_complements_against_the_resolvable_corpus(tower_graph_factory):
    graph = tower_graph_factory()

    assert _resolved(graph, "not speaker == speaker_a") == {"h1", "g0", "e1"}
    assert _resolved(
        graph, "not (speaker == speaker_a or space == episodic_memory)"
    ) == {"h1", "g0"}
    assert _resolved(graph, "not timestamp >= 2024-01-07") == {"h0", "h1"}


def test_strict_time_bounds_exclude_the_boundary(tower_graph_factory):
    graph = tower_graph_factory()

    assert _resolved(graph, "timestamp > 2024-01-07T10:00:00") == {"g0", "e0", "e1"}
    assert _resolved(graph, "timestamp < 2024-01-06T09:00:00") == {"h0"}
    assert _resolved(graph, "timestamp >= 2024-01-07T10:00:00") == {"g0", "e0", "e1", "h2"}


def test_unparsable_timestamp_bound_fails_loudly(tower_graph_factory):
    graph = tower_graph_factory()
    expression = parse_expression("timestamp >= not-a-date")

    with pytest.raises(ValueError):
        resolve_expression(expression, graph.semantic_map)


# --------------------------------------------------------------------------- planner
def test_query_constraints_accept_an_expression(tower_graph_factory):
    graph = tower_graph_factory()
    constraints = QueryConstraints(
        expression=parse_expression("speaker == speaker_b and not space == episodic_memory")
    )
    assert not constraints.is_empty()

    resolved = ConstraintAwarePlanner(graph).resolve_candidates(constraints)
    # speaker_b = {h1, g0, e1}; excluding episodic leaves the hierarchical and
    # graph units.
    assert resolved.uids == {"h1", "g0"}


def test_expression_intersects_with_sibling_fields(tower_graph_factory):
    graph = tower_graph_factory()
    constraints = QueryConstraints(
        metadata_filters={"speaker": {"eq": "speaker_a"}},
        expression=parse_expression("space == episodic_memory or space == hierarchical_memory"),
    )

    resolved = ConstraintAwarePlanner(graph).resolve_candidates(constraints)
    assert resolved.uids == {"h0", "h2", "e0"}


def test_not_produces_a_broad_set_that_the_planner_post_filters(tower_graph_factory):
    graph = tower_graph_factory()
    constraints = QueryConstraints(expression=parse_expression("not speaker == speaker_a"))

    plan = ConstraintAwarePlanner(graph).plan(constraints, top_k=3)
    assert plan.candidate_set.uids == {"h1", "g0", "e1"}
    assert plan.candidate_set.selectivity == pytest.approx(0.5)
    assert plan.mode == "post_filter"


def test_unified_retriever_applies_expression_as_a_too_broad_post_filter(
    tower_retriever_factory, tower_graph_factory
):
    graph = tower_graph_factory()
    retriever, _ = tower_retriever_factory(graph)
    constraints = QueryConstraints(
        expression=parse_expression("not speaker == speaker_ghost")
    )

    payload = retriever.tri_tower_search_quantification(
        "alpha", top_k=5, constraints=constraints
    )
    info = payload["quantification"]["constraint"]
    assert info["branch"] == "too_broad"
    assert info["post_filter"]["enabled"] is True
    assert all(unit.uid in {"h0", "h1", "h2", "g0", "e0", "e1"} for unit, _ in payload["results"])


def test_search_constrained_supports_expressions(tower_graph_factory):
    graph = tower_graph_factory()
    constraints = QueryConstraints(expression=parse_expression("speaker == speaker_b"))

    results = graph.search_constrained("conversation", constraints, top_k=5)
    assert results
    assert {unit.uid for unit in results} <= {"h1", "g0", "e1"}
    assert all(unit.raw_data["speaker"] == "speaker_b" for unit in results)


def test_inference_never_populates_an_expression(tower_graph_factory):
    graph = tower_graph_factory()
    inferred = ConstraintInferrer(graph.semantic_map).infer(
        "speaker_a or speaker_b 在情景记忆里找 alpha"
    )

    constraints = inferred.constraints
    assert constraints is None or constraints.expression is None

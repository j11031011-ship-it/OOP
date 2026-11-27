"""Contract tests for the unified entry default.

``SemanticGraph.search_constrained`` now delegates to the triple-tower entry by
default. The two paths use different retrievers (the planner ranks with
``MultiRetriever.smart_search``, the unified path searches each tower), so
exact ranking equality is not the contract. What must hold is the observable
contract callers depend on: every returned unit satisfies the declared
constraints, unsatisfiable constraints return nothing, ``top_k`` is honored,
and delegation only happens when the triple-tower entry can actually reach the
graph's units.
"""

from __future__ import annotations

from typing import List, Tuple

import pytest

from mandol.constraints import FallbackPolicy, QueryConstraints, TimeRange
from mandol.core.memory_unit import MemoryUnit

TOP_K = 5
MATRIX = [
    (
        "speaker_filter",
        QueryConstraints(metadata_filters={"speaker": {"eq": "speaker_a"}}),
        "alpha",
    ),
    (
        "time_window",
        QueryConstraints(time_range=TimeRange(start="2024-01-08T00:00:00")),
        "conversation",
    ),
    ("space_filter", QueryConstraints(space_names=["episodic_memory"]), "conversation"),
    (
        "too_broad",
        QueryConstraints(
            metadata_filters={"speaker": {"in": ["speaker_a", "speaker_b"]}}
        ),
        "alpha",
    ),
]


def _allowed_uids(graph, constraints: QueryConstraints) -> set:
    """Resolve the expected unit set with the planner's own resolvers."""
    from mandol.constraints import ConstraintAwarePlanner

    candidate_set = ConstraintAwarePlanner(graph).resolve_candidates(constraints)
    return set(candidate_set.uids) if candidate_set is not None else set()


def _run(graph, query, constraints, use_unified):
    return graph.search_constrained(
        query,
        constraints,
        top_k=TOP_K,
        methods=["bm25"],
        use_unified=use_unified,
    )


@pytest.mark.parametrize("name,constraints,query", MATRIX)
def test_both_paths_satisfy_every_declared_constraint(
    tower_graph_factory, name, constraints, query
):
    del name
    graph = tower_graph_factory()
    allowed = _allowed_uids(graph, constraints)

    planner = _run(graph, query, constraints, use_unified=False)
    unified = _run(graph, query, constraints, use_unified=True)

    assert planner and unified
    assert {unit.uid for unit in planner} <= allowed
    assert {unit.uid for unit in unified} <= allowed
    assert len(planner) <= TOP_K
    assert len(unified) <= TOP_K
    # Both paths draw from the same memory map, so their result sets overlap
    # even though the ranking pipelines differ.
    assert {unit.uid for unit in planner} & {unit.uid for unit in unified}


def test_unsatisfiable_constraints_return_empty_on_both_paths(tower_graph_factory):
    graph = tower_graph_factory()
    constraints = QueryConstraints(metadata_filters={"speaker": {"eq": "speaker_z"}})

    assert _run(graph, "alpha", constraints, use_unified=True) == []
    assert _run(graph, "alpha", constraints, use_unified=False) == []


def test_without_constraints_ignores_the_unified_toggle(tower_graph_factory, monkeypatch):
    graph = tower_graph_factory()

    def _forbidden():
        raise AssertionError("unconstrained queries must not build the tower retriever")

    monkeypatch.setattr(graph, "_get_unified_tower_retriever", _forbidden)

    plain = graph.get_multi_retriever().smart_search(
        "alpha", top_k=TOP_K, methods=["bm25"]
    )
    constrained = _run(graph, "alpha", None, use_unified=True)

    assert [unit.uid for unit in constrained] == [unit.uid for unit, _ in plain]


def test_use_unified_false_keeps_the_planner_path(tower_graph_factory, monkeypatch):
    graph = tower_graph_factory()
    constraints = QueryConstraints(metadata_filters={"speaker": {"eq": "speaker_a"}})

    def _forbidden():
        raise AssertionError("use_unified=False must not delegate")

    monkeypatch.setattr(graph, "_get_unified_tower_retriever", _forbidden)

    results = _run(graph, "alpha", constraints, use_unified=False)
    assert results
    assert all(unit.uid in _allowed_uids(graph, constraints) for unit in results)


@pytest.mark.parametrize(
    "override",
    [
        {"prefilter_selectivity_threshold": 0.3},
        {"fallback_policy": FallbackPolicy()},
    ],
)
def test_planner_overrides_disable_delegation(tower_graph_factory, monkeypatch, override):
    graph = tower_graph_factory()
    constraints = QueryConstraints(metadata_filters={"speaker": {"eq": "speaker_a"}})

    def _forbidden():
        raise AssertionError("planner overrides require the planner path")

    monkeypatch.setattr(graph, "_get_unified_tower_retriever", _forbidden)

    results = graph.search_constrained(
        "alpha", constraints, top_k=TOP_K, methods=["bm25"], **override
    )
    assert results


def test_graph_without_tower_units_stays_on_the_planner(tower_graph_factory, monkeypatch):
    units = [
        ("x0", "coffee morning notes", "2024-01-05T08:00:00", "speaker_a", "s-daily"),
        ("x1", "coffee beans shopping", "2024-01-06T09:00:00", "speaker_a", "s-daily"),
    ]
    graph = tower_graph_factory(units)
    constraints = QueryConstraints(metadata_filters={"speaker": {"eq": "speaker_a"}})

    def _forbidden():
        raise AssertionError("a graph without tower units must keep the planner")

    monkeypatch.setattr(graph, "_get_unified_tower_retriever", _forbidden)

    results = _run(graph, "coffee", constraints, use_unified=True)
    assert {unit.uid for unit in results} == {"x0", "x1"}


class _UnifiedSpy:
    def __init__(self, results: List[Tuple[MemoryUnit, float]]):
        self.results = results
        self.calls: List[dict] = []

    def tri_tower_search_quantification(self, **kwargs):
        self.calls.append(kwargs)
        return {"results": self.results, "quantification": {}}


def test_tower_layout_graph_delegates_with_the_declared_constraints(tower_graph_factory, monkeypatch):
    graph = tower_graph_factory()
    unit = graph.semantic_map.get_unit("h0")
    spy = _UnifiedSpy([(unit, 0.9)])
    monkeypatch.setattr(graph, "_get_unified_tower_retriever", lambda: spy)

    constraints = QueryConstraints(metadata_filters={"speaker": {"eq": "speaker_a"}})
    results = graph.search_constrained(
        "alpha", constraints, top_k=3, methods=["bm25"]
    )

    assert [unit.uid for unit in results] == ["h0"]
    assert len(spy.calls) == 1
    call = spy.calls[0]
    assert call["constraints"] is constraints
    assert call["top_k"] == 3
    assert call["methods"] == ["bm25"]

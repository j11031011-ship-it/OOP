"""Constraint-aware hybrid retrieval primitives.

The package adds the "intersection + predicate push-down" capability that the
existing fusion pipeline lacks (it only combines parallel recalls with score
fusion):

- ``QueryConstraints`` declares metadata, time, relation, and space predicates
  as value objects instead of untyped dictionaries;
- ``BaseConstraintResolver`` subclasses evaluate one leaf predicate each into a
  ``CandidateSet``;
- ``CandidateSet`` provides the UID set algebra that decouples predicates from
  retrieval;
- ``ConstraintAwarePlanner`` coordinates resolution and retrieval and is reached
  through ``SemanticGraph.search_constrained``; selective candidate sets are
  pushed down as the ``candidate_uids`` pre-filter and broader ones are applied
  to fused results as a post-filter;
- ``FallbackPolicy`` makes degenerate candidate sets configurable: keep them (the
  default) or relax the query by dropping the most restrictive predicate.

All of it composes with the existing backends through the ``candidate_uids``
parameter of ``BaseRetriever.search``; no retrieval backend is modified. The
incrementally maintained index-backed fast paths live in ``mandol.indexes``.
"""

from .candidate_set import CandidateSet
from .evaluation import (
    ExtractionScore,
    TypeScore,
    canonical_predicates,
    empty_result_rate,
    recall_at_k,
    score_extraction,
    score_predictions,
)
from .expression import (
    And,
    Expression,
    ExpressionConstraintResolver,
    ExpressionSyntaxError,
    MetadataPredicate,
    Not,
    Or,
    SpacePredicate,
    TimePredicate,
    parse_expression,
    resolve_expression,
)
from .fallback import DROP_CONSTRAINT, RETURN_EMPTY, FallbackPolicy
from .inference import (
    DEFAULT_MAX_SELECTIVITY,
    DEFAULT_MIN_CONFIDENCE,
    ConstraintInferrer,
    InferenceSchema,
    InferredConstraints,
)
from .planner import ConstraintAwarePlanner, ConstraintExecutionPlan
from .query_constraints import QueryConstraints, RelationConstraint, TimeRange
from .resolvers import (
    BaseConstraintResolver,
    MetadataConstraintResolver,
    RelationConstraintResolver,
    SpaceConstraintResolver,
    TimeRangeConstraintResolver,
)

__all__ = [
    "And",
    "CandidateSet",
    "ConstraintAwarePlanner",
    "ConstraintExecutionPlan",
    "ConstraintInferrer",
    "DEFAULT_MAX_SELECTIVITY",
    "DEFAULT_MIN_CONFIDENCE",
    "DROP_CONSTRAINT",
    "Expression",
    "ExpressionConstraintResolver",
    "ExpressionSyntaxError",
    "ExtractionScore",
    "FallbackPolicy",
    "InferenceSchema",
    "InferredConstraints",
    "MetadataPredicate",
    "Not",
    "Or",
    "SpacePredicate",
    "TimePredicate",
    "parse_expression",
    "resolve_expression",
    "QueryConstraints",
    "RETURN_EMPTY",
    "RelationConstraint",
    "TimeRange",
    "TypeScore",
    "canonical_predicates",
    "empty_result_rate",
    "recall_at_k",
    "score_extraction",
    "score_predictions",
    "BaseConstraintResolver",
    "MetadataConstraintResolver",
    "RelationConstraintResolver",
    "SpaceConstraintResolver",
    "TimeRangeConstraintResolver",
]
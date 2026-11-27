"""Real-data (LoCoMo) evaluation of constraint pushdown.

Three modes run over the same query set built from LoCoMo10:

1. ``semantic``    - no constraints, top-k.
2. ``post_filter`` - unconstrained retrieval of ``k * pool_factor`` candidates,
   then a linear metadata/time filter, then top-k.
3. ``pushdown``    - explicit ``QueryConstraints`` resolved to ``candidate_uids``
   before the three-tower pipeline runs S4-S9.

Query constraints are derived from the question surface (a speaker name or an
explicit year) and are only kept when every evidence turn satisfies them, so a
recall drop cannot be blamed on a wrong filter -- it measures execution
strategy only.

Metrics: recall@k, nDCG@k, constraint hit rate, empty-result rate, P50/P99.

Corpus per conversation (all under ``hierarchical_memory``):
- L0_Observation: one unit per dialogue turn (uid = ``dia_id``).
- L1_Summary: one unit per session summary shipped with LoCoMo.
- L2_Insight: one unit per LoCoMo observation fact.

Evidence UIDs are dialogue turns, so L1/L2 act as real distractors.

Embeddings come from MiniLM on CPU; BM25 runs in its documented regex-token
fallback because the spaCy model download is intentionally disabled. Both are
identical across the three modes, so only the constraint strategy varies.

Run from the repository root:

    .venv/Scripts/python examples/eval_locomo_constraints.py
    .venv/Scripts/python examples/eval_locomo_constraints.py --experiment calibrate

The second experiment measures the two backend policies -- candidate pre-filter
vs full retrieval + linear post-filter -- per selectivity bucket. Natural
constraints are supplemented with synthetic candidate sets at fixed selectivity
targets (1%-80%) because LoCoMo's speaker filters all land near s ~ 0.5.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np

from mandol.constraints import (
    DEFAULT_MAX_SELECTIVITY,
    ConstraintAwarePlanner,
    QueryConstraints,
    TimeRange,
)
from mandol.constraints.candidate_set import CandidateSet
from mandol.core.memory_space_registry import MemorySpaceRegistry
from mandol.core.memory_unit import MemoryUnit
from mandol.core.semantic_graph import SemanticGraph
from mandol.core.semantic_map import SemanticMap
from mandol.indexes.timestamp_normalizer import TimestampNormalizer
from mandol.retrieval.retrieval_interface import RetrievalMethod
from mandol.triple_retrieval.triple_tower_retriever import (
    RerankStrategy,
    TripleTowerConfig,
    TripleTowerRetriever,
    TripleTowerSearchMode,
)
from mandol.utils.model_manager import global_model_manager

DEFAULT_DATASET = REPO_ROOT / "benchmark_locomo" / "dataset" / "locomo" / "locomo10.json"
DEFAULT_OUT = REPO_ROOT / "evaluation" / "locomo_constraints.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
METHODS = [RetrievalMethod.BM25, RetrievalMethod.COSINE_SIMILARITY]

MONTHS = {
    name: index + 1
    for index, name in enumerate(
        [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ]
    )
}
_DATE_RE = re.compile(
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2})\s*(?P<ampm>am|pm)\s+on\s+"
    r"(?P<day>\d{1,2})\s+(?P<month>[A-Za-z]+),\s*(?P<year>\d{4})"
)
_YEAR_RE = re.compile(r"\b(19\d\d|20\d\d)\b")
_DIA_RE = re.compile(r"D\d+:\d+")
_NORMALIZER = TimestampNormalizer()

MODES = ("semantic", "post_filter", "pushdown")

# Natural constraints on LoCoMo are almost all speaker filters with s ~ 0.5, so
# calibration also sweeps synthetic candidate sets at fixed selectivity targets
# to trace the cost curve. Cost depends on selectivity, not on filter origin.
SWEEP_TARGETS = (0.01, 0.02, 0.04, 0.07, 0.12, 0.2, 0.3, 0.45, 0.6, 0.8)


# --------------------------------------------------------------------------- model
def _install_offline_models() -> None:
    """Route embedding requests to MiniLM and keep BM25 offline.

    BM25 normally tries to download ``en_core_web_lg`` when it is missing; each
    attempt stalls retriever construction for tens of seconds. Returning None
    here selects the documented regex-tokenization fallback, which is what an
    offline install already uses.
    """
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(MODEL_NAME, device="cpu")
    original = global_model_manager.get_or_load_model

    def _load(**kwargs: Any) -> Any:
        if kwargs.get("model_type") == "text_embedding":
            return encoder
        if kwargs.get("model_type") == "spacy":
            return None
        return original(**kwargs)

    global_model_manager.get_or_load_model = _load


# --------------------------------------------------------------------------- data
@dataclass
class Conversation:
    sample_id: str
    speakers: Tuple[str, str]
    sessions: List[Tuple[str, datetime, List[Dict[str, Any]]]]
    summaries: Dict[str, str]
    observations: Dict[str, Dict[str, List[List[str]]]]
    qa: List[Dict[str, Any]]


@dataclass
class QueryRecord:
    qid: str
    conversation: str
    text: str
    evidence: List[str]
    kind: str
    speaker: Optional[str]
    year: Optional[int]
    constraints: QueryConstraints
    selectivity: float = 0.0


@dataclass
class RunResult:
    uid: str
    score: float
    satisfies: bool
    elapsed_s: float


def _parse_datetime(text: str) -> Optional[datetime]:
    match = _DATE_RE.search(text or "")
    if not match:
        return None
    hour = int(match.group("hour")) % 12
    if match.group("ampm").lower() == "pm":
        hour += 12
    month = MONTHS.get(match.group("month"))
    if month is None:
        return None
    return datetime(
        int(match.group("year")),
        month,
        int(match.group("day")),
        hour,
        int(match.group("minute")),
        tzinfo=timezone.utc,
    )


def load_conversations(path: Path, limit: Optional[int]) -> List[Conversation]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    conversations: List[Conversation] = []
    for sample_index, sample in enumerate(payload):
        if limit is not None and sample_index >= limit:
            break
        raw = sample["conversation"]
        speakers = (raw["speaker_a"], raw["speaker_b"])
        sessions: List[Tuple[str, datetime, List[Dict[str, Any]]]] = []
        session_dates: Dict[str, datetime] = {}
        for key, value in raw.items():
            match = re.fullmatch(r"session_(\d+)_date_time", key)
            if match:
                parsed = _parse_datetime(value)
                if parsed is not None:
                    session_dates[match.group(1)] = parsed
        for key, value in raw.items():
            match = re.fullmatch(r"session_(\d+)", key)
            if match and isinstance(value, list):
                number = match.group(1)
                date = session_dates.get(number)
                if date is None:
                    continue
                sessions.append((number, date, value))
        sessions.sort(key=lambda item: int(item[0]))
        conversations.append(
            Conversation(
                sample_id=str(sample.get("sample_id", f"conv-{sample_index}")),
                speakers=speakers,
                sessions=sessions,
                summaries=sample.get("session_summary") or {},
                observations=sample.get("observation") or {},
                qa=sample.get("qa") or [],
            )
        )
    return conversations


def _turn_index(conversation: Conversation) -> Dict[str, Dict[str, Any]]:
    """Map dia_id -> {speaker, date} for every turn in the conversation."""
    index: Dict[str, Dict[str, Any]] = {}
    for number, date, turns in conversation.sessions:
        del number
        for turn in turns:
            dia_id = turn.get("dia_id")
            if dia_id:
                index[dia_id] = {"speaker": turn.get("speaker"), "date": date}
    return index


def build_units(conversation: Conversation) -> Tuple[List[MemoryUnit], List[str], List[List[str]]]:
    units: List[MemoryUnit] = []
    texts: List[str] = []
    spaces: List[List[str]] = []
    for number, date, turns in conversation.sessions:
        iso = date.isoformat()
        for ordinal, turn in enumerate(turns, start=1):
            dia_id = turn.get("dia_id") or f"D{number}:{ordinal}"
            speaker = turn.get("speaker") or "unknown"
            text = f"{speaker}: {turn.get('text', '')}".strip()
            units.append(
                MemoryUnit(
                    dia_id,
                    {
                        "text_content": text,
                        "speaker": speaker,
                        "timestamp": iso,
                        "session": f"D{number}",
                        "dia_id": dia_id,
                        "layer": "L0",
                    },
                )
            )
            texts.append(text)
            spaces.append(["hierarchical_memory:L0_Observation"])

        summary = conversation.summaries.get(f"session_{number}_summary")
        if summary:
            uid = f"S{number}:summary"
            units.append(
                MemoryUnit(
                    uid,
                    {
                        "text_content": str(summary),
                        "timestamp": iso,
                        "session": f"D{number}",
                        "layer": "L1",
                    },
                )
            )
            texts.append(str(summary))
            spaces.append(["hierarchical_memory:L1_Summary"])

        observation = conversation.observations.get(f"session_{number}_observation") or {}
        for speaker, facts in observation.items():
            for fact_index, item in enumerate(facts):
                if not isinstance(item, (list, tuple)) or not item:
                    continue
                fact = str(item[0])
                source = str(item[1]) if len(item) > 1 else ""
                uid = f"obs:S{number}:{fact_index}:{speaker}"
                units.append(
                    MemoryUnit(
                        uid,
                        {
                            "text_content": fact,
                            "speaker": speaker,
                            "timestamp": iso,
                            "session": f"D{number}",
                            "source_dia_id": source,
                            "layer": "L2",
                        },
                    )
                )
                texts.append(fact)
                spaces.append(["hierarchical_memory:L2_Insight"])
    return units, texts, spaces


def build_graph(conversation: Conversation) -> SemanticGraph:
    graph = SemanticGraph(
        SemanticMap(
            embedding_model_name=MODEL_NAME,
            embedding_dim=EMBEDDING_DIM,
            use_flash_attention=False,
        )
    )
    MemorySpaceRegistry.initialize_spaces(graph)
    units, texts, spaces = build_units(conversation)
    graph.semantic_map.batch_add_units(
        units,
        batch_size=64,
        explicit_contents_for_embedding=texts,
        per_unit_space_names=spaces,
        generate_sparse_embedding=False,
        index_update_mode="incremental",
        show_progress=False,
    )
    graph.semantic_map.register_filterable_fields({"speaker": "hash", "timestamp": "sorted"})
    return graph


def build_queries(
    conversation: Conversation,
    max_queries: Optional[int],
) -> List[QueryRecord]:
    turns = _turn_index(conversation)
    records: List[QueryRecord] = []
    for index, item in enumerate(conversation.qa):
        question = str(item.get("question") or "").strip()
        evidence = [str(uid) for uid in (item.get("evidence") or []) if _DIA_RE.fullmatch(str(uid))]
        evidence = [uid for uid in evidence if uid in turns]
        if not question or not evidence:
            continue

        named = [speaker for speaker in conversation.speakers if speaker and speaker in question]
        speaker: Optional[str] = None
        if len(named) == 1 and all(turns[uid]["speaker"] == named[0] for uid in evidence):
            speaker = named[0]

        years = set(_YEAR_RE.findall(question))
        year: Optional[int] = None
        if len(years) == 1:
            candidate = int(next(iter(years)))
            if all(turns[uid]["date"] and turns[uid]["date"].year == candidate for uid in evidence):
                year = candidate

        if speaker is None and year is None:
            continue
        kind = "both" if speaker and year else ("speaker" if speaker else "time")

        filters = {"speaker": {"eq": speaker}} if speaker else None
        time_range = None
        if year is not None:
            start = datetime(year, 1, 1, tzinfo=timezone.utc).timestamp()
            end = datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp() - 1
            time_range = TimeRange(start=start, end=end)

        records.append(
            QueryRecord(
                qid=f"{conversation.sample_id}:{index}",
                conversation=conversation.sample_id,
                text=question,
                evidence=evidence,
                kind=kind,
                speaker=speaker,
                year=year,
                constraints=QueryConstraints(metadata_filters=filters, time_range=time_range),
            )
        )
    if max_queries is not None and len(records) > max_queries:
        records = records[:max_queries]
    return records


# --------------------------------------------------------------------------- retrieval
def build_retriever(
    graph: SemanticGraph,
    tower_top_k: int,
    final_top_k: int,
    constraint_post_filter: bool = True,
) -> TripleTowerRetriever:
    return TripleTowerRetriever(
        graph,
        config=TripleTowerConfig(
            search_mode=TripleTowerSearchMode.HIERARCHICAL_ONLY,
            enable_routing=False,
            dispatch_mode="sequential",
            enable_second_stage_rerank=False,
            rerank_strategy=RerankStrategy.NONE,
            hierarchical_methods=["bm25", "cosine_similarity"],
            hierarchical_top_k=tower_top_k,
            hierarchical_rerank_method=None,
            graph_rerank_method=None,
            episodic_rerank_method=None,
            pruner_use_raw_score=False,
            final_top_k=final_top_k,
            constraint_post_filter=constraint_post_filter,
        ),
    )


def _satisfies(unit: MemoryUnit, record: QueryRecord) -> bool:
    raw = unit.raw_data or {}
    if record.speaker is not None and raw.get("speaker") != record.speaker:
        return False
    if record.year is not None:
        stamp = raw.get("timestamp")
        epoch = _NORMALIZER.normalize(stamp) if stamp is not None else None
        if epoch is None:
            return False
        if not (
            record.constraints.time_range.start
            <= epoch
            <= record.constraints.time_range.end
        ):
            return False
    return True


def _run_semantic(
    retriever: TripleTowerRetriever,
    record: QueryRecord,
    top_k: int,
    constraints: Any,
) -> Tuple[List[Tuple[MemoryUnit, float]], float, Dict[str, Any]]:
    started = time.perf_counter()
    payload = retriever.tri_tower_search_quantification(
        record.text, top_k=top_k, constraints=constraints
    )
    elapsed = time.perf_counter() - started
    return payload["results"], elapsed, payload.get("quantification", {})


def _filter_results(
    results: Sequence[Tuple[MemoryUnit, float]],
    record: QueryRecord,
    top_k: int,
) -> List[Tuple[MemoryUnit, float]]:
    kept = [(unit, score) for unit, score in results if _satisfies(unit, record)]
    return kept[:top_k]


# --------------------------------------------------------------------------- metrics
def _recall(evidence: Sequence[str], uids: Sequence[str]) -> float:
    if not evidence:
        return 0.0
    return len(set(evidence) & set(uids)) / len(set(evidence))


def _ndcg(evidence: Sequence[str], uids: Sequence[str], top_k: int) -> float:
    relevant = set(evidence)
    if not relevant:
        return 0.0
    dcg = 0.0
    for position, uid in enumerate(uids[:top_k], start=1):
        if uid in relevant:
            dcg += 1.0 / math.log2(position + 1)
    ideal = sum(
        1.0 / math.log2(position + 1)
        for position in range(1, min(len(relevant), top_k) + 1)
    )
    return dcg / ideal if ideal else 0.0


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _aggregate(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    latency = [row["elapsed_ms"] for row in rows]
    returned = sum(row["count"] for row in rows)
    satisfied = sum(row["satisfied"] for row in rows)
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_kind.setdefault(row["kind"], []).append(row)
    return {
        "queries": len(rows),
        "recall@k": round(float(np.mean([row["recall"] for row in rows])), 4),
        "ndcg@k": round(float(np.mean([row["ndcg"] for row in rows])), 4),
        "constraint_hit_rate": round(satisfied / returned, 4) if returned else 1.0,
        "empty_result_rate": round(
            sum(1 for row in rows if row["count"] == 0) / len(rows), 4
        ),
        "mean_results": round(returned / len(rows), 2),
        "p50_ms": round(_percentile(latency, 50), 3),
        "p99_ms": round(_percentile(latency, 99), 3),
        "by_kind": {
            kind: {
                "queries": len(items),
                "recall@k": round(float(np.mean([row["recall"] for row in items])), 4),
                "ndcg@k": round(float(np.mean([row["ndcg"] for row in items])), 4),
                "constraint_hit_rate": (
                    round(
                        sum(row["satisfied"] for row in items)
                        / max(1, sum(row["count"] for row in items)),
                        4,
                    )
                ),
                "p50_ms": round(_percentile([row["elapsed_ms"] for row in items], 50), 3),
            }
            for kind, items in sorted(by_kind.items())
        },
    }


# --------------------------------------------------------------------------- experiments
def run_compare(
    conversations: Sequence[Conversation],
    top_k: int,
    pool_factor: int,
    max_queries: Optional[int],
) -> Dict[str, Any]:
    rows: Dict[str, List[Dict[str, Any]]] = {mode: [] for mode in MODES}
    per_conversation: List[Dict[str, Any]] = []
    for conversation in conversations:
        graph = build_graph(conversation)
        queries = build_queries(conversation, max_queries)
        if not queries:
            continue
        semantic_retriever = build_retriever(graph, tower_top_k=top_k, final_top_k=top_k)
        post_retriever = build_retriever(
            graph, tower_top_k=top_k * pool_factor, final_top_k=top_k * pool_factor
        )
        push_retriever = build_retriever(graph, tower_top_k=top_k, final_top_k=top_k)
        planner = ConstraintAwarePlanner(graph)
        for retriever in (semantic_retriever, post_retriever, push_retriever):
            retriever.tri_tower_search_quantification("warmup", top_k=top_k)

        conversation_rows = {mode: [] for mode in MODES}
        for record in queries:
            candidate_set = planner.resolve_candidates(record.constraints)
            record.selectivity = (
                len(candidate_set) / max(1, graph.semantic_map.total_unit_count)
                if candidate_set is not None
                else 0.0
            )

            results, elapsed, _ = _run_semantic(semantic_retriever, record, top_k, None)
            conversation_rows["semantic"].append(
                _row(record, results, elapsed, top_k)
            )

            started = time.perf_counter()
            pooled, _, _ = _run_semantic(post_retriever, record, top_k * pool_factor, None)
            filtered = _filter_results(pooled, record, top_k)
            elapsed = time.perf_counter() - started
            conversation_rows["post_filter"].append(
                _row(record, filtered, elapsed, top_k)
            )

            pushed, elapsed, quantification = _run_semantic(
                push_retriever, record, top_k, record.constraints
            )
            row = _row(record, pushed, elapsed, top_k)
            row["branch"] = quantification.get("constraint", {}).get("branch")
            conversation_rows["pushdown"].append(row)

        for mode in MODES:
            rows[mode].extend(conversation_rows[mode])
        per_conversation.append(
            {
                "conversation": conversation.sample_id,
                "units": graph.semantic_map.total_unit_count,
                "queries": len(queries),
                "modes": {
                    mode: _aggregate(conversation_rows[mode]) for mode in MODES
                },
            }
        )
        print(
            f"[{conversation.sample_id}] units={graph.semantic_map.total_unit_count} "
            f"queries={len(queries)} "
            f"recall(semantic/post/push)="
            f"{_aggregate(conversation_rows['semantic']).get('recall@k')}/"
            f"{_aggregate(conversation_rows['post_filter']).get('recall@k')}/"
            f"{_aggregate(conversation_rows['pushdown']).get('recall@k')}",
            flush=True,
        )

    return {
        "modes": {mode: _aggregate(rows[mode]) for mode in MODES},
        "selectivity": _selectivity_summary(rows["pushdown"]),
        "per_conversation": per_conversation,
    }


def _row(
    record: QueryRecord,
    results: Sequence[Tuple[MemoryUnit, float]],
    elapsed: float,
    top_k: int,
) -> Dict[str, Any]:
    units = [unit for unit, _score in results]
    uids = [unit.uid for unit in units]
    satisfied = sum(1 for unit in units if _satisfies(unit, record))
    return {
        "qid": record.qid,
        "conversation": record.conversation,
        "kind": record.kind,
        "question": record.text,
        "evidence": record.evidence,
        "uids": uids,
        "count": len(uids),
        "satisfied": satisfied,
        "recall": _recall(record.evidence, uids),
        "ndcg": _ndcg(record.evidence, uids, top_k),
        "elapsed_ms": round(elapsed * 1000.0, 3),
        "selectivity": round(record.selectivity, 4),
    }


def _selectivity_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    buckets = [
        (0.0, 0.05),
        (0.05, 0.1),
        (0.1, 0.2),
        (0.2, 0.4),
        (0.4, 0.8),
        (0.8, 1.01),
    ]
    summary = []
    for low, high in buckets:
        items = [row for row in rows if low <= row["selectivity"] < high]
        if not items:
            continue
        summary.append(
            {
                "bucket": f"[{low:.2f}, {high:.2f})",
                "queries": len(items),
                "mean_selectivity": round(
                    float(np.mean([row["selectivity"] for row in items])), 4
                ),
                "recall@k": round(float(np.mean([row["recall"] for row in items])), 4),
            }
        )
    return {"buckets": summary}


def run_too_broad(
    conversations: Sequence[Conversation],
    top_k: int,
    max_queries: Optional[int],
    threshold: float = DEFAULT_MAX_SELECTIVITY,
) -> Dict[str, Any]:
    """Measure the too-broad post-filter fallback against the previous behavior.

    Only constraints above the gate are kept. Neither run pushes candidates
    down — that is what makes the branch ``too_broad`` — so both retrievers
    issue identical backend calls and any metric difference comes purely from
    checking the fused results against the candidate set before reranking.
    """
    before_rows: List[Dict[str, Any]] = []
    after_rows: List[Dict[str, Any]] = []
    dropped_queries = 0
    for conversation in conversations:
        graph = build_graph(conversation)
        records = build_queries(conversation, max_queries)
        if not records:
            continue
        planner = ConstraintAwarePlanner(graph)
        total = max(1, graph.semantic_map.total_unit_count)
        too_broad: List[QueryRecord] = []
        for record in records:
            candidate_set = planner.resolve_candidates(record.constraints)
            record.selectivity = (
                len(candidate_set) / total if candidate_set is not None else 0.0
            )
            if record.selectivity > threshold:
                too_broad.append(record)
        if not too_broad:
            continue

        before = build_retriever(graph, top_k, top_k, constraint_post_filter=False)
        after = build_retriever(graph, top_k, top_k, constraint_post_filter=True)
        for retriever in (before, after):
            retriever.tri_tower_search_quantification("warmup", top_k=top_k)

        conversation_before: List[Dict[str, Any]] = []
        conversation_after: List[Dict[str, Any]] = []
        for record in too_broad:
            raw, elapsed, _ = _run_semantic(before, record, top_k, record.constraints)
            conversation_before.append(_row(record, raw, elapsed, top_k))

            raw, elapsed, quantification = _run_semantic(
                after, record, top_k, record.constraints
            )
            row = _row(record, raw, elapsed, top_k)
            row["post_filter"] = quantification.get("constraint", {}).get(
                "post_filter", {}
            )
            if row["post_filter"].get("dropped", 0) > 0:
                dropped_queries += 1
            conversation_after.append(row)

        before_rows.extend(conversation_before)
        after_rows.extend(conversation_after)
        print(
            f"[{conversation.sample_id}] too_broad={len(too_broad)} "
            f"hit before/after="
            f"{_aggregate(conversation_before).get('constraint_hit_rate')}/"
            f"{_aggregate(conversation_after).get('constraint_hit_rate')}",
            flush=True,
        )

    def _mean(field: str) -> float:
        values = [
            float(row["post_filter"].get(field, 0))
            for row in after_rows
            if row["post_filter"].get(field) is not None
        ]
        return round(float(np.mean(values)), 3) if values else 0.0

    return {
        "threshold": threshold,
        "queries": len(after_rows),
        "before": _aggregate(before_rows),
        "after": _aggregate(after_rows),
        "queries_with_drops": dropped_queries,
        "mean_considered": _mean("considered"),
        "mean_kept": _mean("kept"),
        "mean_dropped": _mean("dropped"),
    }


# --------------------------------------------------------------------------- calibration
def run_calibrate(
    conversations: Sequence[Conversation],
    top_k: int,
    pool_factor: int,
    max_queries: Optional[int],
) -> Dict[str, Any]:
    """Measure candidate pre-filter vs full retrieval + linear post-filter.

    Two sample families share the same bucket table:

    - ``natural``: constraints inferred from the question (speaker / year),
      with recall measured against evidence.
    - ``sweep``: deterministic random candidate sets at fixed selectivity
      targets, because natural LoCoMo constraints all land near s ~ 0.5.
      Recall against evidence is meaningless for random sets, so the sweep
      reports fill rate (returned / k) instead: the post-filter loses slots
      whenever the pool runs out of satisfying units, the pre-filter cannot.
    """
    buckets = [
        (0.0, 0.02),
        (0.02, 0.05),
        (0.05, 0.1),
        (0.1, 0.2),
        (0.2, 0.4),
        (0.4, 0.8),
        (0.8, 1.01),
    ]
    natural: List[Dict[str, Any]] = []
    sweep: List[Dict[str, Any]] = []
    for conversation in conversations:
        graph = build_graph(conversation)
        queries = build_queries(conversation, max_queries)
        if not queries:
            continue
        multi = graph.semantic_map.get_multi_retriever()
        planner = ConstraintAwarePlanner(graph)
        total = max(1, graph.semantic_map.total_unit_count)
        _units, _texts, _spaces = build_units(conversation)
        all_uids = sorted(unit.uid for unit in _units)
        multi.smart_search("warmup", methods=METHODS, top_k=top_k)
        for record in queries:
            started = time.perf_counter()
            candidate_set = planner.resolve_candidates(record.constraints)
            resolve_ms = (time.perf_counter() - started) * 1000.0
            uids = sorted(candidate_set.uids) if candidate_set is not None else []
            selectivity = len(uids) / total
            record.selectivity = selectivity

            started = time.perf_counter()
            pre = multi.smart_search(
                record.text, methods=METHODS, top_k=top_k, candidate_uids=uids
            )
            pre_ms = (time.perf_counter() - started) * 1000.0

            started = time.perf_counter()
            wide = multi.smart_search(
                record.text, methods=METHODS, top_k=top_k * pool_factor
            )
            wide_ms = (time.perf_counter() - started) * 1000.0

            started = time.perf_counter()
            post = _filter_results([(unit, score) for unit, score in wide], record, top_k)
            post_ms = wide_ms + (time.perf_counter() - started) * 1000.0

            pre_uids = [unit.uid for unit, _ in pre]
            post_uids = [unit.uid for unit, _ in post]
            natural.append(
                {
                    "source": "natural",
                    "qid": record.qid,
                    "selectivity": round(selectivity, 5),
                    "candidates": len(uids),
                    "pre_ms": round(resolve_ms + pre_ms, 3),
                    "resolve_ms": round(resolve_ms, 3),
                    "post_ms": round(post_ms, 3),
                    "pre_fill": round(len(pre_uids) / top_k, 4),
                    "post_fill": round(len(post_uids) / top_k, 4),
                    "pre_recall": round(_recall(record.evidence, pre_uids), 4),
                    "post_recall": round(_recall(record.evidence, post_uids), 4),
                }
            )

            wide_pairs = [(unit, score) for unit, score in wide]
            for target in SWEEP_TARGETS:
                if len(all_uids) < 2:
                    break
                size = max(1, int(round(target * len(all_uids))))
                rng = np.random.default_rng(
                    zlib.crc32(f"{record.qid}:{target}".encode("utf-8"))
                )
                sampled = sorted(
                    str(uid) for uid in rng.choice(all_uids, size=min(size, len(all_uids)), replace=False)
                )
                sampled_set = set(sampled)

                started = time.perf_counter()
                sampled_pre = multi.smart_search(
                    record.text, methods=METHODS, top_k=top_k, candidate_uids=sampled
                )
                sampled_pre_ms = (time.perf_counter() - started) * 1000.0

                started = time.perf_counter()
                sampled_post = [
                    (unit, score) for unit, score in wide_pairs if unit.uid in sampled_set
                ][:top_k]
                sampled_post_ms = (time.perf_counter() - started) * 1000.0

                sweep.append(
                    {
                        "source": "sweep",
                        "qid": record.qid,
                        "target": target,
                        "selectivity": round(len(sampled) / total, 5),
                        "candidates": len(sampled),
                        "pre_ms": round(sampled_pre_ms, 3),
                        "post_ms": round(wide_ms + sampled_post_ms, 3),
                        "pre_fill": round(len(sampled_pre) / top_k, 4),
                        "post_fill": round(len(sampled_post) / top_k, 4),
                        "pre_recall": round(_recall(record.evidence, [u.uid for u, _ in sampled_pre]), 4),
                        "post_recall": round(_recall(record.evidence, [u.uid for u, _ in sampled_post]), 4),
                    }
                )
        print(
            f"[{conversation.sample_id}] calibration samples={len(queries)} "
            f"(natural) x{len(SWEEP_TARGETS)} (sweep)",
            flush=True,
        )

    def _table(rows: Sequence[Dict[str, Any]], with_recall: bool) -> List[Dict[str, Any]]:
        table = []
        for low, high in buckets:
            items = [row for row in rows if low <= row["selectivity"] < high]
            if not items:
                continue
            row = {
                "bucket": f"[{low:.2f}, {high:.2f})",
                "samples": len(items),
                "candidates_p50": round(
                    _percentile([row_["candidates"] for row_ in items], 50), 0
                ),
                "pre_p50_ms": round(_percentile([row_["pre_ms"] for row_ in items], 50), 3),
                "post_p50_ms": round(_percentile([row_["post_ms"] for row_ in items], 50), 3),
                "pre_fill": round(float(np.mean([row_["pre_fill"] for row_ in items])), 4),
                "post_fill": round(float(np.mean([row_["post_fill"] for row_ in items])), 4),
            }
            if with_recall:
                row["pre_recall@k"] = round(
                    float(np.mean([row_["pre_recall"] for row_ in items])), 4
                )
                row["post_recall@k"] = round(
                    float(np.mean([row_["post_recall"] for row_ in items])), 4
                )
            table.append(row)
        return table

    natural_table = _table(natural, with_recall=True)
    sweep_table = _table(sweep, with_recall=False)

    def _crossover(table: Sequence[Dict[str, Any]]) -> Optional[str]:
        for row in table:
            if row["pre_p50_ms"] >= row["post_p50_ms"]:
                return row["bucket"]
        return None

    return {
        "top_k": top_k,
        "pool_factor": pool_factor,
        "samples": len(natural) + len(sweep),
        "natural": {
            "samples": len(natural),
            "table": natural_table,
            "crossover_bucket": _crossover(natural_table),
        },
        "sweep": {
            "samples": len(sweep),
            "targets": list(SWEEP_TARGETS),
            "table": sweep_table,
            "crossover_bucket": _crossover(sweep_table),
        },
    }


# --------------------------------------------------------------------------- main
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", choices=("compare", "calibrate", "too-broad"), default="compare"
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--conversations", type=int, help="Limit the number of conversations.")
    parser.add_argument("--max-queries", type=int, help="Limit eligible queries per conversation.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--pool-factor", type=int, default=10)
    parser.add_argument("--out", help="Report path; defaults to evaluation/locomo_constraints.json.")
    args = parser.parse_args(argv)

    import logging

    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("mandol").setLevel(logging.WARNING)

    _install_offline_models()
    conversations = load_conversations(Path(args.dataset), args.conversations)
    if args.experiment == "compare":
        result = run_compare(conversations, args.top_k, args.pool_factor, args.max_queries)
    elif args.experiment == "calibrate":
        result = run_calibrate(conversations, args.top_k, args.pool_factor, args.max_queries)
    else:
        result = run_too_broad(conversations, args.top_k, args.max_queries)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(Path(args.dataset)),
        "model": MODEL_NAME,
        "methods": [method.value for method in METHODS],
        "experiment": args.experiment,
        "conversations": len(conversations),
        "top_k": args.top_k,
        "pool_factor": args.pool_factor,
        "result": result,
    }
    out_path = Path(args.out) if args.out else DEFAULT_OUT
    if not args.out and args.experiment == "too-broad":
        out_path = REPO_ROOT / "evaluation" / "locomo_too_broad.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    if args.experiment == "compare":
        for mode, values in result["modes"].items():
            print(
                f"{mode:<12} recall@{args.top_k}={values['recall@k']:.4f} "
                f"ndcg={values['ndcg@k']:.4f} hit={values['constraint_hit_rate']:.4f} "
                f"empty={values['empty_result_rate']:.2%} "
                f"p50={values['p50_ms']:.2f}ms p99={values['p99_ms']:.2f}ms"
            )
    elif args.experiment == "too-broad":
        print(
            f"== too_broad (s > {result['threshold']}, n={result['queries']})"
        )
        for label in ("before", "after"):
            values = result[label]
            print(
                f"{label:<8} recall@{args.top_k}={values['recall@k']:.4f} "
                f"ndcg={values['ndcg@k']:.4f} hit={values['constraint_hit_rate']:.4f} "
                f"empty={values['empty_result_rate']:.2%} "
                f"mean_results={values['mean_results']} "
                f"p50={values['p50_ms']:.2f}ms p99={values['p99_ms']:.2f}ms"
            )
        print(
            f"dropping queries={result['queries_with_drops']}/{result['queries']} "
            f"mean kept/dropped={result['mean_kept']}/{result['mean_dropped']}"
        )
    else:
        for family in ("natural", "sweep"):
            values = result[family]
            print(f"== {family} (n={values['samples']})")
            for row in values["table"]:
                print(
                    f"{row['bucket']:<14} n={row['samples']:<5} "
                    f"pre={row['pre_p50_ms']:<7}ms post={row['post_p50_ms']:<7}ms "
                    f"fill pre/post={row['pre_fill']}/{row['post_fill']}"
                    + (
                        f" recall pre/post={row['pre_recall@k']}/{row['post_recall@k']}"
                        if "pre_recall@k" in row
                        else ""
                    )
                )
            print(f"crossover bucket: {values['crossover_bucket']}")
    print(f"\nReport written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

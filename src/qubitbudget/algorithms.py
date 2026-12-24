from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from .graph import Graph
from .metrics import PartitionMetrics, evaluate_partition
from .partition import Partition

ObjectiveMode = Literal["linear", "overhead"]


@dataclass(frozen=True)
class PartitionResult:
    """Standardized output container for all partitioning algorithms."""

    algorithm: str
    objective: ObjectiveMode
    partition: Partition
    metrics: PartitionMetrics
    runtime_ms: float


def _build_adjacency(graph: Graph) -> list[set[int]]:
    """Build an undirected adjacency list for fast neighborhood lookups."""
    adj: list[set[int]] = [set() for _ in range(graph.num_vertices)]
    for u, v in graph.edges:
        adj[u].add(v)
        adj[v].add(u)
    return adj


def _validate_inputs(graph: Graph, max_qubits: int, objective: str) -> None:
    if not isinstance(graph, Graph):
        raise TypeError("graph must be a Graph instance.")
    if graph.num_vertices == 0:
        raise ValueError("Cannot partition an empty graph.")
    if isinstance(max_qubits, bool) or not isinstance(max_qubits, int):
        raise TypeError("max_qubits must be an integer.")
    if max_qubits < 1:
        raise ValueError("max_qubits must be at least 1.")
    if objective not in ("linear", "overhead"):
        raise ValueError("objective must be either 'linear' or 'overhead'.")


def _objective_key(metrics: PartitionMetrics, objective: ObjectiveMode) -> tuple[float, ...]:
    """
    Deterministic comparison key (lower is better).
    Breaks ties using the secondary metric and number of blocks.
    """
    if objective == "overhead":
        return (
            metrics.sampling_overhead,
            float(metrics.cut_edges),
            float(metrics.num_blocks),
            metrics.linear_score,
        )
    return (
        metrics.linear_score,
        float(metrics.cut_edges),
        float(metrics.num_blocks),
    )


def _wrap_result(
    algorithm: str,
    objective: ObjectiveMode,
    graph: Graph,
    partition: Partition,
    max_qubits: int,
    start_time: float,
    alpha: float,
    beta: float,
    cut_gamma: float,
) -> PartitionResult:
    elapsed_ms = (perf_counter() - start_time) * 1000.0
    metrics = evaluate_partition(
        graph,
        partition,
        max_qubits,
        alpha=alpha,
        beta=beta,
        cut_gamma=cut_gamma,
    )
    return PartitionResult(
        algorithm=algorithm,
        objective=objective,
        partition=partition,
        metrics=metrics,
        runtime_ms=elapsed_ms,
    )


def greedy_partition(
    graph: Graph,
    max_qubits: int,
    *,
    objective: ObjectiveMode = "overhead",
    alpha: float = 1.0,
    beta: float = 1.0,
    cut_gamma: float = 3.0,
) -> PartitionResult:
    """
    Construct a valid partition greedily by growing one block at a time.

    Each block starts from the unassigned vertex with the highest degree
    and repeatedly absorbs the unassigned vertex with the most connections
    to the current block until max_qubits is reached.
    """
    _validate_inputs(graph, max_qubits, objective)
    start = perf_counter()

    if max_qubits >= graph.num_vertices:
        trivial = Partition(blocks=(tuple(range(graph.num_vertices)),))
        return _wrap_result(
            "greedy", objective, graph, trivial, max_qubits, start, alpha, beta, cut_gamma
        )

    adj = _build_adjacency(graph)
    unassigned = set(range(graph.num_vertices))
    blocks: list[tuple[int, ...]] = []

    while unassigned:
        # Seed with the highest-degree unassigned vertex (deterministic tie-break by ID)
        seed = max(unassigned, key=lambda v: (len(adj[v] & unassigned), -v))
        current_block: set[int] = {seed}
        unassigned.remove(seed)

        while unassigned and len(current_block) < max_qubits:
            # Prefer unassigned vertices with the strongest connectivity to current_block
            candidate = max(
                unassigned,
                key=lambda v: (
                    len(adj[v] & current_block),
                    -len(adj[v] & (unassigned - {v})),
                    -v,
                ),
            )
            current_block.add(candidate)
            unassigned.remove(candidate)

        blocks.append(tuple(sorted(current_block)))

    partition = Partition(blocks=tuple(blocks))
    return _wrap_result(
        "greedy", objective, graph, partition, max_qubits, start, alpha, beta, cut_gamma
    )


def local_search_partition(
    graph: Graph,
    max_qubits: int,
    *,
    initial_partition: Partition | None = None,
    objective: ObjectiveMode = "overhead",
    alpha: float = 1.0,
    beta: float = 1.0,
    cut_gamma: float = 3.0,
    max_iterations: int = 200,
) -> PartitionResult:
    """
    Iteratively refine a valid partition using single-vertex moves and pairwise swaps
    while strictly preserving len(block) <= max_qubits.
    """
    _validate_inputs(graph, max_qubits, objective)
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    start = perf_counter()

    if initial_partition is None:
        current_partition = greedy_partition(
            graph,
            max_qubits,
            objective=objective,
            alpha=alpha,
            beta=beta,
            cut_gamma=cut_gamma,
        ).partition
    else:
        current_partition = initial_partition

    current_metrics = evaluate_partition(
        graph, current_partition, max_qubits, alpha=alpha, beta=beta, cut_gamma=cut_gamma
    )
    current_key = _objective_key(current_metrics, objective)

    blocks: list[list[int]] = [list(b) for b in current_partition.blocks]

    for _ in range(max_iterations):
        best_move_blocks: list[list[int]] | None = None
        best_key = current_key

        # 1. Try single-vertex moves into existing blocks that have spare capacity
        for bi in range(len(blocks)):
            for vi_idx, v in enumerate(blocks[bi]):
                for bj in range(len(blocks)):
                    if bi == bj or len(blocks[bj]) >= max_qubits:
                        continue
                    trial = [list(b) for b in blocks]
                    trial[bi].pop(vi_idx)
                    trial[bj].append(v)
                    trial = [b for b in trial if b]
                    candidate = Partition(blocks=tuple(tuple(b) for b in trial))
                    cand_metrics = evaluate_partition(
                        graph, candidate, max_qubits, alpha=alpha, beta=beta, cut_gamma=cut_gamma
                    )
                    cand_key = _objective_key(cand_metrics, objective)
                    if cand_key < best_key:
                        best_key = cand_key
                        best_move_blocks = trial

        # 2. Try pairwise swaps between vertices in different blocks
        for bi in range(len(blocks)):
            for bj in range(bi + 1, len(blocks)):
                for vi_idx, u in enumerate(blocks[bi]):
                    for vj_idx, v in enumerate(blocks[bj]):
                        trial = [list(b) for b in blocks]
                        trial[bi][vi_idx] = v
                        trial[bj][vj_idx] = u
                        candidate = Partition(blocks=tuple(tuple(b) for b in trial))
                        cand_metrics = evaluate_partition(
                            graph, candidate, max_qubits, alpha=alpha, beta=beta, cut_gamma=cut_gamma
                        )
                        cand_key = _objective_key(cand_metrics, objective)
                        if cand_key < best_key:
                            best_key = cand_key
                            best_move_blocks = trial

        if best_move_blocks is None:
            break  # Local optimum reached

        blocks = best_move_blocks
        current_key = best_key

    final_partition = Partition(blocks=tuple(tuple(b) for b in blocks))
    return _wrap_result(
        "local_search", objective, graph, final_partition, max_qubits, start, alpha, beta, cut_gamma
    )


def exact_partition(
    graph: Graph,
    max_qubits: int,
    *,
    objective: ObjectiveMode = "overhead",
    alpha: float = 1.0,
    beta: float = 1.0,
    cut_gamma: float = 3.0,
    max_vertices_limit: int = 10,
) -> PartitionResult:
    """
    Find the globally optimal valid partition via exhaustive canonical backtracking.

    Warning: Bell-number growth makes this tractable only for small graphs (n <= 10).
    """
    _validate_inputs(graph, max_qubits, objective)
    if graph.num_vertices > max_vertices_limit:
        raise ValueError(
            f"exact_partition is limited to {max_vertices_limit} vertices "
            f"(got {graph.num_vertices}). Use greedy_partition or local_search_partition instead."
        )

    start = perf_counter()
    n = graph.num_vertices
    best_partition: Partition | None = None
    best_key: tuple[float, ...] | None = None
    current_blocks: list[list[int]] = []

    def backtrack(vertex: int) -> None:
        nonlocal best_partition, best_key
        if vertex == n:
            candidate = Partition(blocks=tuple(tuple(b) for b in current_blocks))
            cand_metrics = evaluate_partition(
                graph, candidate, max_qubits, alpha=alpha, beta=beta, cut_gamma=cut_gamma
            )
            cand_key = _objective_key(cand_metrics, objective)
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_partition = candidate
            return

        # Place vertex into an existing block with available budget
        for block in current_blocks:
            if len(block) < max_qubits:
                block.append(vertex)
                backtrack(vertex + 1)
                block.pop()

        # Or open a new canonical block
        current_blocks.append([vertex])
        backtrack(vertex + 1)
        current_blocks.pop()

    backtrack(0)
    assert best_partition is not None
    return _wrap_result(
        "exact", objective, graph, best_partition, max_qubits, start, alpha, beta, cut_gamma
    )
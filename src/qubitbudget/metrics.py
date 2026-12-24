from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .graph import Graph
from .partition import Partition, validate_partition


@dataclass(frozen=True)
class PartitionMetrics:
    """Comprehensive structural and quantum-overhead metrics for a partition."""

    # Structural / Baseline metrics
    num_blocks: int
    max_block_size: int  # Q_max
    min_block_size: int
    cut_edges: int  # N_cuts
    linear_score: float  # J(P) = alpha * Q_max + beta * N_cuts

    # Budget & balance metrics
    max_qubits_budget: int  # B
    budget_utilization: float  # Q_max / B
    load_imbalance: int  # Q_max - min_block_size

    # Quantum cutting overhead metric
    cut_gamma: float  # Base sampling factor per cut edge
    sampling_overhead: float  # OH(P) = gamma ** N_cuts


def _validate_positive_finite(value: float, name: str) -> float:
    """Ensure a numeric weight/factor is a real, finite, non-negative number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number.")
    return value


def count_cut_edges(graph: Graph, partition: Partition) -> int:
    """Count edges whose endpoints belong to different blocks."""
    vertex_to_block = {}
    for block_id, block in enumerate(partition.blocks):
        for vertex in block:
            vertex_to_block[vertex] = block_id

    return sum(
        1
        for u, v in graph.edges
        if vertex_to_block[u] != vertex_to_block[v]
    )


def evaluate_partition(
    graph: Graph,
    partition: Partition,
    max_qubits: int,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    cut_gamma: float = 3.0,
) -> PartitionMetrics:
    """
    Validate a partition under the hard budget Q_max <= max_qubits and compute
    both the linear structural score J(P) and the exponential sampling overhead OH(P).

    Parameters
    ----------
    graph : Graph
        Target graph-state representation.
    partition : Partition
        Candidate partition of the graph vertices.
    max_qubits : int
        Hard qubit budget per block (B).
    alpha : float, default=1.0
        Weight for Q_max in J(P) = alpha * Q_max + beta * N_cuts.
    beta : float, default=1.0
        Weight for N_cuts in J(P) = alpha * Q_max + beta * N_cuts.
    cut_gamma : float, default=3.0
        Per-edge sampling overhead base gamma in OH(P) = gamma ** N_cuts.
        (e.g., set to 3.0 or 4.0 depending on the cutting protocol studied.)
    """
    # 1. Enforce the hard qubit budget and graph integrity
    validate_partition(graph, partition, max_qubits)

    # 2. Validate scoring parameters
    alpha = _validate_positive_finite(alpha, "alpha")
    beta = _validate_positive_finite(beta, "beta")
    cut_gamma = _validate_positive_finite(cut_gamma, "cut_gamma")

    # 3. Structural measurements
    block_sizes = [len(block) for block in partition.blocks]
    num_blocks = len(block_sizes)
    q_max = max(block_sizes)
    q_min = min(block_sizes)
    n_cuts = count_cut_edges(graph, partition)

    # 4. Linear baseline score: J(P) = alpha * Q_max + beta * N_cuts
    linear_score = alpha * q_max + beta * n_cuts

    # 5. Exponential quantum cutting overhead: OH(P) = gamma ** N_cuts
    try:
        sampling_overhead = float(cut_gamma ** n_cuts)
    except OverflowError:
        sampling_overhead = float("inf")

    return PartitionMetrics(
        num_blocks=num_blocks,
        max_block_size=q_max,
        min_block_size=q_min,
        cut_edges=n_cuts,
        linear_score=linear_score,
        max_qubits_budget=max_qubits,
        budget_utilization=q_max / max_qubits,
        load_imbalance=q_max - q_min,
        cut_gamma=cut_gamma,
        sampling_overhead=sampling_overhead,
    )
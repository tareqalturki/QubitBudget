"""QubitBudget: Graph-state quantum circuit partitioning under hard qubit budgets."""

from __future__ import annotations

from .algorithms import (
    ObjectiveMode,
    PartitionResult,
    exact_partition,
    greedy_partition,
    local_search_partition,
)
from .graph import Graph
from .metrics import PartitionMetrics, count_cut_edges, evaluate_partition
from .partition import Partition, validate_partition

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Graph",
    "Partition",
    "validate_partition",
    "PartitionMetrics",
    "count_cut_edges",
    "evaluate_partition",
    "ObjectiveMode",
    "PartitionResult",
    "greedy_partition",
    "local_search_partition",
    "exact_partition",
]

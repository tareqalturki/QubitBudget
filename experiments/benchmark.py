from __future__ import annotations

import csv
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
RESULTS_DIR = ROOT_DIR / "experiments" / "results"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qubitbudget.algorithms import (
    exact_partition,
    greedy_partition,
    local_search_partition,
)
from qubitbudget.graph import Graph


@dataclass(frozen=True)
class BenchmarkRow:
    family: str
    num_qubits: int
    max_qubits_budget: int
    algorithm: str
    objective: str
    num_blocks: int
    max_block_size: int
    cut_edges: int
    linear_score: float
    sampling_overhead: float
    runtime_ms: float
    optimality_gap_cuts: int | None


def make_ring_graph(n: int) -> Graph:
    edges = [(i, (i + 1) % n) for i in range(n)]
    return Graph(num_vertices=n, edges=edges)


def make_grid_graph(rows: int, cols: int) -> Graph:
    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges.append((u, r * cols + (c + 1)))
            if r + 1 < rows:
                edges.append((u, (r + 1) * cols + c))
    return Graph(num_vertices=rows * cols, edges=edges)


def make_barbell_graph(clique_size: int) -> Graph:
    edges: list[tuple[int, int]] = []
    # First clique
    for i in range(clique_size):
        for j in range(i + 1, clique_size):
            edges.append((i, j))
    # Second clique
    offset = clique_size
    for i in range(offset, offset + clique_size):
        for j in range(i + 1, offset + clique_size):
            edges.append((i, j))
    # Single bridge edge
    edges.append((clique_size - 1, offset))
    return Graph(num_vertices=2 * clique_size, edges=edges)


def make_random_graph(n: int, edge_prob: float, seed: int) -> Graph:
    rng = random.Random(seed)
    edges = [
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if rng.random() < edge_prob
    ]
    return Graph(num_vertices=n, edges=edges)


def build_benchmark_suite() -> list[tuple[str, Graph, int]]:
    return [
        ("ring", make_ring_graph(6), 3),
        ("ring", make_ring_graph(8), 4),
        ("ring", make_ring_graph(12), 4),
        ("ring", make_ring_graph(16), 4),
        ("grid_2x3", make_grid_graph(2, 3), 3),
        ("grid_2x4", make_grid_graph(2, 4), 4),
        ("grid_3x4", make_grid_graph(3, 4), 4),
        ("grid_4x4", make_grid_graph(4, 4), 4),
        ("barbell", make_barbell_graph(3), 3),
        ("barbell", make_barbell_graph(4), 4),
        ("barbell", make_barbell_graph(5), 5),
        ("random_er", make_random_graph(8, 0.35, seed=42), 4),
        ("random_er", make_random_graph(12, 0.25, seed=42), 4),
        ("random_er", make_random_graph(16, 0.20, seed=42), 4),
    ]


def run_benchmarks(
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    cut_gamma: float = 3.0,
    exact_limit: int = 8,
) -> list[BenchmarkRow]:
    suite = build_benchmark_suite()
    rows: list[BenchmarkRow] = []

    for family, graph, budget in suite:
        exact_cuts: int | None = None

        if graph.num_vertices <= exact_limit:
            exact_res = exact_partition(
                graph,
                budget,
                objective="overhead",
                alpha=alpha,
                beta=beta,
                cut_gamma=cut_gamma,
                max_vertices_limit=exact_limit,
            )
            exact_cuts = exact_res.metrics.cut_edges
            rows.append(
                BenchmarkRow(
                    family=family,
                    num_qubits=graph.num_vertices,
                    max_qubits_budget=budget,
                    algorithm=exact_res.algorithm,
                    objective=exact_res.objective,
                    num_blocks=exact_res.metrics.num_blocks,
                    max_block_size=exact_res.metrics.max_block_size,
                    cut_edges=exact_res.metrics.cut_edges,
                    linear_score=exact_res.metrics.linear_score,
                    sampling_overhead=exact_res.metrics.sampling_overhead,
                    runtime_ms=round(exact_res.runtime_ms, 4),
                    optimality_gap_cuts=0,
                )
            )

        for solver in (greedy_partition, local_search_partition):
            res = solver(
                graph,
                budget,
                objective="overhead",
                alpha=alpha,
                beta=beta,
                cut_gamma=cut_gamma,
            )
            gap = None if exact_cuts is None else res.metrics.cut_edges - exact_cuts
            rows.append(
                BenchmarkRow(
                    family=family,
                    num_qubits=graph.num_vertices,
                    max_qubits_budget=budget,
                    algorithm=res.algorithm,
                    objective=res.objective,
                    num_blocks=res.metrics.num_blocks,
                    max_block_size=res.metrics.max_block_size,
                    cut_edges=res.metrics.cut_edges,
                    linear_score=res.metrics.linear_score,
                    sampling_overhead=res.metrics.sampling_overhead,
                    runtime_ms=round(res.runtime_ms, 4),
                    optimality_gap_cuts=gap,
                )
            )

    return rows


def save_results(rows: list[BenchmarkRow]) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "benchmark_results.csv"
    json_path = RESULTS_DIR / "benchmark_summary.json"

    fieldnames = list(BenchmarkRow.__dataclass_fields__.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))

    with json_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(row) for row in rows], f, indent=2)

    return csv_path, json_path


if __name__ == "__main__":
    print("Running QubitBudget benchmark suite...")
    results = run_benchmarks(alpha=1.0, beta=1.0, cut_gamma=3.0, exact_limit=8)
    csv_file, json_file = save_results(results)

    print(
        f"{'Family':<12} {'N':>3} {'B':>3} {'Algorithm':<13} "
        f"{'Cuts':>5} {'J(P)':>6} {'OH(P)':>12} {'Gap':>5} {'Time(ms)':>10}"
    )
    print("-" * 78)
    for r in results:
        gap_str = "-" if r.optimality_gap_cuts is None else str(r.optimality_gap_cuts)
        oh_str = f"{r.sampling_overhead:.1f}" if r.sampling_overhead < 1e9 else f"{r.sampling_overhead:.2e}"
        print(
            f"{r.family:<12} {r.num_qubits:>3} {r.max_qubits_budget:>3} {r.algorithm:<13} "
            f"{r.cut_edges:>5} {r.linear_score:>6.1f} {oh_str:>12} {gap_str:>5} {r.runtime_ms:>10.3f}"
        )

    print(f"\nSaved CSV:  {csv_file}")
    print(f"Saved JSON: {json_file}")
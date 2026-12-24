from __future__ import annotations

import pytest

from qubitbudget import (
    Graph,
    Partition,
    exact_partition,
    greedy_partition,
    local_search_partition,
    validate_partition,
)


def test_exact_finds_optimal_ring_cut() -> None:
    edges = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0))
    g = Graph(num_vertices=6, edges=edges)
    res = exact_partition(g, max_qubits=3, objective="overhead", cut_gamma=3.0)

    assert validate_partition(g, res.partition, 3) is True
    assert res.metrics.cut_edges == 2
    assert res.metrics.sampling_overhead == 9.0


def test_greedy_and_local_search_on_barbell() -> None:
    edges = (
        (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
        (4, 5), (4, 6), (4, 7), (5, 6), (5, 7), (6, 7),
        (3, 4),
    )
    g = Graph(num_vertices=8, edges=edges)

    g_res = greedy_partition(g, max_qubits=4, objective="overhead", cut_gamma=3.0)
    bad_start = Partition(blocks=((0, 1, 4, 5), (2, 3, 6, 7)))
    ls_res = local_search_partition(
        g, max_qubits=4, initial_partition=bad_start, objective="overhead", cut_gamma=3.0
    )

    assert validate_partition(g, g_res.partition, 4) is True
    assert validate_partition(g, ls_res.partition, 4) is True
    assert ls_res.metrics.cut_edges == 1
    assert ls_res.metrics.sampling_overhead == 3.0


def test_trivial_single_block() -> None:
    g = Graph(num_vertices=4, edges=((0, 1), (1, 2), (2, 3)))
    res = greedy_partition(g, max_qubits=6, objective="linear")
    assert res.metrics.num_blocks == 1
    assert res.metrics.cut_edges == 0


def test_local_search_rejects_bool_max_iterations() -> None:
    g = Graph(num_vertices=4, edges=((0, 1), (2, 3)))
    with pytest.raises(TypeError):
        local_search_partition(g, max_qubits=2, max_iterations=True)  # type: ignore[arg-type]

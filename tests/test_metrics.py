from __future__ import annotations

import pytest

from qubitbudget import Graph, Partition, count_cut_edges, evaluate_partition


def test_valid_partition_metrics() -> None:
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 4),
        (4, 5), (5, 6), (6, 7), (7, 0),
    )
    g = Graph(num_vertices=8, edges=edges)
    p = Partition(blocks=((0, 1, 2, 3), (4, 5, 6, 7)))

    assert count_cut_edges(g, p) == 2

    m = evaluate_partition(g, p, max_qubits=4, alpha=1.0, beta=2.0, cut_gamma=3.0)
    assert m.num_blocks == 2
    assert m.max_block_size == 4
    assert m.min_block_size == 4
    assert m.cut_edges == 2
    assert m.linear_score == 8.0
    assert m.budget_utilization == 1.0
    assert m.load_imbalance == 0
    assert m.sampling_overhead == 9.0


def test_compare_two_partitions() -> None:
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 4),
        (4, 5), (5, 6), (6, 7), (7, 0),
    )
    g = Graph(num_vertices=8, edges=edges)
    good_p = Partition(blocks=((0, 1, 2, 3), (4, 5, 6, 7)))
    bad_p = Partition(blocks=((0, 2, 4, 6), (1, 3, 5, 7)))

    m_good = evaluate_partition(g, good_p, max_qubits=4, alpha=1.0, beta=1.0, cut_gamma=3.0)
    m_bad = evaluate_partition(g, bad_p, max_qubits=4, alpha=1.0, beta=1.0, cut_gamma=3.0)

    assert m_good.cut_edges == 2
    assert m_bad.cut_edges == 8
    assert m_good.linear_score < m_bad.linear_score
    assert m_good.sampling_overhead < m_bad.sampling_overhead


def test_hard_budget_rejection() -> None:
    g = Graph(num_vertices=5, edges=((0, 1), (1, 2), (2, 3), (3, 4)))
    p = Partition(blocks=((0, 1, 2, 3, 4),))
    with pytest.raises(ValueError, match="exceeds max_qubits"):
        evaluate_partition(g, p, max_qubits=4)


@pytest.mark.parametrize("bad_val", [-1.0, True, float("inf"), float("nan")])
def test_invalid_weights_rejection(bad_val: float | bool) -> None:
    g = Graph(num_vertices=4, edges=((0, 1), (2, 3)))
    p = Partition(blocks=((0, 1), (2, 3)))
    with pytest.raises((ValueError, TypeError)):
        evaluate_partition(g, p, max_qubits=4, alpha=bad_val)  # type: ignore[arg-type]

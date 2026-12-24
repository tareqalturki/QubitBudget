from __future__ import annotations

import pytest

from qubitbudget import Graph, Partition, validate_partition


def test_partition_canonical_ordering() -> None:
    p = Partition(blocks=((3, 2), (1, 0)))
    assert p.blocks == ((0, 1), (2, 3))


def test_validate_partition_accepts_valid_split() -> None:
    g = Graph(num_vertices=4, edges=((0, 1), (1, 2), (2, 3)))
    p = Partition(blocks=((0, 1), (2, 3)))
    assert validate_partition(g, p, max_qubits=2) is True


def test_validate_partition_rejects_overlap() -> None:
    g = Graph(num_vertices=3)
    p = Partition(blocks=((0, 1), (1, 2)))
    with pytest.raises(ValueError):
        validate_partition(g, p, max_qubits=2)


def test_validate_partition_rejects_budget_exceeded() -> None:
    g = Graph(num_vertices=4)
    p = Partition(blocks=((0, 1, 2), (3,)))
    with pytest.raises(ValueError, match="exceeds max_qubits"):
        validate_partition(g, p, max_qubits=2)


def test_partition_rejects_empty_and_duplicate_vertices() -> None:
    with pytest.raises(ValueError):
        Partition(blocks=())
    with pytest.raises(ValueError):
        Partition(blocks=((),))
    with pytest.raises(ValueError):
        Partition(blocks=((0, 0),))

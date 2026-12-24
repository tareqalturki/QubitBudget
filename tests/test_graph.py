from __future__ import annotations

import pytest

from qubitbudget import Graph


def test_graph_normalizes_and_deduplicates_edges() -> None:
    g = Graph(num_vertices=4, edges=((2, 0), (0, 2), (1, 3), (3, 1)))  # type: ignore[arg-type]
    assert g.vertex_count == 4
    assert g.edge_count == 2
    assert g.edges == ((0, 2), (1, 3))


def test_graph_rejects_bool_vertex_id() -> None:
    with pytest.raises(TypeError):
        Graph(num_vertices=3, edges=((True, 2),))  # type: ignore[arg-type]


def test_graph_rejects_self_loop_and_out_of_range() -> None:
    with pytest.raises(ValueError, match="Self-loops"):
        Graph(num_vertices=3, edges=((1, 1),))
    with pytest.raises(ValueError, match="outside the graph"):
        Graph(num_vertices=3, edges=((0, 3),))


def test_graph_rejects_invalid_num_vertices() -> None:
    with pytest.raises(TypeError):
        Graph(num_vertices=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Graph(num_vertices=-1)

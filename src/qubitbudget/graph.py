from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

Edge = tuple[int, int]


@dataclass(frozen=True)
class Graph:
    """Immutable undirected simple graph with canonically sorted edges."""

    num_vertices: int
    edges: tuple[Edge, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.num_vertices, bool) or not isinstance(self.num_vertices, int):
            raise TypeError("num_vertices must be an integer.")
        if self.num_vertices < 0:
            raise ValueError("num_vertices cannot be negative.")

        normalized_edges: set[Edge] = set()
        raw_edges: Iterable[object] = self.edges

        for raw_edge in raw_edges:
            try:
                edge = tuple(raw_edge)  # type: ignore[arg-type]
            except TypeError as exc:
                raise TypeError("Each edge must contain exactly two vertices.") from exc

            if len(edge) != 2:
                raise ValueError("Each edge must contain exactly two vertices.")

            u, v = edge
            if (
                isinstance(u, bool)
                or isinstance(v, bool)
                or not isinstance(u, int)
                or not isinstance(v, int)
            ):
                raise TypeError("Vertex IDs must be integers.")

            if not (0 <= u < self.num_vertices):
                raise ValueError(f"Vertex {u} is outside the graph.")
            if not (0 <= v < self.num_vertices):
                raise ValueError(f"Vertex {v} is outside the graph.")
            if u == v:
                raise ValueError("Self-loops are not allowed.")

            normalized_edges.add((min(u, v), max(u, v)))

        object.__setattr__(self, "edges", tuple(sorted(normalized_edges)))

    @property
    def vertex_count(self) -> int:
        return self.num_vertices

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    def __repr__(self) -> str:
        return f"Graph(num_vertices={self.num_vertices}, edges={self.edges})"

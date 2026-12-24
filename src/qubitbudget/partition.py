from __future__ import annotations

from dataclasses import dataclass

from .graph import Graph

Block = tuple[int, ...]


@dataclass(frozen=True)
class Partition:
    """Immutable canonical partition of vertices into non-empty disjoint blocks."""

    blocks: tuple[Block, ...]

    def __post_init__(self) -> None:
        try:
            raw_blocks = tuple(self.blocks)
        except TypeError as exc:
            raise TypeError("blocks must be an iterable of blocks.") from exc

        if not raw_blocks:
            raise ValueError("A partition must contain at least one block.")

        normalized_blocks: list[Block] = []
        for block in raw_blocks:
            try:
                vertices = tuple(block)
            except TypeError as exc:
                raise TypeError("Each block must be iterable.") from exc

            if not vertices:
                raise ValueError("Empty blocks are not allowed.")

            for vertex in vertices:
                if isinstance(vertex, bool) or not isinstance(vertex, int):
                    raise TypeError("Vertex IDs must be integers.")

            normalized_block = tuple(sorted(vertices))
            if len(set(normalized_block)) != len(normalized_block):
                raise ValueError("A block cannot contain duplicate vertices.")

            normalized_blocks.append(normalized_block)

        normalized_blocks.sort()
        object.__setattr__(self, "blocks", tuple(normalized_blocks))


def validate_partition(
    graph: Graph,
    partition: Partition,
    max_qubits: int,
) -> bool:
    """Validate a partition against a graph and a hard maximum block size.

    Returns ``True`` if valid; raises ``TypeError`` or ``ValueError`` otherwise.
    """
    if not isinstance(graph, Graph):
        raise TypeError("graph must be a Graph instance.")
    if graph.num_vertices == 0:
        raise ValueError("Cannot partition an empty graph.")
    if isinstance(max_qubits, bool) or not isinstance(max_qubits, int):
        raise TypeError("max_qubits must be an integer.")
    if max_qubits < 1:
        raise ValueError("max_qubits must be at least 1.")
    if not isinstance(partition, Partition):
        raise TypeError("partition must be a Partition instance.")

    all_vertices: list[int] = []
    for block in partition.blocks:
        if len(block) > max_qubits:
            raise ValueError(f"Block {block} exceeds max_qubits={max_qubits}.")
        all_vertices.extend(block)

    for vertex in all_vertices:
        if not (0 <= vertex < graph.num_vertices):
            raise ValueError(f"Vertex {vertex} is outside the graph.")

    if len(all_vertices) != graph.num_vertices:
        raise ValueError("Partition must contain every graph vertex exactly once.")
    if len(set(all_vertices)) != len(all_vertices):
        raise ValueError("A vertex cannot appear in more than one block.")

    return True

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import networkx as nx


@dataclass(frozen=True, slots=True)
class NestedModelConfig:
    """Shared parameters for nested-tournament style models."""

    c1: int
    c2: int
    k: int
    sequence_length: int
    retrieval_order: int

    def __post_init__(self) -> None:
        if self.c1 <= 0 or self.c2 <= 0 or self.k <= 0:
            raise ValueError("c1, c2, and k must be positive")
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if self.sequence_length % self.c2 != 0:
            raise ValueError("sequence_length must be divisible by c2")
        if self.retrieval_order <= 0:
            raise ValueError("retrieval_order must be positive")
        if self.retrieval_order >= self.time_steps:
            raise ValueError("retrieval_order must be smaller than the number of time steps")

    @property
    def neurons_per_cluster(self) -> int:
        return 2 ** self.k

    @property
    def num_clusters(self) -> int:
        return self.c1 * self.c2

    @property
    def num_nodes(self) -> int:
        return self.num_clusters * self.neurons_per_cluster

    @property
    def time_steps(self) -> int:
        return self.sequence_length // self.c2

    @property
    def full_message_bits(self) -> int:
        return self.sequence_length * self.k

    @property
    def cue_bits(self) -> int:
        return self.retrieval_order * self.c2 * self.k


def bits_to_int(bits: Sequence[int]) -> int:
    value = 0
    for bit in bits:
        if bit not in (0, 1):
            raise ValueError("messages must contain only binary values")
        value = (value << 1) | bit
    return value


def project_message_to_active_neurons(
    message: Sequence[int],
    config: NestedModelConfig,
) -> list[list[int]]:
    """Project a binary message to active neurons grouped by time step."""

    if len(message) % config.k != 0:
        raise ValueError("message length must be divisible by k")

    projected: list[int] = []
    cluster_index = 0
    for offset in range(0, len(message), config.k):
        symbol = bits_to_int(message[offset : offset + config.k])
        neuron = symbol + cluster_index * config.neurons_per_cluster
        projected.append(neuron)
        cluster_index = (cluster_index + 1) % config.num_clusters

    if len(projected) % config.c2 != 0:
        raise ValueError("projected message does not align with c2")

    return [
        projected[index : index + config.c2]
        for index in range(0, len(projected), config.c2)
    ]


def add_directed_clique(graph: nx.DiGraph, nodes: Sequence[int]) -> None:
    """Add all ordered edges between distinct nodes in one time step."""

    for source in nodes:
        for target in nodes:
            if source != target:
                graph.add_edge(source, target, local=True)


def add_temporal_edge(graph: nx.DiGraph, source: int, target: int) -> None:
    """Add a directed temporal-support edge while preserving existing metadata."""

    graph.add_edge(source, target, temporal=True)


def edge_has_type(graph: nx.DiGraph, source: int, target: int, edge_type: str) -> bool:
    return graph.has_edge(source, target) and bool(graph[source][target].get(edge_type, False))


def candidate_set(
    graph: nx.DiGraph,
    time_step: int,
    subcluster: int,
    active_context: Iterable[int],
    config: NestedModelConfig,
) -> set[int]:
    """Return the maximum in-degree candidates for one subcluster."""

    context = set(active_context)
    cluster_start = (time_step % config.c1) * config.c2 * config.neurons_per_cluster
    subcluster_start = cluster_start + subcluster * config.neurons_per_cluster
    candid = set(range(subcluster_start, subcluster_start + config.neurons_per_cluster))

    if not candid:
        return set()

    degrees = {
        node: sum(1 for source in context if edge_has_type(graph, source, node, "temporal"))
        for node in candid
    }
    max_degree = max(degrees.values())
    return {node for node, degree in degrees.items() if degree == max_degree}


def candidate_set_with_degree(
    graph: nx.DiGraph,
    time_step: int,
    subcluster: int,
    active_context: Iterable[int],
    config: NestedModelConfig,
) -> tuple[set[int], int]:
    """Return the maximum in-degree candidates and the achieved degree."""

    context = set(active_context)
    cluster_start = (time_step % config.c1) * config.c2 * config.neurons_per_cluster
    subcluster_start = cluster_start + subcluster * config.neurons_per_cluster
    candid = set(range(subcluster_start, subcluster_start + config.neurons_per_cluster))

    if not candid:
        return set(), 0

    degrees = {
        node: sum(1 for source in context if edge_has_type(graph, source, node, "temporal"))
        for node in candid
    }
    max_degree = max(degrees.values())
    return (
        {node for node, degree in degrees.items() if degree == max_degree},
        max_degree,
    )


def assign_by_max_clique(
    graph: nx.DiGraph,
    candidate_sets: dict[int, set[int]],
) -> dict[int, int]:
    """Resolve multiple ambiguous subclusters using a clique heuristic."""

    active_nodes: set[int] = set()
    for candidates in candidate_sets.values():
        active_nodes |= candidates

    clique_graph = nx.Graph()
    clique_graph.add_nodes_from(active_nodes)
    for left in active_nodes:
        for right in active_nodes:
            if left < right and (
                edge_has_type(graph, left, right, "local")
                or edge_has_type(graph, right, left, "local")
            ):
                clique_graph.add_edge(left, right)
    max_clique = nx.approximation.max_clique(clique_graph)

    assignments: dict[int, int] = {}
    clique_nodes = set(max_clique)
    for subcluster, candidates in candidate_sets.items():
        matches = clique_nodes & candidates
        if matches:
            assignments[subcluster] = sorted(matches)[0]

    return assignments

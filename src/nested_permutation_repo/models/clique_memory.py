from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import networkx as nx

from .common import add_directed_clique, assign_by_max_clique, bits_to_int, edge_has_type


@dataclass(frozen=True, slots=True)
class CliqueConfig:
    """Configuration for fixed-size clique memories."""

    c: int
    k: int

    def __post_init__(self) -> None:
        if self.c <= 0 or self.k <= 0:
            raise ValueError("c and k must be positive")

    @property
    def neurons_per_cluster(self) -> int:
        return 2 ** self.k

    @property
    def num_nodes(self) -> int:
        return self.c * self.neurons_per_cluster

    @property
    def message_bits(self) -> int:
        return self.c * self.k


@dataclass(frozen=True, slots=True)
class NestedCliqueConfig:
    """Configuration for fixed-size nested-clique memories."""

    c1: int
    c2: int
    k: int

    def __post_init__(self) -> None:
        if self.c1 <= 0 or self.c2 <= 0 or self.k <= 0:
            raise ValueError("c1, c2, and k must be positive")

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
    def message_bits(self) -> int:
        return self.num_clusters * self.k


def _symbol_matches_bits(symbol: int, bits: Sequence[int | None], k: int) -> bool:
    for offset in range(k):
        bit = bits[offset]
        if bit is None:
            continue
        expected = (symbol >> (k - 1 - offset)) & 1
        if bit != expected:
            return False
    return True


def _candidate_set_from_bits(
    bits: Sequence[int | None],
    k: int,
    base: int,
) -> set[int]:
    if all(bit in (0, 1) for bit in bits):
        return {base + bits_to_int([int(bit) for bit in bits])}
    candidates = set()
    for symbol in range(2**k):
        if _symbol_matches_bits(symbol, bits, k):
            candidates.add(base + symbol)
    return candidates


def _resolve_candidates(
    graph: nx.DiGraph,
    candidate_sets: dict[int, set[int]],
) -> list[int]:
    active_nodes = set()
    for candidates in candidate_sets.values():
        active_nodes |= candidates

    assignments = assign_by_max_clique(graph, candidate_sets)
    resolved: list[int] = []
    for cluster_index, candidates in sorted(candidate_sets.items()):
        if cluster_index in assignments:
            resolved.append(assignments[cluster_index])
            continue
        local_degrees = {
            node: sum(
                1
                for active_node in active_nodes
                if active_node != node
                and (
                    edge_has_type(graph, active_node, node, "local")
                    or edge_has_type(graph, node, active_node, "local")
                )
            )
            for node in candidates
        }
        max_degree = max(local_degrees.values())
        best = sorted(
            node for node, degree in local_degrees.items() if degree == max_degree
        )[0]
        resolved.append(best)
    return resolved


class CliqueMemory:
    """Fixed-size clique memory with max-clique style retrieval."""

    def __init__(self, config: CliqueConfig) -> None:
        self.config = config

    def project_message(self, message: Sequence[int]) -> list[int]:
        if len(message) != self.config.message_bits:
            raise ValueError("message length must match c * k")
        active: list[int] = []
        for cluster in range(self.config.c):
            offset = cluster * self.config.k
            symbol = bits_to_int(message[offset : offset + self.config.k])
            active.append(cluster * self.config.neurons_per_cluster + symbol)
        return active

    def candidate_sets_from_cue(self, cue_message: Sequence[int | None]) -> list[set[int]]:
        if len(cue_message) != self.config.message_bits:
            raise ValueError("cue length must match c * k")
        sets: list[set[int]] = []
        for cluster in range(self.config.c):
            offset = cluster * self.config.k
            base = cluster * self.config.neurons_per_cluster
            sets.append(
                _candidate_set_from_bits(
                    cue_message[offset : offset + self.config.k],
                    self.config.k,
                    base,
                )
            )
        return sets

    def learn(self, learning_set: Sequence[Sequence[int]]) -> nx.DiGraph:
        graph = nx.DiGraph()
        graph.add_nodes_from(range(self.config.num_nodes))
        for message in learning_set:
            active = self.project_message(message)
            add_directed_clique(graph, active)
        return graph

    def retrieve(self, cue_message: Sequence[int | None], graph: nx.DiGraph) -> list[int]:
        candidate_sets = self.candidate_sets_from_cue(cue_message)
        candidates = {index: items for index, items in enumerate(candidate_sets)}
        return _resolve_candidates(graph, candidates)


class NestedCliqueMemory:
    """Nested-clique memory with supercluster and subcluster cliques."""

    def __init__(self, config: NestedCliqueConfig) -> None:
        self.config = config

    def project_message(self, message: Sequence[int]) -> list[int]:
        if len(message) != self.config.message_bits:
            raise ValueError("message length must match c1 * c2 * k")
        active: list[int] = []
        for cluster in range(self.config.num_clusters):
            offset = cluster * self.config.k
            symbol = bits_to_int(message[offset : offset + self.config.k])
            active.append(cluster * self.config.neurons_per_cluster + symbol)
        return active

    def candidate_sets_from_cue(self, cue_message: Sequence[int | None]) -> list[set[int]]:
        if len(cue_message) != self.config.message_bits:
            raise ValueError("cue length must match c1 * c2 * k")
        sets: list[set[int]] = []
        for cluster in range(self.config.num_clusters):
            offset = cluster * self.config.k
            base = cluster * self.config.neurons_per_cluster
            sets.append(
                _candidate_set_from_bits(
                    cue_message[offset : offset + self.config.k],
                    self.config.k,
                    base,
                )
            )
        return sets

    def learn(self, learning_set: Sequence[Sequence[int]]) -> nx.DiGraph:
        graph = nx.DiGraph()
        graph.add_nodes_from(range(self.config.num_nodes))
        for message in learning_set:
            active = self.project_message(message)
            for supercluster in range(self.config.c1):
                start = supercluster * self.config.c2
                add_directed_clique(graph, active[start : start + self.config.c2])
            for subcluster in range(self.config.c2):
                nodes = [
                    active[supercluster * self.config.c2 + subcluster]
                    for supercluster in range(self.config.c1)
                ]
                add_directed_clique(graph, nodes)
        return graph

    def retrieve(self, cue_message: Sequence[int | None], graph: nx.DiGraph) -> list[int]:
        candidate_sets = self.candidate_sets_from_cue(cue_message)
        candidates = {index: items for index, items in enumerate(candidate_sets)}
        return _resolve_candidates(graph, candidates)

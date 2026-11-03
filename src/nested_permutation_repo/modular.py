from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import networkx as nx

from .models.common import edge_has_type


@dataclass(frozen=True, slots=True)
class StaticMixtureCandidate:
    index: int
    support_rate: float
    average_ambiguity: float
    retrieved: list[int]


@dataclass(frozen=True, slots=True)
class StaticMixtureResult:
    best: StaticMixtureCandidate
    candidates: tuple[StaticMixtureCandidate, ...]


class StaticMixtureMemory:
    """Mixture-of-memories wrapper for fixed-size clique-style models."""

    def __init__(
        self,
        models: Sequence[object],
        split_strategy: str = "round_robin",
        routing_score: str = "cue_support",
    ) -> None:
        if not models:
            raise ValueError("models must be non-empty")
        self.models = list(models)
        self.split_strategy = split_strategy
        if routing_score not in {"cue_support", "self_consistency"}:
            raise ValueError("routing_score must be 'cue_support' or 'self_consistency'")
        self.routing_score = routing_score

    def learn(self, learning_set: Sequence[Sequence[int]]) -> list[nx.DiGraph]:
        shards = self._split_learning_set(learning_set)
        graphs: list[nx.DiGraph] = []
        for model, shard in zip(self.models, shards):
            graphs.append(model.learn(shard))
        return graphs

    def retrieve(self, cue_message: Sequence[int | None], graphs: Sequence[nx.DiGraph]) -> list[int]:
        return self.retrieve_with_scores(cue_message, graphs).best.retrieved

    def retrieve_with_scores(
        self,
        cue_message: Sequence[int | None],
        graphs: Sequence[nx.DiGraph],
    ) -> StaticMixtureResult:
        if len(graphs) != len(self.models):
            raise ValueError("graphs must align with models")

        candidates: list[StaticMixtureCandidate] = []
        for index, (model, graph) in enumerate(zip(self.models, graphs)):
            retrieved = model.retrieve(cue_message, graph)
            if self.routing_score == "cue_support":
                support, ambiguity = self._cue_support_and_ambiguity(model, graph, cue_message)
            else:
                support = self._clique_density(graph, retrieved)
                ambiguity = self._average_ambiguity(model, cue_message)
            candidates.append(
                StaticMixtureCandidate(
                    index=index,
                    support_rate=support,
                    average_ambiguity=ambiguity,
                    retrieved=retrieved,
                )
            )

        best = max(
            candidates,
            key=lambda item: (item.support_rate, -item.average_ambiguity),
        )
        return StaticMixtureResult(best=best, candidates=tuple(candidates))

    def _split_learning_set(self, learning_set: Sequence[Sequence[int]]) -> list[list[Sequence[int]]]:
        if self.split_strategy == "shared":
            return [list(learning_set) for _ in self.models]
        if self.split_strategy != "round_robin":
            raise ValueError("split_strategy must be 'round_robin' or 'shared'")

        shards: list[list[Sequence[int]]] = [[] for _ in self.models]
        for idx, message in enumerate(learning_set):
            shards[idx % len(self.models)].append(message)
        return shards

    @staticmethod
    def _clique_density(graph: nx.DiGraph, nodes: Sequence[int]) -> float:
        if len(nodes) < 2:
            return 0.0
        total = len(nodes) * (len(nodes) - 1)
        edges = 0
        for source in nodes:
            for target in nodes:
                if source != target and edge_has_type(graph, source, target, "local"):
                    edges += 1
        return edges / total

    @staticmethod
    def _cue_support_and_ambiguity(
        model: object,
        graph: nx.DiGraph,
        cue_message: Sequence[int | None],
    ) -> tuple[float, float]:
        candidate_sets = model.candidate_sets_from_cue(cue_message)
        known_nodes = {
            next(iter(candidates))
            for candidates in candidate_sets
            if len(candidates) == 1
        }

        support_hits = 0.0
        support_total = 0.0
        if len(known_nodes) >= 2:
            for source in known_nodes:
                for target in known_nodes:
                    if source == target:
                        continue
                    support_total += 1
                    if edge_has_type(graph, source, target, "local"):
                        support_hits += 1

        ambiguity_sum = 0.0
        for candidates in candidate_sets:
            if len(candidates) == 1:
                ambiguity_sum += 1
                continue
            local_degrees = {
                node: sum(
                    1
                    for known_node in known_nodes
                    if edge_has_type(graph, known_node, node, "local")
                    or edge_has_type(graph, node, known_node, "local")
                )
                for node in candidates
            }
            max_degree = max(local_degrees.values())
            best = {
                node for node, degree in local_degrees.items() if degree == max_degree
            }
            support_hits += max_degree
            support_total += len(known_nodes)
            ambiguity_sum += len(best)

        if support_total == 0:
            return 0.0, ambiguity_sum / len(candidate_sets)
        return support_hits / support_total, ambiguity_sum / len(candidate_sets)

    @staticmethod
    def _average_ambiguity(model: object, cue_message: Sequence[int | None]) -> float:
        candidate_sets = model.candidate_sets_from_cue(cue_message)
        return sum(len(candidates) for candidates in candidate_sets) / len(candidate_sets)

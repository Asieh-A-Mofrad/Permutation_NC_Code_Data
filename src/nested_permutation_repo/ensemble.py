from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import networkx as nx

from .models.common import NestedModelConfig, candidate_set_with_degree, edge_has_type
from .models.nested_schedule_model import NestedPermutationScheduleModel


@dataclass(frozen=True, slots=True)
class MixtureCandidate:
    index: int
    support_rate: float
    average_ambiguity: float
    retrieved: list[list[int]]


@dataclass(frozen=True, slots=True)
class MixtureResult:
    best: MixtureCandidate
    candidates: tuple[MixtureCandidate, ...]


class MixtureMemory:
    """Ensemble of nested models with cue-driven routing.

    Each module stores either a shard of the learning set (round-robin) or the
    full set (shared). Retrieval runs all modules and selects the one whose
    graph best supports the observed cue and the immediate next-step prediction.
    """

    def __init__(
        self,
        config: NestedModelConfig,
        models: Sequence[NestedPermutationScheduleModel],
        split_strategy: str = "round_robin",
        routing_score: str = "cue_support",
    ) -> None:
        if not models:
            raise ValueError("models must be non-empty")
        self.config = config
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

    def retrieve(self, cue_message: Sequence[int], graphs: Sequence[nx.DiGraph]) -> list[list[int]]:
        return self.retrieve_with_scores(cue_message, graphs).best.retrieved

    def retrieve_with_scores(
        self,
        cue_message: Sequence[int],
        graphs: Sequence[nx.DiGraph],
    ) -> MixtureResult:
        if len(graphs) != len(self.models):
            raise ValueError("graphs must align with models")

        candidates: list[MixtureCandidate] = []
        for index, (model, graph) in enumerate(zip(self.models, graphs)):
            retrieved = model.retrieve(cue_message, graph)
            if self.routing_score == "cue_support":
                support, ambiguity = self._cue_support_and_ambiguity(model, graph, cue_message)
            else:
                support, ambiguity = self._self_consistency_support_and_ambiguity(model, graph, retrieved)
            candidates.append(
                MixtureCandidate(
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
        return MixtureResult(best=best, candidates=tuple(candidates))

    def _split_learning_set(
        self,
        learning_set: Sequence[Sequence[int]],
    ) -> list[list[Sequence[int]]]:
        if self.split_strategy == "shared":
            return [list(learning_set) for _ in self.models]
        if self.split_strategy != "round_robin":
            raise ValueError("split_strategy must be 'round_robin' or 'shared'")

        shards: list[list[Sequence[int]]] = [[] for _ in self.models]
        for idx, message in enumerate(learning_set):
            shards[idx % len(self.models)].append(message)
        return shards

    def _cue_support_and_ambiguity(
        self,
        model: NestedPermutationScheduleModel,
        graph: nx.DiGraph,
        cue_message: Sequence[int],
    ) -> tuple[float, float]:
        cue_steps = model.project_message(cue_message)
        support_hits = 0.0
        support_total = 0.0

        # Score how well the graph supports the observed cue itself.
        for step in cue_steps:
            for source in step:
                for target in step:
                    if source == target:
                        continue
                    support_total += 1
                    if edge_has_type(graph, source, target, "local"):
                        support_hits += 1

        for source_step in range(len(cue_steps)):
            max_offset = min(self.config.retrieval_order, len(cue_steps) - source_step - 1)
            for offset in range(1, max_offset + 1):
                target_step = source_step + offset
                for source_subcluster in range(self.config.c2):
                    target_subcluster = model.schedule.map_subcluster(source_step, source_subcluster)
                    support_total += 1
                    if edge_has_type(
                        graph,
                        cue_steps[source_step][source_subcluster],
                        cue_steps[target_step][target_subcluster],
                        "temporal",
                    ):
                        support_hits += 1

        # Also score how sharply the cue predicts the next step.
        ambiguity_sum = 0.0
        for target_subcluster in range(self.config.c2):
            context = [
                cue_steps[past_step][
                    model.schedule.inverse_map_subcluster(past_step, target_subcluster)
                ]
                for past_step in range(len(cue_steps) - self.config.retrieval_order, len(cue_steps))
            ]
            candidates, max_degree = candidate_set_with_degree(
                graph,
                len(cue_steps),
                target_subcluster,
                context,
                self.config,
            )
            support_hits += max_degree
            support_total += self.config.retrieval_order
            ambiguity_sum += len(candidates)

        if support_total == 0:
            return 0.0, float("inf")
        return support_hits / support_total, ambiguity_sum / self.config.c2

    def _self_consistency_support_and_ambiguity(
        self,
        model: NestedPermutationScheduleModel,
        graph: nx.DiGraph,
        retrieved_steps: Sequence[Sequence[int]],
    ) -> tuple[float, float]:
        total = 0
        hits = 0
        ambiguity_sum = 0
        r = self.config.retrieval_order

        for time_step in range(r, self.config.time_steps):
            for target_subcluster in range(self.config.c2):
                context = [
                    retrieved_steps[past_step][
                        model.schedule.inverse_map_subcluster(past_step, target_subcluster)
                    ]
                    for past_step in range(time_step - r, time_step)
                ]
                candidates, _ = candidate_set_with_degree(
                    graph,
                    time_step,
                    target_subcluster,
                    context,
                    self.config,
                )
                total += 1
                ambiguity_sum += len(candidates)
                if retrieved_steps[time_step][target_subcluster] in candidates:
                    hits += 1

        if total == 0:
            return 0.0, float("inf")
        return hits / total, ambiguity_sum / total


class HyperMemory(MixtureMemory):
    """Alias for MixtureMemory, emphasizing a multi-module memory bank."""

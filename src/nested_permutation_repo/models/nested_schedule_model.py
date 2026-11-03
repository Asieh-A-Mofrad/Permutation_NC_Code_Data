from __future__ import annotations

import random
from typing import Sequence

import networkx as nx

from .common import (
    NestedModelConfig,
    add_directed_clique,
    add_temporal_edge,
    edge_has_type,
    assign_by_max_clique,
    bits_to_int,
    candidate_set_with_degree,
    project_message_to_active_neurons,
)
from .permutation_schedule import BlockPermutationSchedule


class NestedPermutationScheduleModel:
    """Nested sequence model driven by an explicit subcluster permutation schedule."""

    def __init__(
        self,
        config: NestedModelConfig,
        schedule: BlockPermutationSchedule,
        rng: random.Random | None = None,
    ) -> None:
        if schedule.c1 != config.c1 or schedule.c2 != config.c2:
            raise ValueError("schedule dimensions must match the model config")
        self.config = config
        self.schedule = schedule
        self.rng = rng or random.Random()

    def project_message(self, message: Sequence[int]) -> list[list[int]]:
        return project_message_to_active_neurons(message, self.config)

    def learn(self, learning_set: Sequence[Sequence[int]]) -> nx.DiGraph:
        graph = nx.DiGraph()
        graph.add_nodes_from(range(self.config.num_nodes))

        for message in learning_set:
            active_steps = self.project_message(message)
            for time_step, active_nodes in enumerate(active_steps):
                add_directed_clique(graph, active_nodes)
                max_offset = min(self.config.retrieval_order, self.config.time_steps - time_step - 1)
                for offset in range(1, max_offset + 1):
                    for source_subcluster in range(self.config.c2):
                        target_subcluster = self.schedule.map_subcluster(time_step, source_subcluster)
                        add_temporal_edge(
                            graph,
                            active_nodes[source_subcluster],
                            active_steps[time_step + offset][target_subcluster],
                        )

        return graph

    def retrieve(
        self,
        cue_message: Sequence[int | None],
        graph: nx.DiGraph,
        debug: bool = False,
    ) -> list[list[int]]:
        active_steps = self.initialize_active_steps_from_cue(cue_message, graph, debug=debug)

        for time_step in range(self.config.retrieval_order, self.config.time_steps):
            candidate_sets, _ = self.candidate_sets_for_time_step(graph, active_steps, time_step)
            self.resolve_time_step_from_candidates(
                graph,
                active_steps,
                time_step,
                candidate_sets,
                debug=debug,
            )

        return [
            [active_steps[time_step][subcluster] for subcluster in range(self.config.c2)]
            for time_step in range(self.config.time_steps)
        ]

    def initialize_active_steps(self, cue_steps: Sequence[Sequence[int]]) -> list[dict[int, int]]:
        active_steps: list[dict[int, int]] = [dict() for _ in range(self.config.time_steps)]
        for time_step in range(self.config.retrieval_order):
            for subcluster, neuron in enumerate(cue_steps[time_step]):
                active_steps[time_step][subcluster] = neuron
        return active_steps

    def initialize_active_steps_from_cue(
        self,
        cue_message: Sequence[int | None],
        graph: nx.DiGraph,
        debug: bool = False,
    ) -> list[dict[int, int]]:
        cue_candidate_steps = self.cue_candidate_steps(cue_message)
        active_steps: list[dict[int, int]] = [dict() for _ in range(self.config.time_steps)]

        for time_step in range(self.config.retrieval_order):
            candidate_sets = self.refine_cue_candidate_sets(
                graph,
                active_steps,
                time_step,
                cue_candidate_steps[time_step],
            )
            self.resolve_time_step_from_candidates(
                graph,
                active_steps,
                time_step,
                candidate_sets,
                debug=debug,
            )

        return active_steps

    def cue_candidate_steps(
        self,
        cue_message: Sequence[int | None],
    ) -> list[dict[int, set[int]]]:
        if len(cue_message) != self.config.cue_bits:
            raise ValueError("cue_message must contain exactly retrieval_order time steps")

        candidate_steps: list[dict[int, set[int]]] = []
        component_index = 0
        for offset in range(0, len(cue_message), self.config.k):
            bits = cue_message[offset : offset + self.config.k]
            time_step = component_index // self.config.c2
            subcluster = component_index % self.config.c2
            cluster_index = time_step % self.config.c1
            base = (
                cluster_index * self.config.c2 * self.config.neurons_per_cluster
                + subcluster * self.config.neurons_per_cluster
            )

            if all(bit in (0, 1) for bit in bits):
                candidates = {base + bits_to_int([int(bit) for bit in bits])}
            else:
                candidates = {
                    base + symbol
                    for symbol in range(self.config.neurons_per_cluster)
                    if self.symbol_matches_mask(symbol, bits)
                }

            if not candidates:
                raise RuntimeError("masked cue produced an empty candidate set")
            if time_step == len(candidate_steps):
                candidate_steps.append({})
            candidate_steps[time_step][subcluster] = candidates
            component_index += 1

        return candidate_steps

    def symbol_matches_mask(
        self,
        symbol: int,
        bits: Sequence[int | None],
    ) -> bool:
        for offset, bit in enumerate(bits):
            if bit is None:
                continue
            if bit not in (0, 1):
                raise ValueError("cue bits must be 0, 1, or None")
            expected = (symbol >> (self.config.k - 1 - offset)) & 1
            if bit != expected:
                return False
        return True

    def refine_cue_candidate_sets(
        self,
        graph: nx.DiGraph,
        active_steps: list[dict[int, int]],
        time_step: int,
        cue_candidate_sets: dict[int, set[int]],
    ) -> dict[int, set[int]]:
        refined_sets: dict[int, set[int]] = {}
        for target_subcluster, cue_candidates in cue_candidate_sets.items():
            context = []
            for past_step in range(max(0, time_step - self.config.retrieval_order), time_step):
                source_subcluster = self.schedule.inverse_map_subcluster(past_step, target_subcluster)
                if source_subcluster in active_steps[past_step]:
                    context.append(active_steps[past_step][source_subcluster])

            refined = set(cue_candidates)
            if context:
                temporal_candidates, _ = candidate_set_with_degree(
                    graph,
                    time_step,
                    target_subcluster,
                    context,
                    self.config,
                )
                intersection = refined & temporal_candidates
                if intersection:
                    refined = intersection

            refined_sets[target_subcluster] = refined
        return refined_sets

    def candidate_sets_for_time_step(
        self,
        graph: nx.DiGraph,
        active_steps: list[dict[int, int]],
        time_step: int,
    ) -> tuple[dict[int, set[int]], dict[int, int]]:
        candidate_sets: dict[int, set[int]] = {}
        max_degrees: dict[int, int] = {}
        for target_subcluster in range(self.config.c2):
            context = [
                active_steps[past_step][self.schedule.inverse_map_subcluster(past_step, target_subcluster)]
                for past_step in range(time_step - self.config.retrieval_order, time_step)
            ]
            candidates, max_degree = candidate_set_with_degree(
                graph,
                time_step,
                target_subcluster,
                context,
                self.config,
            )
            if not candidates:
                raise RuntimeError("retrieval failed: empty candidate set")
            candidate_sets[target_subcluster] = set(candidates)
            max_degrees[target_subcluster] = max_degree
        return candidate_sets, max_degrees

    def prune_candidate_sets(
        self,
        graph: nx.DiGraph,
        active_steps: list[dict[int, int]],
        time_step: int,
        candidate_sets: dict[int, set[int]],
    ) -> tuple[set[int], set[int], dict[int, set[int]]]:
        local_sure = set()
        local_ambiguity = set()

        for subcluster, candidates in candidate_sets.items():
            if len(candidates) == 1:
                neuron = next(iter(candidates))
                active_steps[time_step][subcluster] = neuron
                local_sure.add(subcluster)
            else:
                local_ambiguity.add(subcluster)

        changed = True
        while local_ambiguity and local_sure and changed:
            changed = False
            resolved: set[int] = set()
            sure_nodes = {active_steps[time_step][subcluster] for subcluster in local_sure}
            for subcluster in local_ambiguity:
                pruned = set(candidate_sets[subcluster])
                local_degrees = {
                    node: sum(
                        1
                        for sure_node in sure_nodes
                        if edge_has_type(graph, sure_node, node, "local")
                        or edge_has_type(graph, node, sure_node, "local")
                    )
                    for node in pruned
                }
                max_degree = max(local_degrees.values())
                pruned = {
                    node for node, degree in local_degrees.items() if degree == max_degree
                }
                if not pruned:
                    raise RuntimeError("retrieval failed during local pruning")
                candidate_sets[subcluster] = pruned
                if len(pruned) == 1:
                    neuron = next(iter(pruned))
                    active_steps[time_step][subcluster] = neuron
                    resolved.add(subcluster)
                    changed = True

            local_ambiguity -= resolved
            local_sure |= resolved

        return local_sure, local_ambiguity, candidate_sets

    def resolve_time_step_from_candidates(
        self,
        graph: nx.DiGraph,
        active_steps: list[dict[int, int]],
        time_step: int,
        candidate_sets: dict[int, set[int]],
        debug: bool = False,
    ) -> None:
        _, local_ambiguity, candidate_sets = self.prune_candidate_sets(
            graph,
            active_steps,
            time_step,
            candidate_sets,
        )

        if len(local_ambiguity) == 1:
            subcluster = next(iter(local_ambiguity))
            active_steps[time_step][subcluster] = self.rng.choice(sorted(candidate_sets[subcluster]))
        elif len(local_ambiguity) > 1:
            ambiguous_sets = {subcluster: candidate_sets[subcluster] for subcluster in local_ambiguity}
            assignments = assign_by_max_clique(graph, ambiguous_sets)
            for subcluster in local_ambiguity:
                if subcluster in assignments:
                    active_steps[time_step][subcluster] = assignments[subcluster]
                else:
                    if debug:
                        print("falling back to random assignment after clique resolution")
                    active_steps[time_step][subcluster] = self.rng.choice(sorted(candidate_sets[subcluster]))

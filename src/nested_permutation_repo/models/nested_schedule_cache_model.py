from __future__ import annotations

import itertools
import random
from typing import Sequence

import networkx as nx

from .common import assign_by_max_clique
from .nested_schedule_model import NestedPermutationScheduleModel
from .permutation_schedule import BlockPermutationSchedule
from .common import NestedModelConfig


class NestedPermutationScheduleCacheModel(NestedPermutationScheduleModel):
    """Schedule-driven nested model with temporary cache-based backtracking."""

    def __init__(
        self,
        config: NestedModelConfig,
        schedule: BlockPermutationSchedule,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(config=config, schedule=schedule, rng=rng)

    def retrieve(
        self,
        cue_message: Sequence[int | None],
        graph: nx.DiGraph,
        debug: bool = False,
    ) -> list[list[int]]:
        active_steps = self.initialize_active_steps_from_cue(cue_message, graph, debug=debug)
        caches: list[list[dict[int, int]]] = [[] for _ in range(self.config.time_steps)]

        time_step = self.config.retrieval_order
        while time_step < self.config.time_steps:
            candidate_sets, max_degrees = self.candidate_sets_for_time_step(
                graph,
                active_steps,
                time_step,
            )

            if min(max_degrees.values()) < self.config.retrieval_order:
                rewind_time = self.find_earliest_cache(caches, time_step)
                if rewind_time is not None:
                    if debug:
                        print(f"cache rewind from {time_step} to {rewind_time}")
                    replacement = self.rng.choice(caches[rewind_time])
                    caches[rewind_time].remove(replacement)
                    active_steps[rewind_time] = dict(replacement)
                    for reset_time in range(rewind_time + 1, self.config.time_steps):
                        active_steps[reset_time].clear()
                        caches[reset_time] = []
                    time_step = rewind_time + 1
                    continue

            assignment, alternatives = self.resolve_time_step_with_cache(
                graph,
                active_steps,
                time_step,
                candidate_sets,
            )
            active_steps[time_step] = assignment
            caches[time_step] = alternatives

            expired_time = time_step - self.config.retrieval_order
            if expired_time >= 0:
                caches[expired_time] = []

            time_step += 1

        return [
            [active_steps[step][subcluster] for subcluster in range(self.config.c2)]
            for step in range(self.config.time_steps)
        ]

    def find_earliest_cache(
        self,
        caches: Sequence[list[dict[int, int]]],
        time_step: int,
    ) -> int | None:
        start = max(self.config.retrieval_order, time_step - self.config.retrieval_order)
        for candidate_time in range(start, time_step):
            if caches[candidate_time]:
                return candidate_time
        return None

    def resolve_time_step_with_cache(
        self,
        graph: nx.DiGraph,
        active_steps: list[dict[int, int]],
        time_step: int,
        candidate_sets: dict[int, set[int]],
    ) -> tuple[dict[int, int], list[dict[int, int]]]:
        trial_steps = [dict(step) for step in active_steps]
        trial_steps[time_step] = {}
        _, local_ambiguity, pruned = self.prune_candidate_sets(
            graph,
            trial_steps,
            time_step,
            {subcluster: set(candidates) for subcluster, candidates in candidate_sets.items()},
        )

        sure_assignment = dict(trial_steps[time_step])
        if not local_ambiguity:
            return sure_assignment, []

        ambiguous_sets = {subcluster: pruned[subcluster] for subcluster in local_ambiguity}
        ambiguous_assignments = self.enumerate_assignments(graph, ambiguous_sets)

        full_assignments = [dict(sure_assignment | assignment) for assignment in ambiguous_assignments]
        if not full_assignments:
            raise RuntimeError("cache retrieval failed: no assignment candidates")

        unique_assignments = self.unique_assignments(full_assignments)
        choice_index = self.rng.randrange(len(unique_assignments))
        selected = unique_assignments[choice_index]
        alternatives = [
            assignment
            for index, assignment in enumerate(unique_assignments)
            if index != choice_index
        ]
        return selected, alternatives

    def enumerate_assignments(
        self,
        graph: nx.DiGraph,
        ambiguous_sets: dict[int, set[int]],
    ) -> list[dict[int, int]]:
        subclusters = sorted(ambiguous_sets)
        assignments: list[dict[int, int]] = []

        for combination in itertools.product(
            *(sorted(ambiguous_sets[subcluster]) for subcluster in subclusters)
        ):
            assignment = {
                subcluster: neuron
                for subcluster, neuron in zip(subclusters, combination)
            }
            if len(subclusters) > 1:
                clique_assignments = assign_by_max_clique(
                    graph,
                    {subcluster: {assignment[subcluster]} for subcluster in subclusters},
                )
                if len(clique_assignments) < len(subclusters):
                    continue
            assignments.append(assignment)

        if assignments:
            return assignments

        fallback = assign_by_max_clique(graph, ambiguous_sets)
        if len(fallback) == len(ambiguous_sets):
            return [fallback]

        return [
            {
                subcluster: sorted(ambiguous_sets[subcluster])[0]
                for subcluster in subclusters
            }
        ]

    def unique_assignments(
        self,
        assignments: Sequence[dict[int, int]],
    ) -> list[dict[int, int]]:
        seen: set[tuple[tuple[int, int], ...]] = set()
        unique: list[dict[int, int]] = []
        for assignment in assignments:
            key = tuple(sorted(assignment.items()))
            if key in seen:
                continue
            seen.add(key)
            unique.append(dict(assignment))
        return unique

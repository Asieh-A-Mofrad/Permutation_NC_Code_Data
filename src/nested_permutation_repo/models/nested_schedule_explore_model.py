from __future__ import annotations

import itertools
import math
import random

import networkx as nx

from .nested_schedule_model import NestedPermutationScheduleModel
from .permutation_schedule import BlockPermutationSchedule
from .common import NestedModelConfig, assign_by_max_clique


class NestedPermutationScheduleExploreModel(NestedPermutationScheduleModel):
    """Schedule-driven nested model with limited forward lookahead."""

    def __init__(
        self,
        config: NestedModelConfig,
        schedule: BlockPermutationSchedule,
        explore_steps: int = 2,
        max_assignment_branches: int = 64,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(config=config, schedule=schedule, rng=rng)
        if explore_steps <= 0:
            raise ValueError("explore_steps must be positive")
        self.explore_steps = min(explore_steps, config.time_steps - config.retrieval_order - 1)
        self.max_assignment_branches = max_assignment_branches

    def retrieve(
        self,
        cue_message,
        graph: nx.DiGraph,
        debug: bool = False,
    ) -> list[list[int]]:
        active_steps = self.initialize_active_steps_from_cue(cue_message, graph, debug=debug)

        for time_step in range(self.config.retrieval_order, self.config.time_steps):
            candidate_sets, _ = self.candidate_sets_for_time_step(graph, active_steps, time_step)
            self.resolve_time_step_with_exploration(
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

    def resolve_time_step_with_exploration(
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

        if not local_ambiguity:
            return

        ambiguous_sets = {subcluster: candidate_sets[subcluster] for subcluster in local_ambiguity}
        branch_assignments = self.enumerate_assignments(graph, ambiguous_sets)
        if len(branch_assignments) > self.max_assignment_branches:
            branch_assignments = branch_assignments[: self.max_assignment_branches]

        scored_assignments: list[tuple[float, dict[int, int]]] = []
        for assignment in branch_assignments:
            trial_active_steps = [dict(step) for step in active_steps]
            for subcluster, neuron in assignment.items():
                trial_active_steps[time_step][subcluster] = neuron
            score = self.lookahead_score(graph, trial_active_steps, time_step)
            scored_assignments.append((score, assignment))

        scored_assignments.sort(key=lambda item: (item[0], sorted(item[1].items())))
        best_score = scored_assignments[0][0]
        best_assignments = [assignment for score, assignment in scored_assignments if score == best_score]
        chosen = self.rng.choice(best_assignments)
        for subcluster, neuron in chosen.items():
            active_steps[time_step][subcluster] = neuron

        if debug and len(branch_assignments) > 1:
            print(f"exploration chose score {best_score} among {len(branch_assignments)} branches")

    def enumerate_assignments(
        self,
        graph: nx.DiGraph,
        ambiguous_sets: dict[int, set[int]],
    ) -> list[dict[int, int]]:
        subclusters = sorted(ambiguous_sets)
        assignments: list[dict[int, int]] = []
        for combination in itertools.product(*(sorted(ambiguous_sets[subcluster]) for subcluster in subclusters)):
            assignment = {subcluster: neuron for subcluster, neuron in zip(subclusters, combination)}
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
        if fallback:
            return [
                {
                    subcluster: fallback.get(subcluster, sorted(ambiguous_sets[subcluster])[0])
                    for subcluster in subclusters
                }
            ]

        return [
            {
                subcluster: sorted(ambiguous_sets[subcluster])[0]
                for subcluster in subclusters
            }
        ]

    def lookahead_score(
        self,
        graph: nx.DiGraph,
        active_steps: list[dict[int, int]],
        current_time_step: int,
    ) -> float:
        horizon = min(self.config.time_steps - 1, current_time_step + self.explore_steps)
        score = 0.0
        for future_time_step in range(current_time_step + 1, horizon + 1):
            candidate_sets, max_degrees = self.candidate_sets_for_time_step(
                graph,
                active_steps,
                future_time_step,
            )
            degree_penalty = sum(
                max(0, self.config.retrieval_order - max_degrees[subcluster])
                for subcluster in range(self.config.c2)
            )
            ambiguity_penalty = sum(len(candidates) - 1 for candidates in candidate_sets.values())
            score += degree_penalty * 100.0 + ambiguity_penalty

            local_trial_steps = [dict(step) for step in active_steps]
            _, local_ambiguity, pruned = self.prune_candidate_sets(
                graph,
                local_trial_steps,
                future_time_step,
                {subcluster: set(candidates) for subcluster, candidates in candidate_sets.items()},
            )
            score += len(local_ambiguity) * 10.0

            if local_ambiguity:
                ambiguous_sets = {subcluster: pruned[subcluster] for subcluster in local_ambiguity}
                clique_assignments = assign_by_max_clique(graph, ambiguous_sets)
                for subcluster in local_ambiguity:
                    if subcluster in clique_assignments:
                        local_trial_steps[future_time_step][subcluster] = clique_assignments[subcluster]
                    else:
                        local_trial_steps[future_time_step][subcluster] = sorted(pruned[subcluster])[0]

            active_steps = local_trial_steps

        final_step = horizon
        if final_step > current_time_step:
            future_signature_overlap = self.future_signature_overlap(final_step)
            score += future_signature_overlap * 0.1
        return float(score)

    def future_signature_overlap(self, time_step: int) -> float:
        supports: list[set[tuple[int, int]]] = []
        for target_subcluster in range(self.config.c2):
            signature = {
                (past_step % self.config.c1, self.schedule.inverse_map_subcluster(past_step, target_subcluster))
                for past_step in range(time_step - self.config.retrieval_order, time_step)
            }
            supports.append(signature)

        overlap = 0
        for left in range(len(supports)):
            for right in range(left + 1, len(supports)):
                overlap += len(supports[left] & supports[right])
        return overlap

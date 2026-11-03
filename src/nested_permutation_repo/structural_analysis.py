from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
import statistics

from .models import BlockPermutationSchedule, NestedModelConfig
from .models.common import assign_by_max_clique


Channel = tuple[int, int]


@dataclass(frozen=True, slots=True)
class StructuralAnalysis:
    schedule_name: str
    num_sequences: int
    mean_channel_occupancy: float
    max_channel_occupancy: int
    occupancy_std: float
    channel_entropy: float
    lag_balance_score: float
    duplication_rate: float
    mean_channel_density: float
    max_channel_density: float
    approximate_structural_component_error: float
    approximate_structural_sequence_error: float

    def to_json_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def _cluster_index(config: NestedModelConfig, time_step: int, subcluster: int) -> int:
    return (time_step % config.c1) * config.c2 + subcluster


def temporal_channel_occupancy(
    config: NestedModelConfig,
    schedule: BlockPermutationSchedule,
) -> dict[Channel, int]:
    """Count how often one stored sequence uses each temporal cluster-to-cluster channel."""

    occupancy: dict[Channel, int] = {}
    for time_step in range(config.time_steps):
        max_offset = min(config.retrieval_order, config.time_steps - time_step - 1)
        for offset in range(1, max_offset + 1):
            target_time_step = time_step + offset
            for source_subcluster in range(config.c2):
                target_subcluster = schedule.map_subcluster(time_step, source_subcluster)
                channel = (
                    _cluster_index(config, time_step, source_subcluster),
                    _cluster_index(config, target_time_step, target_subcluster),
                )
                occupancy[channel] = occupancy.get(channel, 0) + 1
    return occupancy


def temporal_channel_density(
    config: NestedModelConfig,
    schedule: BlockPermutationSchedule,
    num_sequences: int,
) -> dict[Channel, float]:
    """Approximate channel density after storing num_sequences random messages."""

    if num_sequences <= 0:
        raise ValueError("num_sequences must be positive")

    pair_probability = 1.0 / (config.neurons_per_cluster**2)
    densities: dict[Channel, float] = {}
    for channel, count in temporal_channel_occupancy(config, schedule).items():
        densities[channel] = 1.0 - (1.0 - pair_probability) ** (num_sequences * count)
    return densities


def lag_channel_occupancy(
    config: NestedModelConfig,
    schedule: BlockPermutationSchedule,
) -> dict[int, dict[Channel, int]]:
    """Count lag-specific channel usage for one stored sequence."""

    occupancy: dict[int, dict[Channel, int]] = {}
    for time_step in range(config.time_steps):
        max_offset = min(config.retrieval_order, config.time_steps - time_step - 1)
        for offset in range(1, max_offset + 1):
            lag_counts = occupancy.setdefault(offset, {})
            target_time_step = time_step + offset
            for source_subcluster in range(config.c2):
                target_subcluster = schedule.map_subcluster(time_step, source_subcluster)
                channel = (
                    _cluster_index(config, time_step, source_subcluster),
                    _cluster_index(config, target_time_step, target_subcluster),
                )
                lag_counts[channel] = lag_counts.get(channel, 0) + 1
    return occupancy


def lag_balance_score(
    config: NestedModelConfig,
    schedule: BlockPermutationSchedule,
) -> float:
    """Measure lag-wise imbalance across source-to-target channels."""

    lag_occupancy = lag_channel_occupancy(config, schedule)
    if not lag_occupancy:
        return 0.0

    num_clusters = config.num_clusters
    total_score = 0.0
    for lag, counts in lag_occupancy.items():
        for source_cluster in range(num_clusters):
            max_count = 0
            min_count = None
            for target_cluster in range(num_clusters):
                count = counts.get((source_cluster, target_cluster), 0)
                if count > max_count:
                    max_count = count
                if min_count is None or count < min_count:
                    min_count = count
            if min_count is None:
                min_count = 0
            total_score += max_count - min_count
    return total_score / (len(lag_occupancy) * num_clusters)


def within_window_duplication_rate(
    config: NestedModelConfig,
    schedule: BlockPermutationSchedule,
) -> float:
    """Average redundancy of source subclusters within each retrieval window."""

    if config.retrieval_order <= 1:
        return 0.0

    duplicate_total = 0.0
    count = 0
    for time_step in range(config.retrieval_order, config.time_steps):
        for target_subcluster in range(config.c2):
            sources = []
            for offset in range(1, config.retrieval_order + 1):
                past_step = time_step - offset
                sources.append(schedule.inverse_map_subcluster(past_step, target_subcluster))
            duplicates = config.retrieval_order - len(set(sources))
            duplicate_total += duplicates / (config.retrieval_order - 1)
            count += 1
    return duplicate_total / count if count else 0.0


def approximate_structural_component_error(
    config: NestedModelConfig,
    schedule: BlockPermutationSchedule,
    num_sequences: int,
) -> float:
    """First permutation-aware S-CER approximation based on channel densities."""

    densities = temporal_channel_density(config, schedule, num_sequences)
    target_error_rates: list[float] = []

    for time_step in range(config.retrieval_order, config.time_steps):
        for target_subcluster in range(config.c2):
            target_cluster = _cluster_index(config, time_step, target_subcluster)
            false_match_probability = 1.0
            for past_step in range(time_step - config.retrieval_order, time_step):
                source_subcluster = schedule.inverse_map_subcluster(past_step, target_subcluster)
                source_cluster = _cluster_index(config, past_step, source_subcluster)
                false_match_probability *= densities[(source_cluster, target_cluster)]

            target_error_rates.append(
                1.0 - (1.0 - false_match_probability) ** (config.neurons_per_cluster - 1)
            )

    return statistics.mean(target_error_rates)


def approximate_structural_sequence_error(
    config: NestedModelConfig,
    schedule: BlockPermutationSchedule,
    num_sequences: int,
) -> float:
    component_error = approximate_structural_component_error(config, schedule, num_sequences)
    predicted_components = (config.time_steps - config.retrieval_order) * config.c2
    return 1.0 - (1.0 - component_error) ** predicted_components


def analyze_schedule(
    config: NestedModelConfig,
    schedule: BlockPermutationSchedule,
    num_sequences: int,
) -> StructuralAnalysis:
    occupancy = temporal_channel_occupancy(config, schedule)
    densities = temporal_channel_density(config, schedule, num_sequences)
    occupancy_values = list(occupancy.values())
    density_values = list(densities.values())

    total_occupancy = sum(occupancy_values)
    channel_entropy = 0.0
    for value in occupancy_values:
        probability = value / total_occupancy
        channel_entropy -= probability * math.log(probability, 2)

    return StructuralAnalysis(
        schedule_name=schedule.name,
        num_sequences=num_sequences,
        mean_channel_occupancy=statistics.mean(occupancy_values),
        max_channel_occupancy=max(occupancy_values),
        occupancy_std=statistics.pstdev(occupancy_values),
        channel_entropy=channel_entropy,
        lag_balance_score=lag_balance_score(config, schedule),
        duplication_rate=within_window_duplication_rate(config, schedule),
        mean_channel_density=statistics.mean(density_values),
        max_channel_density=max(density_values),
        approximate_structural_component_error=approximate_structural_component_error(
            config,
            schedule,
            num_sequences,
        ),
        approximate_structural_sequence_error=approximate_structural_sequence_error(
            config,
            schedule,
            num_sequences,
        ),
    )


def sampled_second_order_diagnostics(
    model,
    graph,
    learning_set,
    probe_trials: int = 12,
    seed: int | None = None,
) -> dict[str, float]:
    """Estimate ambiguity and local recoverability on a learned graph.

    This proxy uses true retrieval contexts from sampled stored sequences, so it
    captures second-order effects that are invisible to occupancy-only metrics.
    """

    if probe_trials <= 0:
        raise ValueError("probe_trials must be positive")

    rng = random.Random(seed)
    component_total = 0
    time_step_total = 0
    ambiguous_components = 0
    omitted_true_components = 0
    locally_unique_steps = 0
    clique_recoverable_steps = 0

    for _ in range(probe_trials):
        message = learning_set[rng.randrange(len(learning_set))]
        projected = model.project_message(message)
        true_active_steps = [
            {subcluster: neuron for subcluster, neuron in enumerate(step)}
            for step in projected
        ]

        for time_step in range(model.config.retrieval_order, model.config.time_steps):
            candidate_sets, _ = model.candidate_sets_for_time_step(
                graph,
                true_active_steps,
                time_step,
            )
            true_assignment = true_active_steps[time_step]
            component_total += model.config.c2
            time_step_total += 1

            for subcluster, candidates in candidate_sets.items():
                if len(candidates) > 1:
                    ambiguous_components += 1
                if true_assignment[subcluster] not in candidates:
                    omitted_true_components += 1

            trial_steps = [dict(step) for step in true_active_steps]
            trial_steps[time_step] = {}
            _, local_ambiguity, pruned = model.prune_candidate_sets(
                graph,
                trial_steps,
                time_step,
                {subcluster: set(candidates) for subcluster, candidates in candidate_sets.items()},
            )

            if not local_ambiguity:
                if all(
                    trial_steps[time_step].get(subcluster) == true_assignment[subcluster]
                    for subcluster in range(model.config.c2)
                ):
                    locally_unique_steps += 1
                    clique_recoverable_steps += 1
                continue

            ambiguous_sets = {subcluster: pruned[subcluster] for subcluster in local_ambiguity}
            clique_assignments = assign_by_max_clique(graph, ambiguous_sets)
            recovered = dict(trial_steps[time_step])
            recovered.update(clique_assignments)
            if len(recovered) == model.config.c2 and all(
                recovered[subcluster] == true_assignment[subcluster]
                for subcluster in range(model.config.c2)
            ):
                clique_recoverable_steps += 1

    ambiguity_rate = ambiguous_components / component_total
    omission_rate = omitted_true_components / component_total
    local_unique_rate = locally_unique_steps / time_step_total
    clique_recoverable_rate = clique_recoverable_steps / time_step_total
    ambiguity_burden = (
        omission_rate
        + 0.5 * ambiguity_rate
        + 0.5 * (1.0 - clique_recoverable_rate)
    )

    return {
        "sampled_component_ambiguity_rate": ambiguity_rate,
        "sampled_true_candidate_omission_rate": omission_rate,
        "sampled_local_unique_rate": local_unique_rate,
        "sampled_clique_recoverable_rate": clique_recoverable_rate,
        "sampled_second_order_score": ambiguity_burden,
    }

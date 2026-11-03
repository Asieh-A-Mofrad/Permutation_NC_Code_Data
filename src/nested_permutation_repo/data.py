from __future__ import annotations

import random
from typing import Sequence

from .models import NestedModelConfig


def generate_binary_message(
    config: NestedModelConfig,
    rng: random.Random,
) -> list[int]:
    """Generate one random binary message of the full configured length."""

    return [rng.randint(0, 1) for _ in range(config.full_message_bits)]


def generate_learning_set(
    num_sequences: int,
    config: NestedModelConfig,
    seed: int | None = None,
    unique_on_cue: bool = True,
) -> list[list[int]]:
    """
    Generate a learning set for fair model comparison.

    If ``unique_on_cue`` is enabled, each stored sequence must differ on the
    retrieval cue prefix. This avoids identical initial cues across multiple
    stored sequences.
    """

    if num_sequences <= 0:
        raise ValueError("num_sequences must be positive")

    rng = random.Random(seed)
    learning_set: list[list[int]] = []
    seen_prefixes: set[tuple[int, ...]] = set()
    prefix_length = config.cue_bits if unique_on_cue else config.full_message_bits

    while len(learning_set) < num_sequences:
        message = generate_binary_message(config, rng)
        prefix = tuple(message[:prefix_length])
        if prefix in seen_prefixes:
            continue
        learning_set.append(message)
        seen_prefixes.add(prefix)

    return learning_set


def cue_from_message(message: Sequence[int], config: NestedModelConfig) -> list[int]:
    """Return the retrieval cue used by the nested models."""

    return list(message[: config.cue_bits])


def perturb_cue(
    cue: Sequence[int],
    rng: random.Random,
    *,
    bit_flip_rate: float = 0.0,
    component_erasure_rate: float = 0.0,
    component_bits: int = 1,
) -> list[int]:
    """Apply bit flips and zero-imputed component corruption to a binary cue.

    ``component_erasure_rate`` is kept as the historical parameter name for
    existing experiment configs. In this sequence-memory interface, corrupted
    components are encoded as all-zero bits rather than as masked unknowns.
    """

    if not 0.0 <= bit_flip_rate <= 1.0:
        raise ValueError("bit_flip_rate must be in [0, 1]")
    if not 0.0 <= component_erasure_rate <= 1.0:
        raise ValueError("component_erasure_rate must be in [0, 1]")
    if component_bits <= 0:
        raise ValueError("component_bits must be positive")
    if len(cue) % component_bits != 0:
        raise ValueError("cue length must be divisible by component_bits")

    perturbed = list(cue)
    if bit_flip_rate > 0.0:
        for index, bit in enumerate(perturbed):
            if rng.random() < bit_flip_rate:
                perturbed[index] = 1 - bit

    if component_erasure_rate > 0.0:
        for start in range(0, len(perturbed), component_bits):
            if rng.random() < component_erasure_rate:
                for offset in range(component_bits):
                    perturbed[start + offset] = 0

    return perturbed


def mask_cue_components(
    cue: Sequence[int],
    rng: random.Random,
    *,
    component_mask_rate: float = 0.0,
    component_bits: int = 1,
) -> list[int | None]:
    """Replace selected cue components by unknown bits."""

    if not 0.0 <= component_mask_rate <= 1.0:
        raise ValueError("component_mask_rate must be in [0, 1]")
    if component_bits <= 0:
        raise ValueError("component_bits must be positive")
    if len(cue) % component_bits != 0:
        raise ValueError("cue length must be divisible by component_bits")

    masked: list[int | None] = list(cue)
    if component_mask_rate > 0.0:
        for start in range(0, len(masked), component_bits):
            if rng.random() < component_mask_rate:
                for offset in range(component_bits):
                    masked[start + offset] = None
    return masked

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Iterable, Sequence


Permutation = tuple[int, ...]


def _validate_permutation(permutation: Sequence[int], c2: int) -> Permutation:
    values = tuple(int(value) for value in permutation)
    if len(values) != c2:
        raise ValueError(f"permutation must have length {c2}")
    if sorted(values) != list(range(c2)):
        raise ValueError("permutation must contain each subcluster index exactly once")
    return values


def identity_permutation(c2: int) -> Permutation:
    return tuple(range(c2))


def cyclic_shift_permutation(c2: int, shift: int) -> Permutation:
    return tuple((index + shift) % c2 for index in range(c2))


def all_permutations(c2: int) -> list[Permutation]:
    return [tuple(values) for values in permutations(range(c2))]


@dataclass(frozen=True, slots=True)
class BlockPermutationSchedule:
    """Map source subclusters to target subclusters block by block."""

    c1: int
    c2: int
    block_permutations: tuple[Permutation, ...]
    name: str
    _inverse_block_permutations: tuple[Permutation, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.c1 <= 0 or self.c2 <= 0:
            raise ValueError("c1 and c2 must be positive")
        if not self.block_permutations:
            raise ValueError("block_permutations must not be empty")
        validated = tuple(_validate_permutation(perm, self.c2) for perm in self.block_permutations)
        object.__setattr__(self, "block_permutations", validated)
        inverses = tuple(self._build_inverse(perm) for perm in validated)
        object.__setattr__(self, "_inverse_block_permutations", inverses)

    @staticmethod
    def _build_inverse(permutation: Permutation) -> Permutation:
        inverse = [0] * len(permutation)
        for source, target in enumerate(permutation):
            inverse[target] = source
        return tuple(inverse)

    def block_index(self, time_step: int) -> int:
        return (time_step // self.c1) % len(self.block_permutations)

    def permutation_for_step(self, time_step: int) -> Permutation:
        return self.block_permutations[self.block_index(time_step)]

    def inverse_permutation_for_step(self, time_step: int) -> Permutation:
        return self._inverse_block_permutations[self.block_index(time_step)]

    def map_subcluster(self, time_step: int, subcluster: int) -> int:
        return self.permutation_for_step(time_step)[subcluster]

    def inverse_map_subcluster(self, time_step: int, target_subcluster: int) -> int:
        return self.inverse_permutation_for_step(time_step)[target_subcluster]

    def with_name(self, name: str) -> "BlockPermutationSchedule":
        return BlockPermutationSchedule(
            c1=self.c1,
            c2=self.c2,
            block_permutations=self.block_permutations,
            name=name,
        )

    def to_json_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "c1": self.c1,
            "c2": self.c2,
            "block_permutations": [list(perm) for perm in self.block_permutations],
        }


def identity_schedule(c1: int, c2: int) -> BlockPermutationSchedule:
    return BlockPermutationSchedule(
        c1=c1,
        c2=c2,
        block_permutations=(identity_permutation(c2),),
        name="identity",
    )


def cyclic_shift_schedule(c1: int, c2: int) -> BlockPermutationSchedule:
    """Cycle through all cyclic shifts of the subclusters across blocks."""
    return BlockPermutationSchedule(
        c1=c1,
        c2=c2,
        block_permutations=tuple(cyclic_shift_permutation(c2, shift) for shift in range(c2)),
        name="cyclic_shift",
    )


def constant_shift_schedule(c1: int, c2: int, shift: int) -> BlockPermutationSchedule:
    return BlockPermutationSchedule(
        c1=c1,
        c2=c2,
        block_permutations=(cyclic_shift_permutation(c2, shift),),
        name=f"constant_shift_{shift % c2}",
    )


def explicit_block_schedule(
    c1: int,
    c2: int,
    permutations_by_block: Iterable[Sequence[int]],
    name: str,
) -> BlockPermutationSchedule:
    return BlockPermutationSchedule(
        c1=c1,
        c2=c2,
        block_permutations=tuple(tuple(int(value) for value in perm) for perm in permutations_by_block),
        name=name,
    )

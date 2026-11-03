from __future__ import annotations

import random

from .common import NestedModelConfig
from .nested_schedule_model import NestedPermutationScheduleModel
from .permutation_schedule import identity_schedule


class NestedTournamentModel(NestedPermutationScheduleModel):
    """Identity-schedule special case of the nested permutation family."""

    def __init__(self, config: NestedModelConfig, rng: random.Random | None = None) -> None:
        super().__init__(
            config=config,
            schedule=identity_schedule(config.c1, config.c2),
            rng=rng,
        )

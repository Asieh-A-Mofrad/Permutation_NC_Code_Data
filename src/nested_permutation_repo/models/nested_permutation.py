from __future__ import annotations

import random

from .common import NestedModelConfig
from .nested_schedule_model import NestedPermutationScheduleModel
from .permutation_schedule import cyclic_shift_schedule


class NestedPermutationModel(NestedPermutationScheduleModel):
    """Cyclic-shift schedule introduced as a baseline permutation variant."""

    def __init__(self, config: NestedModelConfig, rng: random.Random | None = None) -> None:
        super().__init__(
            config=config,
            schedule=cyclic_shift_schedule(config.c1, config.c2),
            rng=rng,
        )

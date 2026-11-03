from __future__ import annotations

import unittest
import random

from nested_permutation_repo import (
    NestedModelConfig,
    NestedPermutationModel,
    cue_from_message,
    generate_learning_set,
    mask_cue_components,
    perturb_cue,
)


class MaskedSequenceRetrievalTests(unittest.TestCase):
    def test_sequence_retrieval_accepts_masked_cue_components(self) -> None:
        config = NestedModelConfig(c1=4, c2=3, k=2, sequence_length=24, retrieval_order=3)
        learning_set = generate_learning_set(1, config, seed=7)
        model = NestedPermutationModel(config)
        graph = model.learn(learning_set)

        cue = cue_from_message(learning_set[0], config)
        for offset in range(config.k):
            cue[config.k + offset] = None

        retrieved = model.retrieve(cue, graph)

        self.assertEqual(model.project_message(learning_set[0]), retrieved)

    def test_zero_rate_cue_transforms_do_not_advance_rng(self) -> None:
        cue = [0, 1, 1, 0, 1, 0]
        expected_rng = random.Random(11)
        actual_rng = random.Random(11)

        self.assertEqual(
            cue,
            perturb_cue(
                cue,
                actual_rng,
                bit_flip_rate=0.0,
                component_erasure_rate=0.0,
                component_bits=2,
            ),
        )
        self.assertEqual(
            cue,
            mask_cue_components(
                cue,
                actual_rng,
                component_mask_rate=0.0,
                component_bits=2,
            ),
        )
        self.assertEqual(expected_rng.random(), actual_rng.random())


if __name__ == "__main__":
    unittest.main()

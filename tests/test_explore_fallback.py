import random
import unittest

from nested_permutation_repo import (
    NestedModelConfig,
    NestedPermutationScheduleExploreModel,
    identity_schedule,
)


class ExploreFallbackTests(unittest.TestCase):
    def setUp(self):
        self.config = NestedModelConfig(c1=3, c2=2, k=1, sequence_length=6, retrieval_order=1)
        self.model = NestedPermutationScheduleExploreModel(
            self.config, identity_schedule(3, 2), rng=random.Random(0)
        )
        self.graph = self.model.learn([])

    def test_disconnected_candidates_receive_complete_fallback(self):
        candidates = {0: {4, 5}, 1: {6, 7}}
        assignments = self.model.enumerate_assignments(self.graph, candidates)
        self.assertTrue(assignments)
        for assignment in assignments:
            self.assertEqual(set(assignment), set(candidates))
            for subcluster, neuron in assignment.items():
                self.assertIn(neuron, candidates[subcluster])

    def test_unsupported_cue_does_not_leave_lookahead_state_incomplete(self):
        retrieved = self.model.retrieve([0, 0], self.graph)
        self.assertEqual(len(retrieved), self.config.time_steps)
        self.assertTrue(all(len(step) == self.config.c2 for step in retrieved))


if __name__ == "__main__":
    unittest.main()

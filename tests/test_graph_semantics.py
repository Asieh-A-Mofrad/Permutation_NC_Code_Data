from __future__ import annotations

import unittest

import networkx as nx

from nested_permutation_repo.models.common import (
    NestedModelConfig,
    add_directed_clique,
    add_temporal_edge,
    assign_by_max_clique,
    candidate_set_with_degree,
)


class GraphSemanticsTest(unittest.TestCase):
    def test_temporal_candidate_support_ignores_local_edges(self) -> None:
        config = NestedModelConfig(
            c1=2,
            c2=1,
            k=1,
            sequence_length=3,
            retrieval_order=1,
        )
        graph = nx.DiGraph()
        graph.add_nodes_from(range(config.num_nodes))
        graph.add_edge(0, 2, local=True)
        add_temporal_edge(graph, 0, 3)

        candidates, degree = candidate_set_with_degree(
            graph=graph,
            time_step=1,
            subcluster=0,
            active_context=[0],
            config=config,
        )

        self.assertEqual(candidates, {3})
        self.assertEqual(degree, 1)

    def test_local_clique_assignment_ignores_temporal_edges(self) -> None:
        graph = nx.DiGraph()
        graph.add_nodes_from([0, 2])
        add_temporal_edge(graph, 0, 2)

        temporal_only = assign_by_max_clique(graph, {0: {0}, 1: {2}})
        self.assertLess(len(temporal_only), 2)

        add_directed_clique(graph, [0, 2])
        local_clique = assign_by_max_clique(graph, {0: {0}, 1: {2}})
        self.assertEqual(local_clique, {0: 0, 1: 2})


if __name__ == "__main__":
    unittest.main()

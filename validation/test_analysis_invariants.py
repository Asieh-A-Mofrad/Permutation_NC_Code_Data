"""Check analytical reductions and clamped/typed decoder invariants."""
import csv
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CODE = Path(os.environ.get("NC_CODE_ROOT", ROOT))
sys.path.insert(0, str(CODE / "src"))

import networkx as nx
from nested_permutation_repo.models.clique_memory import (
    CliqueMemory, CliqueConfig, NestedCliqueMemory, NestedCliqueConfig,
)
from nested_permutation_repo.models.common import assign_by_max_clique


class ReviewClarificationTests(unittest.TestCase):
    def test_two_block_second_visits_are_truncated_by_lag(self):
        for c1 in range(3, 9):
            for h in range(1, c1):
                visits = [sum(t+h < 2*c1 for t in [g, g+c1]) for g in range(c1)]
                self.assertEqual(visits.count(2), c1-h)
                self.assertEqual(visits.count(1), h)

    def test_boundary_conditioned_first_order_proxy_matches_all_rules(self):
        c1, c2, r, ell, load = 10, 4, 6, 8, 30
        densities = {n: 1-(1-ell**-2)**(load*n) for n in [1, 2]}
        fixed = []
        for t in range(r, 2*c1):
            support = 1.0
            for h in range(1, r+1):
                occupancy = 2 if (t-h) % c1 < c1-h else 1
                support *= densities[occupancy]
            fixed.append(1-(1-support)**(ell-1))
        fixed_mean = sum(fixed) / len(fixed)
        nonfixed = 1-(1-densities[1]**r)**(ell-1)
        with (ROOT / "validation/revision_validation/multiblock_proxies.csv").open() as handle:
            rows = [row for row in csv.DictReader(handle) if row["blocks"] == "2"]
        self.assertEqual(len(rows), 576)
        for row in rows:
            a, b = row["code"].split("__")
            fraction = sum(x == y for x, y in zip(a, b)) / c2
            self.assertAlmostEqual(float(row["jscer"]), fraction*fixed_mean+(1-fraction)*nonfixed)

    def test_singleton_static_cues_are_clamped_even_without_graph_edges(self):
        models = [CliqueMemory(CliqueConfig(12, 3)),
                  NestedCliqueMemory(NestedCliqueConfig(4, 3, 3))]
        cue = [0, 0, 0, 1, 0, 1] * 6
        for model in models:
            graph = nx.DiGraph()
            graph.add_nodes_from(range(model.config.num_nodes))
            self.assertEqual(model.retrieve(cue, graph), model.project_message(cue))
        self.assertAlmostEqual(.3*(1-1/8), .2625)
        self.assertAlmostEqual(1-(1-.3*(1-1/8))**12, .9741092699952492)

    def test_tuple_clique_call_is_a_completeness_check_including_singletons(self):
        for n in range(1, 7):
            graph = nx.DiGraph()
            for i in range(n):
                for j in range(n):
                    if i != j:
                        graph.add_edge(i, j, local=True)
            candidates = {i: {i} for i in range(n)}
            self.assertEqual(len(assign_by_max_clique(graph, candidates)), n)
            if n > 1:
                graph.remove_edge(0, 1)
                graph.remove_edge(1, 0)
                self.assertLess(len(assign_by_max_clique(graph, candidates)), n)


if __name__ == "__main__":
    unittest.main()

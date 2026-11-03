"""Focused checks for the new validation exports and summary statistics."""
import csv
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("revision_summary",ROOT/"summarize_revision_validation.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class ValidationTests(unittest.TestCase):
    def test_average_ranks_with_ties(self):
        self.assertEqual(summary.ranks([3,1,1]),[3,1.5,1.5])
        self.assertAlmostEqual(summary.rho([1,2,3],[3,2,1]),-1)

    def test_paired_interval_does_not_treat_queries_as_independent(self):
        rows=[dict(seed=str(i),family=f,ser=str(i/10)) for i in range(10) for f in ["a","b"]]
        result=summary.paired(rows,"a","b","ser")
        self.assertEqual(result["n"],10)
        self.assertEqual((result["mean"],result["lower"],result["upper"]),(0,0,0))

    def test_each_rule_has_twenty_unique_heldout_seeds(self):
        rows=[r for r in summary.read("heldout") if r["decoder"]=="winner"]
        groups={}
        for row in rows:
            groups.setdefault((row["block0"],row["block1"]),[]).append(int(row["seed"]))
        self.assertEqual(len(groups),576)
        for seeds in groups.values():
            self.assertEqual(sorted(seeds),list(range(10,30)))

    def test_budget_and_shard_failure_accounting(self):
        for row in summary.read("matched_budget"):
            self.assertLessEqual(float(row["edges"]),float(row["budget"]))
            self.assertEqual(row["typed_edges"],row["edges"])
            if row["family"]!="feedback":
                count=int(row["owner_identity_failures"])+int(row["owner_cyclic_failures"])
                self.assertAlmostEqual(float(row["ser"])*int(row["load"]),count)

    def test_effective_perturbation_probabilities(self):
        for row in summary.read("supplement"):
            if row["study"]=="fixed_horizon":
                continue
            p,q=float(row["setting"]),float(row["effective_rate"])
            actual=1-(1-p)**3 if row["study"]=="bit_flip" else p*7/8 if row["study"]=="zero" else p
            self.assertAlmostEqual(actual,q)

    def test_two_block_reduction(self):
        from collections import Counter
        counts=Counter()
        proxy={}
        for row in summary.read("multiblock_proxies"):
            if row["blocks"]!="2":
                continue
            a,b=row["code"].split("__")
            f=sum(x==y for x,y in zip(a,b))
            counts[f]+=1
            self.assertAlmostEqual(float(row["jlag"]),1+0.65*f/4)
            self.assertAlmostEqual(float(row["jdup"]),1-(1-f/4)/14)
            proxy.setdefault(f,float(row["jscer"]))
            self.assertAlmostEqual(float(row["jscer"]),proxy[f])
        self.assertEqual(counts,{0:216,1:192,2:144,4:24})

    def test_three_block_admissible_proxy_remains_degenerate(self):
        rows=[r for r in summary.read("multiblock_proxies") if r["blocks"]=="3" and r["max_occupancy"]=="1"]
        self.assertEqual(len(rows),12)
        for row in rows:
            self.assertAlmostEqual(float(row["jlag_admissible"]),0.35)
            self.assertAlmostEqual(float(row["jdup"]),11/12)

    def test_static_full_coverage_metrics_and_budgets(self):
        rows=summary.read("static_coverage")
        self.assertEqual(len(rows),240)
        for row in rows:
            self.assertLessEqual(int(row["bank_edges"]),int(row["baseline_edges"]))
            for key,load_key in [("single_per","baseline_load"),("bank_per","load")]:
                failures=float(row[key])*int(row[load_key])
                self.assertAlmostEqual(failures,round(failures))


if __name__=="__main__":
    unittest.main()

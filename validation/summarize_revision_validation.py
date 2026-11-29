#!/usr/bin/env python3
"""Summarize completed validation files without reselection of tested schedules."""
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import statistics as st
from journal_tables import render as render_journal_table
from journal_tables import deduplicate_noiseless_rows

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "revision_validation"


def read(name):
    with (OUT / (name + ".csv")).open() as handle:
        return list(csv.DictReader(handle))


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, group in sorted(groups.items()):
        entry = dict(zip(keys, key), n=len(group))
        for field in group[0]:
            if field in keys:
                continue
            try:
                values = [float(row[field]) for row in group]
            except ValueError:
                continue
            entry[field + "_mean"] = st.mean(values)
            entry[field + "_std"] = st.stdev(values) if len(values)>1 else 0
        result.append(entry)
    return result


def paired(rows, left, right, metric, condition=lambda r: True):
    a = {r["seed"]:float(r[metric]) for r in rows if r["family"]==left and condition(r)}
    b = {r["seed"]:float(r[metric]) for r in rows if r["family"]==right and condition(r)}
    assert a.keys()==b.keys()
    differences = [a[k]-b[k] for k in sorted(a)]
    rng = random.Random(20261103)
    boot = sorted(st.mean(rng.choices(differences,k=len(differences))) for _ in range(10000))
    return dict(left=left,right=right,metric=metric,n=len(differences),mean=st.mean(differences),
                lower=boot[249],upper=boot[9749],per_seed=differences)


def ranks(values):
    order = sorted(range(len(values)),key=values.__getitem__)
    output = [0.0]*len(values)
    i = 0
    while i<len(order):
        j = i+1
        while j<len(order) and values[order[j]]==values[order[i]]:
            j += 1
        for k in order[i:j]:
            output[k] = (i+j+1)/2
        i = j
    return output


def rho(a,b):
    x,y = ranks(a),ranks(b)
    return st.correlation(x,y)


def cell(row,key,digits=3):
    return f"${row[key+'_mean']:.{digits}f} \\pm {row[key+'_std']:.{digits}f}$"


def table(filename,caption,label,columns,lines):
    content = render_journal_table(caption,label,columns,lines)
    (OUT / filename).write_text(content)


def main():
    held = read("heldout")
    assert len(held)==11640, "Wait for all 576 rules and three decoder families to finish"
    assert len(read("resource_sweep"))==600 and len(read("matched_budget"))==160 and len(read("supplement"))==400
    # 576 winner rules x 20 seeds; no new winner is selected on these test data.
    rules = aggregate([r for r in held if r["decoder"]=="winner"],["block0","block1"])
    assert len(rules)==576 and all(r["n"]==20 for r in rules)
    dev = {}
    for row in csv.DictReader((ROOT/"schedule_summary.csv").open()):
        dev.setdefault((row["block_0"],row["block_1"]),row)
    correlations = {}
    for subset in ["all", "balanced"]:
        selected = [r for r in rules if subset=="all" or float(dev[r["block0"],r["block1"]]["max_channel_occupancy_mean"])==1]
        x = [float(dev[r["block0"],r["block1"]]["sampled_second_order_score_mean"]) for r in selected]
        correlations[subset] = dict(n=len(selected),ser=rho(x,[r["ser_mean"] for r in selected]),cer=rho(x,[r["cer_mean"] for r in selected]))
    decoder = aggregate([r for r in held if r["family"]!="rule"],["family","decoder"])
    supp = read("supplement")
    supplement = aggregate(supp,["study","family","effective_rate","setting"])
    resource = aggregate(read("resource_sweep"),["family","load"])
    budgets = aggregate(read("matched_budget"),["family","baseline_load"])
    static_rows=read("static_coverage")
    assert len(static_rows)==240
    static_coverage=aggregate(static_rows,["kind","mode","baseline_load"])
    differences = {}
    for d in ["winner","cache","explore"]:
        for metric in ["ser","cer"]:
            differences[d+"_"+metric] = paired(held,"selected","cyclic",metric,lambda r,d=d:r["decoder"]==d)
    # Predefined graph-level comparisons; percentile bootstrap is descriptive,
    # not multiplicity-adjusted confirmatory testing across all candidate rules.
    common_diffs = {}
    raw_resource = read("resource_sweep")
    for load in [10,20,30,40,50]:
        for metric in ["ser","cer"]:
            common_diffs[f"cyclic_identity_{load}_{metric}"] = paired(raw_resource,"cyclic","identity",metric,lambda r,load=load:int(r["load"])==load)
    for study in ["fixed_horizon","bit_flip","zero","mask"]:
        settings=sorted({r["setting"] for r in supp if r["study"]==study})
        for setting in settings:
            for metric in ["ser","cer"]:
                common_diffs[f"{study}_{setting}_{metric}"]=paired(supp,"cyclic","identity",metric,lambda r,study=study,setting=setting:r["study"]==study and r["setting"]==setting)
    capacity = []
    for family in sorted({r["family"] for r in resource}):
        group = [r for r in resource if r["family"]==family]
        for epsilon in [0.05,0.1]:
            acceptable = [r for r in group if r["ser_mean"]<=epsilon]
            maximum = max((int(r["load"]) for r in acceptable),default=0)
            capacity.append(dict(family=family,epsilon=epsilon,largest_tested_load=maximum,right_censored=maximum==50))
    summary = dict(protocol=dict(development_seeds=list(range(10)),test_seeds=list(range(10,30)),
        queries="each stored sequence once; random ties fixed per seed and query index",bootstrap_replicates=10000,
        primary_comparison="frozen selected versus cyclic winner SER",selection="no schedule or decoder is reselected on test seeds"),
        decoder=decoder,paired=differences,common_load_paired=common_diffs,diagnostic_correlations=correlations,
        resource=resource,budgets=budgets,supplement=supplement,capacity=capacity,static_coverage=static_coverage)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    names={"identity":"Identity","cyclic":"Cyclic shift","selected":"Frozen searched"}
    table("heldout_table.tex","Held-out decoder validation: seeds 10--29, all 30 stored sequences queried once per seed. Amb. is the mean cumulative count of pre-pruning ambiguous subcluster instances across executed suffix evaluations, including cache rewinds and explore lookahead branches; it can exceed the 56 subclusters in one forward pass. Rewinds and branches are per-query means, not timing benchmarks.","tab:decoder-comparison",
        ["Schedule / decoder","SER","CER","Amb.","Rewinds","Branches"],
        [[names[f]+" / "+d,cell(r,"ser"),cell(r,"cer",4),f"{r['ambiguous_sets_mean']:.2f}",f"{r['rewinds_mean']:.2f}",f"{r['lookahead_branches_mean']:.2f}"] for f in ["identity","cyclic","selected"] for d in ["winner","cache","explore"] for r in decoder if r["family"]==f and r["decoder"]==d])
    order=[r for r in supplement if r["study"]=="fixed_horizon"]
    lines=[]
    for value in range(3,8):
        pair={r["family"]:r for r in order if int(r["setting"])==value}
        lines.append([str(value),cell(pair["identity"],"ser"),cell(pair["cyclic"],"ser"),cell(pair["identity"],"cer",4),cell(pair["cyclic"],"cer",4),cell(pair["identity"],"edges",1),cell(pair["cyclic"],"edges",1)])
    table("fixed_horizon_table.tex","Fixed seven-step exact cue and identical thirteen-step scored suffix; 20 stored sequences per seed, all queried, seeds 0--9. Each graph uses only its specified lookback $r$.","tab:fixed-horizon",["$r$","Identity SER","Cyclic SER","Identity CER","Cyclic CER","Identity edges","Cyclic edges"],lines)
    lines=[]
    labels={"identity_bank":"4 identity","mixed_bank":"2 identity + 2 cyclic","cyclic_bank":"4 cyclic","feedback":"Feedback (3+3)"}
    for load in [10,20,30,40]:
        for family in labels:
            row=next(r for r in budgets if r["family"]==family and int(r["baseline_load"])==load)
            lines.append([str(load),labels[family],cell(row,"load",1),cell(row,"edges",1),cell(row,"ser",4),cell(row,"cer",4)])
    table("budget_controls_table.tex","Exhaustive-query controls under the same per-seed single-identity edge budgets (seeds 0--9). Every selected load maximizes the stored count subject to its budget over loads 1--80. Banks allocate 1280 vertices; feedback allocates 320. Typed-edge sums equal directed-pair counts. Mixed modules use (identity, identity, cyclic, cyclic), unlike the alternating sampled-query bank.","tab:budget-controls",["Baseline $M$","Architecture","Retained $M'$","Edges","SER","CER"],lines)
    lines=[]
    for kind,label in [("bit_flip","Bit flips"),("zero","Zero imputation"),("mask","Masking")]:
        for q in [0,0.05,0.1,0.15,0.2]:
            pair={r["family"]:r for r in supplement if r["study"]==kind and abs(float(r["effective_rate"])-q)<1e-9}
            lines.append([label,f"{q:.2f}",cell(pair["identity"],"ser"),cell(pair["cyclic"],"ser"),cell(pair["identity"],"cer",4),cell(pair["cyclic"],"cer",4)])
    table("matched_noise_table.tex","Matched expected changed/masked fractions $q$, all 20 stored queries per seed, seeds 0--9. Bit-flip probability is $1-(1-q)^{1/3}$; zero-imputation probability is $q/(1-1/8)$; mask probability is $q$. The common zero-rate row is shown once. Baselines differ from sampled-query Table~\\ref{tab:load} and fixed-horizon Table~\\ref{tab:fixed-horizon} for the protocol reasons in Section~\\ref{sec:protocol}. Prefix reconstruction is in Table~\\ref{tab:prefix-mask}; equal fractions do not equate corruption and missing-information severity.","tab:matched-noise",["Condition","$q$","Identity SER","Cyclic SER","Identity CER","Cyclic CER"],deduplicate_noiseless_rows(lines))
    lines=[]
    for q in [0.05,0.1,0.15,0.2]:
        pair={r["family"]:r for r in supplement if r["study"]=="mask" and abs(float(r["effective_rate"])-q)<1e-9}
        lines.append([f"{q:.2f}",cell(pair["identity"],"prefix_cer",4),cell(pair["cyclic"],"prefix_cer",4),cell(pair["identity"],"unknown_prefix_cer",4),cell(pair["cyclic"],"unknown_prefix_cer",4)])
    table("prefix_table.tex","Prefix reconstruction under component masking. All-cue CER scores all 24 prefix components; masked-only CER scores only components masked in that seed. Values average seed-level conditional rates over seeds 0--9, all stored queries visited once.","tab:prefix-mask",["$q$","Identity all-cue CER","Cyclic all-cue CER","Identity masked-only CER","Cyclic masked-only CER"],lines)
    labels_all={"identity":"Single identity","cyclic":"Single cyclic","identity_bank":"4 identity","mixed_bank":"2 identity + 2 cyclic","cyclic_bank":"4 cyclic","vertex_matched":"Single identity, $c_1=40$"}
    lines=[]
    for family,label in labels_all.items():
        row=next(r for r in resource if r["family"]==family and int(r["load"])==40)
        lines.append([label,str(int(row["nodes_mean"])),cell(row,"typed_edges",1),cell(row,"ser",4),f"{row['bits_per_edge_mean']:.3f}",f"{row['suffix_bits_per_edge_mean']:.3f}",f"{row['bits_per_potential_pair_mean']:.4f}"])
    table("accounting_table.tex","Resource accounting at common load $M=40$, all stored queries, seeds 0--9. Edges are $|E_{\\rm loc}|+|E_{\\rm temp}|$, equal to the union count. $B=MLk$ and $B_s=M(L-rc_2)k$ are nominal input and suffix bits. $P=\\sum_m n_m(n_m-1)$ is an unconstrained all-pairs denominator, not the structurally admissible channel count. It includes unvisited vertices but excludes cross-module pairs. The $c_1=40$ control changes reuse, leaves half its superclusters unvisited, and increases $P$ roughly sixteen-fold. For protocol differences from Table~\\ref{tab:load}, see Section~\\ref{sec:protocol}.","tab:resource-accounting",["Architecture","Vertices","Typed edges","SER","$B/E$","$B_s/E$","$B/P$"],lines)
    lines=[]
    for family,label in labels_all.items():
        entries=[r for r in capacity if r["family"]==family]
        vals=[next(r for r in entries if r["epsilon"]==e) for e in [0.05,0.1]]
        lines.append([label,*[(r"$\geq 50$" if v["right_censored"] else str(v["largest_tested_load"])) for v in vals]])
    table("capacity_table.tex","Largest tested common load with mean SER at or below each threshold, on the grid $5,10,\\ldots,50$ (seeds 0--9, all queries). These are descriptive grid operating points, not continuous or asymptotic capacity estimates. The banks use four times as many vertices and are not edge-matched in this table; $\\geq50$ denotes right censoring.","tab:grid-capacity",["Architecture","SER $\\leq0.05$","SER $\\leq0.10$"],lines)
    # Complete numerical CER support for the historical sampled-query tables.
    legacy=json.loads((ROOT/"study_aggregates.json").read_text())
    convert=lambda row:{key:float(value) if key.endswith(("_mean","_std")) else value for key,value in row.items()}
    lines=[]
    for dataset,label,main,xkey in [("budget","Single cyclic","permutation","baseline_sequences"),("mixed","Mixed bank","hyper","baseline_sequences"),("permutation_bank","Cyclic bank","hyper","baseline_sequences"),("clique","Clique bank","modular","baseline_patterns"),("nested_clique","Nested-clique bank","modular","baseline_patterns")]:
        for row in map(convert,legacy[dataset]["rows"]):
            lines.append([label,row[xkey],cell(row,"baseline_cer",4),cell(row,main+"_cer",4)])
    table("legacy_cer_table.tex","Component errors for sampled-query development budget comparisons, twenty with-replacement queries per seed. Static rows score all pattern components; sequence rows score only the suffix. Baseline is single identity for single-cyclic and mixed-bank rows, single cyclic for cyclic-bank rows, and the corresponding single static model otherwise.","tab:legacy-cer",["Comparison","Baseline load","Baseline CER","Comparison CER"],lines)
    lines=[]
    for row in map(convert,legacy["order"]["rows"]):
        lines.append([row["retrieval_order"],cell(row,"baseline_ser"),cell(row,"permutation_ser"),cell(row,"baseline_cer",4),cell(row,"permutation_cer",4)])
    table("legacy_order_table.tex","Sampled-query variable-prefix order sweep: 20 queries per seed, seeds 0--9. Prefix length is $r$ and scored suffix length $T-r=20-r$; use Table~\\ref{tab:fixed-horizon} for exhaustive queries at a fixed horizon.","tab:legacy-order",["$r$","Identity SER","Cyclic SER","Identity CER","Cyclic CER"],lines)
    lines=[]
    for dataset,label in [("bit_flip","Bit flips"),("zero","Zero imputation"),("mask","Masking")]:
        for row in map(convert,legacy[dataset]["rows"]):
            key=next(k for k in ["value","noise_rate","perturbation_rate","bit_flip_rate","component_zero_rate","component_mask_rate","component_erasure_rate"] if k in row)
            lines.append([label,f"{float(row[key]):.2f}",cell(row,"baseline_cer",4),cell(row,"permutation_cer",4)])
    table("legacy_noise_cer_table.tex","CER for the nominal-rate development table (20 with-replacement queries, seeds 0--9). Changed-component fractions differ by condition. The identical zero-rate baseline is shown once.","tab:legacy-noise-cer",["Condition","Nominal $p$","Identity CER","Cyclic CER"],deduplicate_noiseless_rows(lines))
    controls=[]
    for dataset,label,load,main in [("mixed","Mixed bank",20,"hyper"),("mixed","Mixed bank",40,"hyper"),("permutation_bank","Cyclic bank",40,"hyper"),("clique","Clique bank",40,"modular"),("nested_clique","Nested-clique bank",30,"modular"),("nested_clique","Nested-clique bank",40,"modular")]:
        row=convert(next(r for r in legacy[dataset]["rows"] if int(r.get("baseline_sequences",r.get("baseline_patterns")))==load))
        controls.append([label+", load "+str(load),*[cell(row,key) for key in [main+"_ser","random_ser","best_single_ser","oracle_ser"]]])
    table("legacy_controls_table.tex","Sampled-query selector controls, mean $\\pm$ seed-level SD. Sequence rows use SER; static rows use PER. Nested-clique load 30 illustrates an intermediate regime; load 40 is also shown. The cyclic-bank reference is single cyclic, whereas the mixed-bank reference is single identity.","tab:modular-controls",["Setting","Cue-routed bank","Random module","Best fixed (post hoc)","Oracle module"],controls)
    cached=OUT/"static_component_controls.json"
    if not cached.exists():
        exports=[]
        for kind in ["clique","nested_clique"]:
            for unit in ["mask","zero"]:
                folder=f"paper_fixed_budget_{kind}_modular_{unit}_component_er0p3_controls_10seeds"
                code = ROOT.parent if (ROOT.parent/"src/nested_permutation_repo").is_dir() else ROOT.parent.parent/"nested_permutation_repo"
                source=code/"experiments/results"/folder/"aggregate_summary.csv"
                row=next(r for r in csv.DictReader(source.open()) if r["baseline_patterns"]=="40")
                exports.append(dict(kind=kind,unit=unit,source=folder,**row))
        cached.write_text(json.dumps(exports,indent=2)+"\n")
    lines=[]
    for raw in json.loads(cached.read_text()):
        row=convert(raw)
        reference=convert(next(r for r in legacy[raw["kind"]]["rows"] if r["baseline_patterns"]=="40"))
        for key in ["matched_modular_patterns_mean","baseline_edges_mean","modular_edges_mean"]:
            assert row[key]==reference[key]
        if raw["unit"] == "mask":
            lines.append([( "Nested clique" if raw["kind"]=="nested_clique" else "Clique")+" / mask",cell(row,"baseline_cer",4),cell(row,"modular_cer",4)])
    table("static_component_cer_table.tex","Sampled-query whole-component masking at rate 0.3 and baseline load 40, twenty queries per seed. Pattern and edge counts match the corresponding main static budget rows. Decoder-inactive zero imputation has analytical CER $0.2625$ and PER $0.9741$; repeated Monte Carlo rows are omitted, with raw outputs retained in the archive.","tab:static-component-cer",["Memory / perturbation","Single CER","Bank CER"],lines)
    for kind,label in [("clique","clique"),("nested_clique","nested-clique")]:
        lines=[]
        for load in [10,20,30,40]:
            for mode,name in [("bit_mask","Bit mask"),("component_mask","Component mask")]:
                row=next(r for r in static_coverage if r["kind"]==kind and r["mode"]==mode and int(r["baseline_load"])==load)
                lines.append([str(load),name,cell(row,"single_per"),cell(row,"bank_per"),cell(row,"single_cer",4),cell(row,"bank_cer",4)])
        table("static_coverage_"+kind+"_table.tex","Exhaustive-query "+label+" masking under the development per-seed edge budgets, seeds 0--9. Each retained pattern receives one independently generated perturbation at probability 0.3 per bit or component. Full query coverage does not average every mask. PER scores the whole pattern. Static zero imputation returns the clamped cue, with graph-independent analytical CER $0.2625$ and PER $0.9741$; empirical outputs remain archived.","tab:coverage-"+kind,["Baseline $M$","Condition","Single PER","Bank PER","Single CER","Bank CER"],lines)
    print(json.dumps({"decoder_comparisons":len(decoder),"heldout_rules":len(rules),"paired_comparisons":len(common_diffs)+len(differences),"diagnostic_correlations":correlations},indent=2))


if __name__=="__main__":
    main()

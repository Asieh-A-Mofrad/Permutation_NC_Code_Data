#!/usr/bin/env python3
"""Run supplementary synthetic-memory validation experiments.

Run with Python >=3.10 and NetworkX 3.2.1. No plotting dependencies are needed.
Held-out data are not used to select a new schedule.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("phase", choices=["heldout", "controls", "supplement", "proxies", "budget", "checks", "static"])
parser.add_argument("--code-root", type=Path, default=ROOT)
parser.add_argument("--output-dir", type=Path, default=ROOT / "reruns/revision_validation")
args = parser.parse_args()
sys.path.insert(0, str(args.code_root / "src"))
import networkx as nx
from nested_permutation_repo import (
    NestedModelConfig, NestedPermutationScheduleModel,
    NestedPermutationScheduleCacheModel, NestedPermutationScheduleExploreModel,
    MixtureMemory, explicit_block_schedule, identity_schedule,
    cyclic_shift_schedule, generate_learning_set,
)
from nested_permutation_repo.data import perturb_cue, mask_cue_components
from nested_permutation_repo.models.common import edge_has_type, add_directed_clique, add_temporal_edge
from nested_permutation_repo.structural_analysis import analyze_schedule, lag_channel_occupancy

OUT = args.output_dir
OUT.mkdir(parents=True, exist_ok=True)
CONFIG = NestedModelConfig(10, 4, 3, 80, 6)
SELECTED = ((0, 1, 2, 3), (2, 0, 3, 1))
METRICS = ["ser", "cer", "prefix_cer", "unknown_prefix_cer", "edges", "typed_edges",
           "nodes", "bits_per_edge", "suffix_bits_per_edge", "bits_per_potential_pair",
           "support_calls", "ambiguous_sets", "rewinds", "lookahead_branches", "seconds"]


class Instrument:
    def reset_effort(self):
        self.effort = dict.fromkeys(["support_calls", "ambiguous_sets", "rewinds", "lookahead_branches"], 0)

    def candidate_sets_for_time_step(self, *a, **kw):
        result = super().candidate_sets_for_time_step(*a, **kw)
        self.effort["support_calls"] += 1
        self.effort["ambiguous_sets"] += sum(len(s) > 1 for s in result[0].values())
        return result

    def find_earliest_cache(self, *a, **kw):
        result = super().find_earliest_cache(*a, **kw)
        self.effort["rewinds"] += result is not None
        return result

    def lookahead_score(self, *a, **kw):
        self.effort["lookahead_branches"] += 1
        return super().lookahead_score(*a, **kw)


CLASSES = {name: type("Measured" + name, (Instrument, cls), {}) for name, cls in [
    ("winner", NestedPermutationScheduleModel), ("cache", NestedPermutationScheduleCacheModel),
    ("explore", NestedPermutationScheduleExploreModel)]}


class FeedbackWinner(Instrument, NestedPermutationScheduleModel):
    """Nested identity extension of the 2021 two-stage feedback rule (3+3).

    Forward lags 1..3 provide the first candidate set. Only if ambiguous,
    outgoing links to past lags 4..6 supply the second maximization.
    This is an explicitly defined adaptation, not a rerun of the 2021 settings.
    """
    def learn(self, learning_set):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(self.config.num_nodes))
        for message in learning_set:
            active = self.project_message(message)
            for t, nodes in enumerate(active):
                add_directed_clique(graph, nodes)
                for h in range(1, min(6, self.config.time_steps-1-t)+1):
                    for u in range(self.config.c2):
                        source, target = nodes[u], active[t+h][u]
                        add_temporal_edge(graph, source if h <= 3 else target, target if h <= 3 else source)
        return graph

    def candidate_sets_for_time_step(self, graph, active, t):
        candidates, degrees = {}, {}
        for v in range(self.config.c2):
            base = ((t % self.config.c1)*self.config.c2+v)*self.config.neurons_per_cluster
            nodes = range(base, base+self.config.neurons_per_cluster)
            incoming = {n: sum(edge_has_type(graph,active[t-h][v],n,"temporal") for h in range(1,4)) for n in nodes}
            best = max(incoming.values())
            keep = {n for n in nodes if incoming[n] == best}
            if len(keep) > 1:
                outgoing = {n: sum(edge_has_type(graph,n,active[t-h][v],"temporal") for h in range(4,7)) for n in keep}
                second = max(outgoing.values())
                keep = {n for n in keep if outgoing[n] == second}
            else:
                second = 0
            candidates[v], degrees[v] = keep, best+second
        self.effort["support_calls"] += 1
        self.effort["ambiguous_sets"] += sum(len(s)>1 for s in candidates.values())
        return candidates, degrees


def model(family, seed, config=CONFIG, decoder="winner", blocks=None):
    if blocks is not None:
        schedule = explicit_block_schedule(config.c1, config.c2, blocks, family)
    elif family == "identity":
        schedule = identity_schedule(config.c1, config.c2)
    elif family == "selected":
        schedule = explicit_block_schedule(config.c1, config.c2, SELECTED, family)
    else:
        schedule = cyclic_shift_schedule(config.c1, config.c2)
    result = CLASSES[decoder](config, schedule, rng=random.Random(seed))
    result.reset_effort()
    return result


def evaluate(m, graph, learning, seed, start=None, transform=None):
    c = m.config
    start = c.retrieval_order if start is None else start
    errors = prefix_errors = masked_errors = masked_total = failures = 0
    effort = dict.fromkeys(["support_calls", "ambiguous_sets", "rewinds", "lookahead_branches"], 0)
    elapsed = 0.0
    for index, message in enumerate(learning):
        m.rng = random.Random(100000 * seed + index)
        m.reset_effort()
        expected = m.project_message(message)
        cue = list(message[:start * c.c2 * c.k])
        if transform:
            cue = transform(cue, random.Random(700000 * seed + index))
        before = time.perf_counter()
        if start == c.retrieval_order:
            retrieved = m.retrieve(cue, graph)
        else:
            # Fixed seven-step ground-truth prefix; only the preceding r steps
            # enter support evaluation. The learned graph still uses its own r.
            active = [dict(enumerate(step)) if t < start else {} for t, step in enumerate(expected)]
            for t in range(start, c.time_steps):
                candidates, _ = m.candidate_sets_for_time_step(graph, active, t)
                m.resolve_time_step_from_candidates(graph, active, t, candidates)
            retrieved = [[active[t][v] for v in range(c.c2)] for t in range(c.time_steps)]
        elapsed += time.perf_counter() - before
        count = sum(x != y for a, b in zip(expected[start:], retrieved[start:]) for x, y in zip(a, b))
        errors += count
        failures += count > 0
        for t in range(start):
            for v in range(c.c2):
                wrong = expected[t][v] != retrieved[t][v]
                prefix_errors += wrong
                offset = (t * c.c2 + v) * c.k
                if any(b is None for b in cue[offset:offset + c.k]):
                    masked_total += 1
                    masked_errors += wrong
        for key in effort:
            effort[key] += m.effort[key]
    n = len(learning)
    edges = graph.number_of_edges()
    typed = sum(bool(d.get("local")) + bool(d.get("temporal")) for _, _, d in graph.edges(data=True))
    row = dict(ser=failures/n, cer=errors/(n*(c.time_steps-start)*c.c2),
               prefix_cer=prefix_errors/(n*start*c.c2),
               unknown_prefix_cer=masked_errors/masked_total if masked_total else 0.0,
               edges=edges, typed_edges=typed, nodes=graph.number_of_nodes(),
               bits_per_edge=n*c.full_message_bits/edges,
               suffix_bits_per_edge=n*(c.time_steps-start)*c.c2*c.k/edges,
               bits_per_potential_pair=n*c.full_message_bits/(c.num_nodes*(c.num_nodes-1)),
               seconds=elapsed/n)
    row.update({key: value/n for key, value in effort.items()})
    return row


def output(name, fields):
    handle = (OUT / (name + ".csv")).open("w", newline="")
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    return handle, writer


def heldout():
    handle, writer = output("heldout", ["seed", "family", "decoder", "block0", "block1", *METRICS])
    permutations = list(itertools.permutations(range(4)))
    schedules = [("selected", SELECTED), ("cyclic", (permutations[0], (1, 2, 3, 0))), ("identity", (permutations[0], permutations[0]))]
    seen = {b for _, b in schedules}
    schedules += [("rule", blocks) for blocks in itertools.product(permutations, repeat=2) if blocks not in seen]
    learning = {seed: generate_learning_set(30, CONFIG, seed=seed, unique_on_cue=True) for seed in range(10, 30)}
    for index, (family, blocks) in enumerate(schedules):
        for seed, messages in learning.items():
            for decoder in (["winner", "cache", "explore"] if family != "rule" else ["winner"]):
                m = model(family, seed, decoder=decoder, blocks=blocks)
                row = evaluate(m, m.learn(messages), messages, seed)
                writer.writerow(dict(seed=seed, family=family, decoder=decoder,
                                     block0="".join(map(str, blocks[0])), block1="".join(map(str, blocks[1])), **row))
        handle.flush()
        if index < 3 or (index+1) % 24 == 0:
            print(f"held-out: {index+1}/576 fixed rules complete", flush=True)
    handle.close()


def controls():
    handle, writer = output("resource_sweep", ["seed", "family", "load", "owner_identity_failures", "owner_cyclic_failures", *METRICS])
    for seed in range(10):
        population = generate_learning_set(50, CONFIG, seed=seed, unique_on_cue=True)
        for load in [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]:
            messages = population[:load]
            for family in ["identity", "cyclic", "identity_bank", "mixed_bank", "cyclic_bank", "vertex_matched"]:
                if family.endswith("bank"):
                    kinds = ["identity"]*4 if family == "identity_bank" else ["cyclic"]*4 if family == "cyclic_bank" else ["identity", "identity", "cyclic", "cyclic"]
                    models = [model(kind, seed) for kind in kinds]
                    bank = MixtureMemory(CONFIG, models)
                    graphs = bank.learn(messages)
                    totals = dict.fromkeys(METRICS, 0.0)
                    owner_failures = dict(identity=0, cyclic=0)
                    for index, message in enumerate(messages):
                        cue = message[:CONFIG.cue_bits]
                        for m in models:
                            m.rng = random.Random(seed*100000 + index)
                            m.reset_effort()
                        before = time.perf_counter()
                        result = bank.retrieve_with_scores(cue, graphs)
                        totals["seconds"] += time.perf_counter()-before
                        expected = models[0].project_message(message)
                        errors = sum(x != y for a,b in zip(expected[6:], result.best.retrieved[6:]) for x,y in zip(a,b))
                        totals["ser"] += errors > 0
                        totals["cer"] += errors/56
                        owner_failures[kinds[index % 4]] += errors > 0
                        for key in ["support_calls", "ambiguous_sets", "rewinds", "lookahead_branches"]:
                            totals[key] += sum(m.effort[key] for m in models)
                    row = {key: value/load for key,value in totals.items()}
                    edges = sum(g.number_of_edges() for g in graphs)
                    row.update(edges=edges, typed_edges=sum(sum(bool(d.get("local"))+bool(d.get("temporal")) for _,_,d in g.edges(data=True)) for g in graphs),
                               nodes=4*CONFIG.num_nodes, bits_per_edge=load*240/edges,
                               suffix_bits_per_edge=load*168/edges,
                               bits_per_potential_pair=load*240/(4*CONFIG.num_nodes*(CONFIG.num_nodes-1)))
                else:
                    # c1=40 matches the bank's allocated 1280 vertices without
                    # changing component alphabet, sequence bits, or cue length.
                    c = NestedModelConfig(40,4,3,80,6) if family == "vertex_matched" else CONFIG
                    m = model("identity" if family == "vertex_matched" else family, seed, c)
                    row = evaluate(m, m.learn(messages), messages, seed)
                    owner_failures = dict(identity=0, cyclic=0)
                writer.writerow(dict(seed=seed, family=family, load=load,
                                     owner_identity_failures=owner_failures["identity"], owner_cyclic_failures=owner_failures["cyclic"], **row))
                handle.flush()
        print(f"common-load/resource controls: seed {seed} complete", flush=True)
    handle.close()


def supplement():
    handle, writer = output("supplement", ["study", "seed", "family", "setting", "effective_rate", *METRICS])
    for seed in range(10):
        messages = generate_learning_set(20, CONFIG, seed=seed, unique_on_cue=True)
        for r in range(3,8):
            c = NestedModelConfig(10,4,3,80,r)
            for family in ["identity", "cyclic"]:
                m = model(family, seed, c)
                row = evaluate(m, m.learn(messages), messages, seed, start=7)
                writer.writerow(dict(study="fixed_horizon", seed=seed, family=family, setting=r, effective_rate=0, **row))
        for family in ["identity", "cyclic"]:
            m = model(family, seed)
            graph = m.learn(messages)
            for kind in ["bit_flip", "zero", "mask"]:
                for q in [0,0.05,0.10,0.15,0.20]:
                    p = 1-(1-q)**(1/3) if kind == "bit_flip" else q/(1-1/8) if kind == "zero" else q
                    if kind == "mask":
                        transform = lambda cue,rng,p=p: mask_cue_components(cue,component_bits=3,rng=rng,component_mask_rate=p)
                    else:
                        transform = lambda cue,rng,p=p,kind=kind: perturb_cue(cue,component_bits=3,rng=rng,bit_flip_rate=p if kind=="bit_flip" else 0,component_erasure_rate=p if kind=="zero" else 0)
                    row = evaluate(m, graph, messages, seed, transform=transform)
                    writer.writerow(dict(study=kind, seed=seed, family=family, setting=p, effective_rate=q, **row))
        handle.flush()
        print(f"fixed-horizon/matched-perturbation controls: seed {seed} complete", flush=True)
    handle.close()


def proxies():
    handle, writer = output("multiblock_proxies", ["blocks", "code", "max_occupancy", "jlag", "jlag_admissible", "jdup", "jscer"])
    # Exhaustive three-block S3^3 family (216 rules), and the original S4^2.
    for blocks,c2 in [(2,4),(3,3)]:
        c = NestedModelConfig(10,c2,3,10*blocks*c2,6)
        for perms in itertools.product(itertools.permutations(range(c2)), repeat=blocks):
            schedule = explicit_block_schedule(10,c2,perms,"audit")
            structural = analyze_schedule(c,schedule,30)
            total = 0
            for h, counts in lag_channel_occupancy(c,schedule).items():
                for a in range(c.num_clusters):
                    target = ((a//c2+h)%10)*c2
                    values = [counts.get((a,target+v),0) for v in range(c2)]
                    total += max(values)-min(values)
            writer.writerow(dict(blocks=blocks,code="__".join("".join(map(str,p)) for p in perms),
                max_occupancy=structural.max_channel_occupancy,jlag=structural.lag_balance_score,
                jlag_admissible=total/(6*c.num_clusters),jdup=structural.duplication_rate,
                jscer=structural.approximate_structural_component_error))
    handle.close()


def budget():
    handle, writer = output("matched_budget", ["seed", "baseline_load", "budget", "family", "load", "owner_identity_failures", "owner_cyclic_failures", *METRICS])
    for seed in range(10):
        population = generate_learning_set(80, CONFIG, seed=seed, unique_on_cue=True)
        budgets = {load: model("identity",seed).learn(population[:load]).number_of_edges() for load in [10,20,30,40]}
        for family in ["identity_bank", "mixed_bank", "cyclic_bank", "feedback"]:
            candidates = {}
            for load in range(1,81):
                messages = population[:load]
                if family == "feedback":
                    m = FeedbackWinner(CONFIG,identity_schedule(10,4),rng=random.Random(seed))
                    m.reset_effort()
                    graph = m.learn(messages)
                    edges = graph.number_of_edges()
                    obj = (m,graph)
                else:
                    kinds = ["identity"]*4 if family == "identity_bank" else ["cyclic"]*4 if family == "cyclic_bank" else ["identity","identity","cyclic","cyclic"]
                    models = [model(kind,seed) for kind in kinds]
                    bank = MixtureMemory(CONFIG,models)
                    graphs = bank.learn(messages)
                    edges = sum(g.number_of_edges() for g in graphs)
                    obj = (bank,graphs)
                candidates[load] = (edges,obj)
                if edges > max(budgets.values()):
                    break
            for baseline_load, limit in budgets.items():
                load = max(k for k,(e,_) in candidates.items() if e <= limit)
                edges,(obj,graph) = candidates[load]
                messages = population[:load]
                owner_failures = dict(identity=0,cyclic=0)
                if family == "feedback":
                    row = evaluate(obj,graph,messages,seed)
                else:
                    totals = dict.fromkeys(METRICS,0.0)
                    for index,message in enumerate(messages):
                        for m in obj.models:
                            m.rng = random.Random(seed*100000+index)
                            m.reset_effort()
                        before = time.perf_counter()
                        result = obj.retrieve_with_scores(message[:CONFIG.cue_bits],graph)
                        totals["seconds"] += time.perf_counter()-before
                        expected = obj.models[0].project_message(message)
                        errors = sum(x!=y for a,b in zip(expected[6:],result.best.retrieved[6:]) for x,y in zip(a,b))
                        totals["ser"] += errors>0
                        owner_kind = "identity" if family=="identity_bank" or (family=="mixed_bank" and index%4<2) else "cyclic"
                        owner_failures[owner_kind] += errors>0
                        totals["cer"] += errors/56
                        for key in ["support_calls","ambiguous_sets","rewinds","lookahead_branches"]:
                            totals[key] += sum(m.effort[key] for m in obj.models)
                    row = {key:value/load for key,value in totals.items()}
                    row.update(edges=edges,typed_edges=sum(sum(bool(d.get("local"))+bool(d.get("temporal")) for _,_,d in g.edges(data=True)) for g in graph),
                        nodes=1280,bits_per_edge=load*240/edges,suffix_bits_per_edge=load*168/edges,
                        bits_per_potential_pair=load*240/(4*320*319))
                assert edges <= limit
                if family != "feedback":
                    assert abs(row["ser"]*load-sum(owner_failures.values())) < 1e-10
                writer.writerow(dict(seed=seed,baseline_load=baseline_load,budget=limit,family=family,load=load,
                    owner_identity_failures=owner_failures["identity"],owner_cyclic_failures=owner_failures["cyclic"],**row))
                handle.flush()
        print(f"exact common identity-budget controls: seed {seed} complete",flush=True)
    handle.close()


def checks():
    from nested_permutation_repo.structural_analysis import temporal_channel_occupancy
    from nested_permutation_repo import CliqueConfig, CliqueMemory, NestedCliqueConfig, NestedCliqueMemory
    for cls,cfg in [(CliqueMemory,CliqueConfig(12,3)),(NestedCliqueMemory,NestedCliqueConfig(4,3,3))]:
        memory=cls(cfg)
        graph=memory.learn([[1]*36])
        observed=[0]*36
        assert memory.retrieve(observed,graph)==memory.project_message(observed)
    components = []
    for permutation in [(1,0,3,2),(1,2,3,0)]:
        schedule = explicit_block_schedule(10,4,[(0,1,2,3),permutation],"counterexample")
        channels = nx.DiGraph()
        channels.add_nodes_from(range(40))
        channels.add_edges_from(temporal_channel_occupancy(CONFIG,schedule))
        components.append(nx.number_strongly_connected_components(channels))
    assert components == [2,1], "Equal fixed-point counts do not imply typed-channel isomorphism"
    f = FeedbackWinner(CONFIG,identity_schedule(10,4),rng=random.Random(0))
    f.reset_effort()
    messages = generate_learning_set(1,CONFIG,seed=0,unique_on_cue=True)
    graph = f.learn(messages)
    steps = f.project_message(messages[0])
    for t in range(14):
        for h in range(1,7):
            for v in range(4):
                a,b = steps[t][v],steps[t+h][v]
                assert edge_has_type(graph,a if h<=3 else b,b if h<=3 else a,"temporal")
    score = evaluate(f,graph,messages,0)
    assert score["ser"] == 0
    for r in range(3,8):
        c = NestedModelConfig(10,4,3,80,r)
        m = model("cyclic",0,c)
        assert evaluate(m,m.learn(messages),messages,0,start=7)["ser"] == 0
    print("PASS: static observed-symbol clamping, graph-isomorphism counterexample, feedback orientations, one-sequence feedback recall, all five fixed-horizon orders")


def static():
    from nested_permutation_repo import CliqueConfig, CliqueMemory, NestedCliqueConfig, NestedCliqueMemory, StaticMixtureMemory
    handle,writer=output("static_coverage",["kind","seed","baseline_load","load","mode","baseline_edges","bank_edges","single_per","single_cer","bank_per","bank_cer","random_per","best_fixed_per","oracle_per"])
    for kind,cls,cfg in [("clique",CliqueMemory,CliqueConfig(12,3)),("nested_clique",NestedCliqueMemory,NestedCliqueConfig(4,3,3))]:
        folder=f"paper_fixed_budget_{kind}_modular_er0p3_controls_10seeds"
        with (args.code_root/"experiments/results"/folder/"per_seed.csv").open() as source:
            matched=list(csv.DictReader(source))
        for seed in range(10):
            rng=random.Random(seed)
            messages=[]
            while len(messages)<40:
                message=[rng.randint(0,1) for _ in range(36)]
                if message not in messages:
                    messages.append(message)
            for baseline_load in [10,20,30,40]:
                saved=next(r for r in matched if int(r["seed"])==seed and int(r["baseline_patterns"])==baseline_load)
                load=int(saved["matched_modular_patterns"])
                single=cls(cfg)
                graph=single.learn(messages[:baseline_load])
                bank=StaticMixtureMemory([cls(cfg) for _ in range(4)])
                graphs=bank.learn(messages[:load])
                assert sum(g.number_of_edges() for g in graphs)<=graph.number_of_edges()
                for mode in ["bit_mask","component_mask","component_zero"]:
                    def cue_for(message,index):
                        rng=random.Random(seed*700000+index)
                        if mode=="bit_mask":
                            return [None if rng.random()<0.3 else b for b in message]
                        if mode=="component_mask":
                            return mask_cue_components(message,rng,component_mask_rate=0.3,component_bits=3)
                        return perturb_cue(message,rng,component_erasure_rate=0.3,component_bits=3)
                    single_failures=single_errors=0
                    for index,message in enumerate(messages[:baseline_load]):
                        expected=single.project_message(message)
                        got=single.retrieve(cue_for(message,index),graph)
                        errors=sum(x!=y for x,y in zip(expected,got))
                        single_failures+=errors>0
                        single_errors+=errors
                    bank_failures=bank_errors=oracle_failures=random_failures=0
                    module_failures=[0]*4
                    for index,message in enumerate(messages[:load]):
                        expected=single.project_message(message)
                        result=bank.retrieve_with_scores(cue_for(message,index),graphs)
                        errors=[sum(x!=y for x,y in zip(expected,c.retrieved)) for c in result.candidates]
                        count=errors[result.best.index]
                        bank_failures+=count>0
                        bank_errors+=count
                        oracle_failures+=min(errors)>0
                        random_failures+=errors[random.Random(seed*10000+index).randrange(4)]>0
                        for i,count in enumerate(errors):
                            module_failures[i]+=count>0
                    writer.writerow(dict(kind=kind,seed=seed,baseline_load=baseline_load,load=load,mode=mode,
                        baseline_edges=graph.number_of_edges(),bank_edges=sum(g.number_of_edges() for g in graphs),
                        single_per=single_failures/baseline_load,single_cer=single_errors/(baseline_load*12),
                        bank_per=bank_failures/load,bank_cer=bank_errors/(load*12),random_per=random_failures/load,
                        best_fixed_per=min(module_failures)/load,oracle_per=oracle_failures/load))
                    handle.flush()
            print(f"static full-coverage {kind}: seed {seed} complete",flush=True)
    handle.close()


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]}, NetworkX {nx.__version__}; phase={args.phase}", flush=True)
    globals()[args.phase]()

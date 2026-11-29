#!/usr/bin/env python3
"""Render the manuscript's numerical plots from checked aggregate data."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from journal_artwork import finalize


PAPER = Path(__file__).resolve().parents[2]
EDITABLE = Path(__file__).resolve().parent
COLORS = ["#2878C8", "#E78323", "#179D78", "#CF4747", "#9871BA"]


def save(fig, stem):
    finalize(fig)
    fig.savefig(PAPER / "figures" / (stem + ".png"), dpi=600, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(PAPER / "figures" / (stem + ".pdf"), bbox_inches="tight", pad_inches=0.06, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(EDITABLE / (stem + ".svg"), bbox_inches="tight", pad_inches=0.06, metadata={"Date": None})
    plt.close(fig)
    path = EDITABLE / (stem + ".svg")
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def curve(rows, xkey, series, stem, xlabel):
    budget = stem == "fixed_budget_ser"
    if budget:
        fig, (ax, load_ax) = plt.subplots(2, 1, figsize=(6.8, 5.8), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 1]})
    else:
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
    x = [float(row[xkey]) for row in rows]
    for index, (key, label) in enumerate(series):
        oracle = key == "oracle_ser"
        routed = key in {"hyper_ser", "modular_ser"}
        ax.errorbar(x, [float(row[key + "_mean"]) for row in rows], yerr=[float(row[key + "_std"]) for row in rows], color=COLORS[index], marker=["o", "s", "^", "D", "x"][index], capsize=3, linewidth=1.0 if oracle else 1.4, linestyle=":" if oracle else "-", markersize=4 if oracle else 7 if routed else 5, markerfacecolor="none" if routed else COLORS[index], label=label)
    if budget:
        retained_load(load_ax, rows, x, "matched_permutation_sequences", "Identity reference load $M$")
    else:
        ax.set_xlabel(xlabel)
    ax.set_ylabel("Pattern error rate" if "patterns" in xlabel else "Sequence error rate")
    ax.set_xticks(x)
    ax.set_ylim(-0.06, 1.10)
    ax.grid(alpha=0.18)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2 if len(series) == 2 else 3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.91 if len(series) == 2 else 0.84))
    save(fig, stem)


def retained_load(ax, rows, x, key, xlabel):
    ax.plot(x, x, color="#777777", linestyle=":", linewidth=1, label="$M'=M$")
    ax.errorbar(x, [float(r[key+"_mean"]) for r in rows],
                yerr=[float(r[key+"_std"]) for r in rows], color=COLORS[1],
                marker="s", markersize=4, capsize=3)
    ax.set_ylabel("Retained $M'$", fontsize=10)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_xticks(x)
    ax.set_ylim(0, max(x)*1.08)
    ax.set_yticks([0, 20, 40])
    ax.grid(alpha=0.18)


def main():
    matplotlib.rcParams.update({"font.family": "Arial", "font.size": 12, "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "nc-result-review"})
    data = json.loads((PAPER / "validation" / "study_aggregates.json").read_text())
    pair = [("baseline_ser", "Identity"), ("permutation_ser", "Cyclic shift")]
    curve(data["load"]["rows"], "num_sequences", pair, "load_ser", "Stored sequences")
    curve(data["order"]["rows"], "retrieval_order", pair, "retrieval_order_ser", "Retrieval order")
    curve(data["budget"]["rows"], "baseline_sequences", pair, "fixed_budget_ser", "Baseline stored sequences")
    for dataset, stem, main_key, xlabel in [
        ("mixed", "modular_mixed_ser", "hyper", "Baseline stored sequences"),
        ("permutation_bank", "modular_permutation_ser", "hyper", "Baseline stored sequences"),
        ("clique", "clique_modular_erasure_ser", "modular", "Baseline stored patterns"),
        ("nested_clique", "nested_clique_modular_erasure_ser", "modular", "Baseline stored patterns"),
    ]:
        series = [("baseline_ser", "Single memory"), (main_key + "_ser", "Cue-routed bank"), ("random_ser", "Random module"), ("best_single_ser", "Best fixed (post hoc)"), ("oracle_ser", "Oracle module")]
        curve(data[dataset]["rows"], "baseline_sequences" if main_key == "hyper" else "baseline_patterns", series, stem, xlabel)

    for stem, settings in [
        ("modular_bank_comparison", [("mixed", "A  Mixed bank; identity reference"), ("permutation_bank", "B  Cyclic bank; cyclic reference")]),
        ("static_memory_comparison", [("clique", "A  Clique memory"), ("nested_clique", "B  Nested-clique memory")]),
    ]:
        fig = plt.figure(figsize=(6.8, 8.4))
        grid = fig.add_gridspec(4, 1, height_ratios=[2.4, 0.8, 2.4, 0.8])
        axes = [fig.add_subplot(grid[0]), fig.add_subplot(grid[2])]
        for index, (ax, (dataset, title)) in enumerate(zip(axes, settings)):
            bank = dataset in {"mixed", "permutation_bank"}
            main_key, xkey = ("hyper", "baseline_sequences") if bank else ("modular", "baseline_patterns")
            rows = data[dataset]["rows"]
            x = [float(row[xkey]) for row in rows]
            for i, (key, label) in enumerate([
                ("baseline_ser", "Single memory"), (main_key+"_ser", "Cue-routed bank"),
                ("random_ser", "Random module"), ("best_single_ser", "Best fixed (post hoc)"), ("oracle_ser", "Oracle module"),
            ]):
                ax.errorbar(x, [float(r[key+"_mean"]) for r in rows],
                            yerr=[float(r[key+"_std"]) for r in rows], color=COLORS[i],
                            marker=["o","s","^","D","x"][i], capsize=3,
                            linestyle=":" if i==4 else "-", markersize=5,
                            markerfacecolor="none" if i==1 else COLORS[i], label=label)
            ax.set_title(title, loc="left", fontsize=12)
            ax.tick_params(labelbottom=False)
            ax.set_ylabel("Sequence error rate" if bank else "Pattern error rate")
            ax.set_xticks(x)
            ax.set_ylim(-0.06, 1.10)
            ax.grid(alpha=0.18)
            load_ax = fig.add_subplot(grid[index*2+1], sharex=ax)
            reference = "Cyclic reference load $M$" if dataset == "permutation_bank" else "Identity reference load $M$" if bank else "Reference pattern load $M$"
            retained_load(load_ax, rows, x, "matched_hyper_sequences" if bank else "matched_modular_patterns", reference)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=10)
        fig.tight_layout(rect=(0,0,1,0.92), h_pad=0.7)
        save(fig, stem)

    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.7), sharey=True)
    matched = json.loads((PAPER/"validation/revision_validation/summary.json").read_text())["supplement"]
    for ax, dataset, title in zip(axes, ["bit_flip", "zero", "mask"], ["A  Bit flips", "B  Zero imputation", "C  Component masking"]):
        for index, (family, label) in enumerate([("identity", "Identity"), ("cyclic", "Cyclic shift")]):
            rows = sorted((r for r in matched if r["study"]==dataset and r["family"]==family), key=lambda r: float(r["effective_rate"]))
            x = [float(r["effective_rate"]) for r in rows]
            assert np.allclose(x, [0, .05, .10, .15, .20])
            ax.errorbar(x, [float(row["ser_mean"]) for row in rows], yerr=[float(row["ser_std"]) for row in rows], color=COLORS[index], marker=["o", "s"][index], linewidth=1.3, markersize=4, capsize=3, label=label)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Expected changed fraction $q$" if dataset != "mask" else "Expected masked fraction $q$", fontsize=10)
        ax.set_xticks([0, 0.1, 0.2])
        ax.set_xlim(-0.008, 0.208)
        ax.set_ylim(-0.06, 1.10)
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Sequence error rate")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.2)
    save(fig, "noisy_ser_combined")

    if (PAPER / "validation/revision_validation/summary.json").exists():
        print("Rendered development figures; held-out decoder plot has a separate generator.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.2))
    rows = {row["model_name"]: row for row in data["decoder"]["rows"]}
    for ax, metric, title in zip(axes, ["sequence_error_rate", "component_error_rate"], ["Sequence error", "Component error"]):
        for index, family in enumerate(["identity", "best"]):
            selected = [rows[family + "_" + decoder] for decoder in ["winner", "cache", "explore"]]
            positions = np.arange(3) + (index - 0.5) * 0.34
            ax.bar(positions, [float(row[metric + "_mean"]) for row in selected], yerr=[float(row[metric + "_std"]) for row in selected], width=0.33, capsize=3, color=COLORS[index], label="Identity" if family == "identity" else "Selected schedule")
        ax.set_xticks(np.arange(3), ["Winner", "Cache", "Explore"], fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.set_ylabel("Error rate")
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.5)
    save(fig, "decoder_comparison")
    print("Replotted nine numerical figures from checked stored aggregates.")


if __name__ == "__main__":
    main()

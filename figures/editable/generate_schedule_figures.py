#!/usr/bin/env python3
"""Replot the schedule study from the compact, checked aggregate export."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from journal_artwork import finalize


PAPER = Path(__file__).resolve().parents[2]
EDITABLE = Path(__file__).resolve().parent
BLUE, GREEN, RED, GREY = "#2878C8", "#179D78", "#CF4747", "#8793A0"


def save(fig, stem):
    finalize(fig)
    fig.savefig(PAPER / "figures" / (stem + ".png"), dpi=600, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(PAPER / "figures" / (stem + ".pdf"), bbox_inches="tight", pad_inches=0.06, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(EDITABLE / (stem + ".svg"), bbox_inches="tight", pad_inches=0.06, metadata={"Date": None})
    plt.close(fig)
    path = EDITABLE / (stem + ".svg")
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def main():
    matplotlib.rcParams.update({"font.family": "Arial", "font.size": 12, "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "nc-schedule-review"})
    with (PAPER / "validation" / "schedule_summary.csv").open() as handle:
        raw = list(csv.DictReader(handle))
    unique = {}
    for row in raw:
        unique.setdefault((row["block_0"], row["block_1"]), row)
    rows = list(unique.values())
    assert len(raw) == 581 and len(rows) == 576
    rows.sort(key=lambda row: (float(row["sequence_error_rate_mean"]), row["schedule_name"]))
    best = rows[0]
    highlighted = [(best, BLUE, "Lowest observed SER"), (unique[("0123", "1230")], GREEN, "Cyclic shift"), (unique[("0123", "0123")], RED, "Identity")]
    handles = [Line2D([], [], marker="o", linestyle="none", color=color, label=label, markersize=7) for _, color, label in highlighted]

    def scatter(ax, key, xlabel):
        ax.scatter([float(row[key]) for row in rows], [float(row["component_error_rate_mean"]) for row in rows], color=GREY, alpha=0.35, s=19, linewidths=0)
        for row, color, _ in highlighted:
            ax.scatter(float(row[key]), float(row["component_error_rate_mean"]), s=63, color=color, edgecolor="#172033", linewidth=0.7, zorder=4)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean component error rate")
        ax.set_ylim(-0.005, 0.35)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)

    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    scatter(ax, "approximate_structural_component_error_mean", r"First-order occupancy proxy $J_{\mathrm{SCER}}$")
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "schedule_theory_vs_empirical_cer")

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.4), sharey=True)
    scatter(axes[0], "lag_balance_score_mean", r"Lag concentration $J_{\mathrm{lag}}$")
    scatter(axes[1], "duplication_rate_mean", r"Subcluster-label redundancy $J_{\mathrm{dup}}$")
    axes[1].set_ylabel("")
    axes[0].set_xlim(0.95, 1.71)
    axes[1].set_xlim(0.91, 1.012)
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=1.5)
    save(fig, "schedule_lag_dup_vs_cer")

    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    scatter(ax, "sampled_second_order_score_mean", r"Sampled ambiguity diagnostic $J_2$")
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "schedule_second_order_vs_empirical_cer")

    fig, axes = plt.subplots(2, 2, figsize=(6.8, 6.6))
    for ax, key, xlabel, panel in zip(axes.flat,
        ["approximate_structural_component_error_mean", "lag_balance_score_mean",
         "duplication_rate_mean", "sampled_second_order_score_mean"],
        [r"Occupancy proxy $J_{\mathrm{SCER}}$", r"Lag concentration $J_{\mathrm{lag}}$",
         r"Label redundancy $J_{\mathrm{dup}}$", r"Ambiguity diagnostic $J_2$"],
        ["A", "B", "C", "D"]):
        scatter(ax, key, xlabel)
        ax.set_title(panel, loc="left", fontsize=12)
        ax.set_ylabel("Mean CER")
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0,0,1,0.94), h_pad=1.3, w_pad=1.2)
    save(fig, "schedule_diagnostics")

    top = rows[:12]
    cyclic = unique[("0123", "1230")]
    reference_added = cyclic not in top
    if reference_added:
        top.append(cyclic)
    means = [float(row["sequence_error_rate_mean"]) for row in top]
    stds = [float(row["sequence_error_rate_std"]) for row in top]
    colors = [BLUE if row is best else "#E89945" if (row["block_0"], row["block_1"]) == ("0123", "1230") else GREY for row in top]
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    ax.barh(range(len(top)), means, xerr=stds, color=colors, height=0.72, error_kw={"ecolor": "#4B535C", "capsize": 3})
    ax.set_yticks(range(len(top)), [row["block_0"] + " -> " + row["block_1"] for row in top], fontsize=11)
    for y, mean, std in zip(range(len(top)), means, stds):
        ax.text(mean + std + 0.012, y, f"{mean:.3f}", va="center", fontsize=10)
    ax.invert_yaxis()
    if reference_added:
        ax.axhline(len(top) - 1.5, color="#B8C1CC", linewidth=0.8, linestyle="--")
    ax.set_xlim(0, max(mean + std for mean, std in zip(means, stds)) + 0.12)
    ax.set_xlabel("Mean sequence error rate")
    ax.set_ylabel("First block -> second block")
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "schedule_ranked_ser_horizontal")
    print("Replotted four schedule figures from 576 distinct effective rules (581 source entries).")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render the independent validation and common-load resource experiments."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from journal_artwork import finalize

PAPER = Path(__file__).resolve().parents[2]
EDITABLE = Path(__file__).resolve().parent
DATA = json.loads((PAPER / "validation/revision_validation/summary.json").read_text())
COLORS = ["#2878C8", "#E78323", "#179D78", "#CF4747", "#9871BA", "#4D5258"]
matplotlib.rcParams.update({"font.family":"Arial", "font.size":12, "pdf.fonttype":42, "svg.fonttype":"none", "svg.hashsalt":"nc-independent-validation"})


def save(fig,stem):
    finalize(fig)
    fig.savefig(PAPER/"figures"/(stem+".png"),dpi=600,bbox_inches="tight",pad_inches=0.06)
    fig.savefig(PAPER/"figures"/(stem+".pdf"),bbox_inches="tight",pad_inches=0.06,metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(EDITABLE/(stem+".svg"),bbox_inches="tight",pad_inches=0.06,metadata={"Date":None})
    plt.close(fig)
    p=EDITABLE/(stem+".svg")
    p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")


fig,axes=plt.subplots(1,2,figsize=(8.4,4.5))
for ax,metric,title in zip(axes,["ser","cer"],["Sequence error","Component error"]):
    for i,(family,label) in enumerate([("identity","Identity"),("cyclic","Cyclic shift"),("selected","Frozen searched")]):
        rows=[next(r for r in DATA["decoder"] if r["family"]==family and r["decoder"]==d) for d in ["winner","cache","explore"]]
        x=np.arange(3)+(i-1)*0.25
        ax.bar(x,[r[metric+"_mean"] for r in rows],yerr=[r[metric+"_std"] for r in rows],width=0.24,capsize=3,color=COLORS[i],label=label)
    ax.set_xticks(np.arange(3),["Winner","Cache","Explore"])
    ax.set_title(("A  " if ax is axes[0] else "B  ")+title,fontsize=12)
    ax.set_ylabel("Error rate")
    ax.grid(axis="y",alpha=0.18)
    ax.set_axisbelow(True)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False,fontsize=11)
fig.tight_layout(rect=(0,0,1,0.89),w_pad=1.6)
save(fig,"decoder_comparison")

fig,axes=plt.subplots(1,2,figsize=(8.8,4.8))
families=[("identity","Single identity"),("cyclic","Single cyclic"),("identity_bank","4 identity"),("mixed_bank","2 identity + 2 cyclic"),("cyclic_bank","4 cyclic"),("vertex_matched","Single identity, c1 = 40")]
for ax,metric,title in zip(axes,["ser","cer"],["Sequence error","Component error"]):
    for i,(family,label) in enumerate(families):
        rows=sorted([r for r in DATA["resource"] if r["family"]==family],key=lambda r:int(r["load"]))
        ax.plot([r["edges_mean"]/1000 for r in rows],[r[metric+"_mean"] for r in rows],color=COLORS[i],marker=["o","s","^","D","x","v"][i],markersize=4,linewidth=1.3,linestyle="--" if i==5 else "-",label=label)
    ax.set_xlabel("Mean directed edges (thousands)")
    ax.set_ylabel(title+" rate")
    ax.set_title("A" if ax is axes[0] else "B",loc="left",fontsize=12)
    ax.set_ylim(bottom=-0.03)
    ax.grid(alpha=0.18)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False,fontsize=10)
fig.tight_layout(rect=(0,0,1,0.83),w_pad=1.8)
save(fig,"resource_recall_curves")

fig,axes=plt.subplots(1,2,figsize=(8.6,4.4))
for ax,metric,title in zip(axes,["ser","cer"],["Sequence error","Component error"]):
    for i,(family,label) in enumerate([("identity","Identity"),("cyclic","Cyclic shift")]):
        rows=sorted([r for r in DATA["supplement"] if r["study"]=="fixed_horizon" and r["family"]==family],key=lambda r:int(r["setting"]))
        ax.errorbar([int(r["setting"]) for r in rows],[r[metric+"_mean"] for r in rows],yerr=[r[metric+"_std"] for r in rows],color=COLORS[i],marker=["o","s"][i],capsize=3,label=label)
    ax.set_xlabel("Temporal lookback r")
    ax.set_ylabel(title+" rate")
    ax.set_title("A" if ax is axes[0] else "B",loc="left",fontsize=12)
    ax.set_xticks(range(3,8))
    ax.grid(alpha=0.18)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
fig.tight_layout(rect=(0,0,1,0.88),w_pad=1.8)
save(fig,"fixed_horizon_recall")
print("Rendered three validation figures and matching editable SVGs.")

"""What fusing the operators gains, for NeoN and for JuNe: div + laplacian on the lid-driven cavity
100^3 to 400^3, scalar matrix, fp64, H200 (NeoFOAM benchmarks/june/unfused/cavity_unfused.job,
test_cavity.cpp; five fenced assemblies including the reset, the first dropped, median reported).

    NeoN unfused   the expression div + laplacian, one operator after the other
    NeoN fused     dsl::optimize: div and laplacian fused into one operator (GaussGreenDivLaplacian)
    JuNe unfused   one june::assemble per operator (div alone, then laplacian alone) into the same
                   system: every operator runs its own kernels
    JuNe fused     one june::assemble of div + laplacian: one kernel per loop for both operators

Face-based and cell-based come from job 669658 (h200/). Batched JuNe uses the KernelAbstractions
kernels for fused and unfused alike, from the rerun job 670627 (h200-batched-ka/): the CUDA.jl batched
kernels assign the interior entries in their single pass and cannot assemble one operator after
another. Throughput = nnz * 8 B / median time.

    python3 plot_fusion.py   writes fusion.csv, cavity_fusion_gbs.pdf, cavity_fusion_gain.pdf
"""
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import EngFormatter, FixedLocator, FormatStrFormatter, NullLocator

HERE = Path(__file__).resolve().parent
TAB10 = plt.get_cmap("tab10").colors
KINDS = {"face-based": ("Face-Based", TAB10[0]), "cell-based": ("Cell-Based", TAB10[2]),
         "batched": ("Batched Face-Based", TAB10[3])}  # the colours of the other scalar figures
# (implementation, fused) -> strategy name in the logs per kind, the run it comes from, marker style
VARIANTS = {
    ("NeoN", False): ("NeoN {k}", "h200", "o", False, "--"),
    ("NeoN", True): ("NeoN fused {k}", "h200", "o", True, "-"),
    ("JuNe", False): ("JuNe unfused {k}", "h200", "s", False, "--"),
    ("JuNe", True): ("JuNe {k}", "h200", "s", True, "-"),
}
JUNE_BATCHED = {False: "JuNe unfused batched KA", True: "JuNe batched KA"}  # from h200-batched-ka
TIME = re.compile(r"Assembly time \((.+) (\d+)\) = (\d+) \[us\]")


def medians(run: str) -> dict:
    out = {}
    for log in sorted((HERE / run).glob("cavity_*.log")):
        n = int(log.stem.split("_")[1])
        text = log.read_text()
        nnz = int(re.search(r"^nnz: (\d+)", text, re.M).group(1))
        times = {}
        for s, r, us in TIME.findall(text):
            if int(r) > 0:  # run 0 compiles JuNe's kernels
                times.setdefault(s, []).append(int(us) / 1e3)
        for s, v in times.items():
            out[(s, n)] = (statistics.median(v), nnz)
    return out


def table() -> pd.DataFrame:
    runs = {r: medians(r) for r in ("h200", "h200-batched-ka")}
    rows = []
    for kind in KINDS:
        for (impl, fused), (name, run, *_) in VARIANTS.items():
            if impl == "JuNe" and kind == "batched":
                name, run = JUNE_BATCHED[fused], "h200-batched-ka"
            else:
                name = name.format(k=kind)
            for (s, n), (ms, nnz) in runs[run].items():
                if s == name:
                    rows.append({"n": n, "cells": n**3, "nnz": nnz, "kind": kind, "impl": impl, "fused": fused,
                                 "strategy": s, "time_median_ms": ms, "throughput_gbs": nnz * 8 / (ms / 1e3) / 1e9})
    return pd.DataFrame(rows).sort_values(["kind", "impl", "fused", "n"])


def cells_axis(ax, cells):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(cells))
    ax.xaxis.set_major_formatter(EngFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Cells")


def plot_gbs(d: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True, constrained_layout=True)
    for ax, (kind, (title, colour)) in zip(axes, KINDS.items()):
        for (impl, fused), (_, _, marker, filled, ls) in VARIANTS.items():
            s = d[d["kind"].eq(kind) & d["impl"].eq(impl) & d["fused"].eq(fused)].sort_values("cells")
            ax.plot(s["cells"], s["throughput_gbs"], color=colour, linestyle=ls, linewidth=1.6, marker=marker,
                    markersize=8, markerfacecolor=colour if filled else "white", markeredgewidth=1.5)
        cells_axis(ax, sorted(d["cells"].unique()))
        ax.set_title(title)
    axes[0].set_ylabel("Matrix Assembly Throughput [GB/s]")
    axes[0].set_ylim(bottom=0)
    handles = [Line2D([], [], color="0.3", linestyle=ls, marker=m, markersize=8, markeredgewidth=1.5,
                      markerfacecolor="0.3" if filled else "white", label=f"{impl} {'fused' if fused else 'unfused'}")
               for (impl, fused), (_, _, m, filled, ls) in VARIANTS.items()]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False,
               title="div + laplacian, scalar matrix, H200")
    fig.savefig(HERE / "cavity_fusion_gbs.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", HERE / "cavity_fusion_gbs.pdf")


def plot_gain(d: pd.DataFrame):
    t = d.set_index(["kind", "impl", "fused", "n"])["time_median_ms"]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for kind, (title, colour) in KINDS.items():
        for impl, marker in (("NeoN", "o"), ("JuNe", "s")):
            ns = sorted(d["n"].unique())
            gain = [t[(kind, impl, False, n)] / t[(kind, impl, True, n)] for n in ns]
            ax.plot([n**3 for n in ns], gain, color=colour, marker=marker, markersize=8, linewidth=1.6,
                    linestyle="-" if impl == "JuNe" else "--")
    ax.axhline(1.0, color="0.3", linewidth=1)
    cells_axis(ax, sorted(d["cells"].unique()))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1, 1.25, 1.5, 2, 3, 4, 5]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0.9, 6)
    ax.set_ylabel("Speedup of fused over unfused")
    handles = [Line2D([], [], color="0.3", marker="o", linestyle="--", markersize=8, label="NeoN"),
               Line2D([], [], color="0.3", marker="s", linestyle="-", markersize=8, label="JuNe")]
    handles += [Line2D([], [], linestyle="none", label=" ")]  # the implementations in one column
    handles += [Line2D([], [], color=c, linewidth=6, label=t) for t, c in KINDS.values()]
    ax.legend(handles=handles, loc="upper right", ncols=2, frameon=False)
    ax.set_title("div + laplacian, scalar matrix, H200")
    fig.savefig(HERE / "cavity_fusion_gain.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", HERE / "cavity_fusion_gain.pdf")


if __name__ == "__main__":
    d = table()
    d.to_csv(HERE / "fusion.csv", index=False)
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 12})
    plot_gbs(d)
    plot_gain(d)
    print(d.pivot_table(index=["kind", "impl", "fused"], columns="n", values="time_median_ms").round(2).to_string())

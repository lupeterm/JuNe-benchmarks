"""NeoN fused against JuNe on three GPU vendors: div + laplacian on the lid-driven cavity 100^3 to 400^3,
scalar matrix, fp64, face-based, cell-based and batched, each run five times with the first dropped,
median reported; throughput = nnz * 8 B / median time.

    NVIDIA H200 NVL     ../june_fusion/h200 (job 669658); batched JuNe with the KernelAbstractions
                        kernels from ../june_fusion/h200-batched-ka (job 670627)
    AMD Instinct MI210  mi210/ (job 672737, gfx90a, ROCm 7.2), NeoN/Kokkos built for HIP and JuNe's
                        AMDGPU.jl extension (JuNe.jl feat/amd-gpu), cavity_sweep_amd.job; batched JuNe
                        is the KernelAbstractions version there anyway
    Intel Data Center   pvc/ (job 674942, cavity_sweep_intel.job, PVC, 48 GB), NeoN/Kokkos built for
    GPU Max 1100        SYCL by icpx 2025.3.2 (ahead of time for PVC) and JuNe's oneAPI.jl extension
                        (JuNe.jl feat/amd-gpu, env/intel on the system Level Zero runtime); batched JuNe
                        is the KernelAbstractions version. NeoN copies to the host in pieces of at most
                        256 MiB there (a driver bug loses data of larger copies, which only the
                        correctness checks make). 400^3 does not fit into the 48 GB, not even without
                        the reference system: pvc/out_of_memory_400/

Both run test_cavity.cpp with the same meshes and selection; JuNe is fused (its normal assembly).
Note that the AMD and Intel runs use the newer package stack (KernelAbstractions 0.10, which AMDGPU.jl
and oneAPI.jl need), the H200 runs the older one (KernelAbstractions 0.9).

    python3 plot_vendors.py   writes vendors.csv and cavity_vendors_gbs.pdf
"""
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import EngFormatter, FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
FUSION = HERE.parent / "june_fusion"
TAB10 = plt.get_cmap("tab10").colors
KINDS = {"face-based": "Face-Based", "cell-based": "Cell-Based", "batched": "Batched Face-Based"}
VENDORS = {"H200": ("NVIDIA H200", TAB10[4]), "MI210": ("AMD MI210", TAB10[1]),
           "PVC": ("Intel Max 1100", TAB10[0])}
OWN_RUN = {"MI210": "mi210", "PVC": "pvc"}  # vendors whose sweep is in this directory
IMPLS = {"NeoN": ("NeoN fused", "o", "--"), "JuNe": ("JuNe", "s", "-")}
TIME = re.compile(r"Assembly time \((.+) (\d+)\) = (\d+) \[us\]")


def medians(directory: Path) -> dict:
    out = {}
    for log in sorted(directory.glob("cavity_*.log")):
        n = int(log.stem.split("_")[1])
        text = log.read_text()
        nnz = int(re.search(r"^nnz: (\d+)", text, re.M).group(1))
        runs = {}
        for s, r, us in TIME.findall(text):
            if int(r) > 0:  # run 0 compiles JuNe's kernels
                runs.setdefault(s, []).append(int(us) / 1e3)
        for s, v in runs.items():
            out[(s, n)] = (statistics.median(v), nnz)
    return out


def source(vendor: str, impl: str, kind: str) -> tuple[Path, str]:
    """the log directory and the strategy name of one curve"""
    if vendor in OWN_RUN:
        return HERE / OWN_RUN[vendor], (f"NeoN fused {kind}" if impl == "NeoN" else f"JuNe {kind}")
    if impl == "NeoN":
        return FUSION / "h200", f"NeoN fused {kind}"
    if kind == "batched":
        return FUSION / "h200-batched-ka", "JuNe batched KA"
    return FUSION / "h200", f"JuNe {kind}"


def table() -> pd.DataFrame:
    cache, rows = {}, []
    for vendor in VENDORS:
        for impl in IMPLS:
            for kind in KINDS:
                directory, name = source(vendor, impl, kind)
                data = cache.setdefault(directory, medians(directory))
                for (s, n), (ms, nnz) in data.items():
                    if s == name:
                        rows.append({"vendor": vendor, "impl": impl, "kind": kind, "n": n, "cells": n**3,
                                     "nnz": nnz, "strategy": s, "time_median_ms": ms,
                                     "throughput_gbs": nnz * 8 / (ms / 1e3) / 1e9})
    return pd.DataFrame(rows).sort_values(["kind", "vendor", "impl", "n"])


def plot(d: pd.DataFrame):
    fig, axes = plt.subplots(1, len(KINDS), figsize=(15, 4.6), sharey=True, constrained_layout=True)
    for ax, (kind, title) in zip(axes, KINDS.items()):
        for vendor, (_, colour) in VENDORS.items():
            for impl, (_, marker, ls) in IMPLS.items():
                s = d[d["kind"].eq(kind) & d["vendor"].eq(vendor) & d["impl"].eq(impl)].sort_values("cells")
                ax.plot(s["cells"], s["throughput_gbs"], color=colour, marker=marker, linestyle=ls, markersize=8,
                        linewidth=1.6)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(sorted(d["cells"].unique())))
        ax.xaxis.set_major_formatter(EngFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Cells")
        ax.set_title(title)
    axes[0].set_ylabel("Matrix Assembly Throughput [GB/s]")
    axes[0].set_ylim(bottom=0)
    handles = [Line2D([], [], color=c, linewidth=6, label=label) for label, c in VENDORS.values()]
    handles += [Line2D([], [], color="0.3", marker=m, linestyle=ls, markersize=8, label=label)
                for label, m, ls in IMPLS.values()]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles), frameon=False,
               title="div + laplacian, scalar matrix")
    fig.savefig(HERE / "cavity_vendors_gbs.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", HERE / "cavity_vendors_gbs.pdf")


if __name__ == "__main__":
    d = table()
    d.to_csv(HERE / "vendors.csv", index=False)
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 12})
    plot(d)
    print(d.pivot_table(index=["kind", "vendor", "impl"], columns="n", values="throughput_gbs").round(1).to_string())

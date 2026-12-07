"""Integration benchmark at 300^3 on three GPUs: assembly of the whole momentum equation
ddt(U) + div(phi,U) - laplacian(nu,U) as the scalar matrix on the 300^3 lid-driven cavity
(27,000,000 cells), NeoN fused against JuNe, face-based, cell-based and batched face-based, on the
NVIDIA H200, the AMD MI210 and the Intel Data Center GPU Max 1100 (which does not fit 400^3, see
../gpu_vendors/pvc/out_of_memory_400). Five fenced assemblies per strategy, the first dropped, median
reported; every strategy checked against the JuNe batched reference; throughput = nnz * 8 B / median.

    h200/cavity300.log    NeoFOAM benchmarks/june/drivaer_assembly.job (NAME=cavity300; job 675282 on
                          gpu-nvidia-h200-3, H200 NVL), JuNe main
                          (KernelAbstractions 0.9); JuNe batched is "JuNe batched KA", the
                          KernelAbstractions kernels as on the other GPUs
    mi210/cavity300.log   cavity300_amd.job (job 675281; HIP build, JuNe feat/amd-gpu, AMDGPU.jl)
    pvc/cavity300.log     cavity300_intel.job (job 675280; SYCL build, JuNe feat/amd-gpu, oneAPI.jl)
    h200-icofoam-64/      ../icofoam/cavity300_icofoam.job: OpenFOAM's assembly on 64 MPI ranks of
                          the H200 node's CPUs, drawn as a reference line (slowest rank per run)

    python3 cavity300/plot_cavity300.py   writes cavity300/cavity300.csv and cavity300/cavity300.pdf
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
TIME = re.compile(r"Assembly time \((.+) (\d+)\) = (\d+) \[us\]")
GPUS = {"h200": "NVIDIA H200", "mi210": "AMD MI210", "pvc": "Intel Max 1100"}
KINDS = {"face-based": "Face-Based", "cell-based": "Cell-Based", "batched": "Batched Face-Based"}
GROUPS = {"NeoN fused": "#1f77b4", "JuNe": "#d62728"}


def strategy(gpu: str, group: str, kind: str) -> str:
    """the name a strategy is timed under in test_cavity.cpp"""
    if group == "NeoN fused":
        return f"NeoN fused {kind}"
    if kind == "batched":
        return "JuNe batched KA" if gpu == "h200" else "JuNe batched"
    return f"JuNe {kind}"


def table() -> pd.DataFrame:
    rows = []
    for gpu in GPUS:
        log = HERE / gpu / "cavity300.log"
        if not log.exists():
            continue
        text = log.read_text()
        nnz = int(re.search(r"^nnz: (\d+)", text, re.M).group(1))
        runs = {}
        for s, r, us in TIME.findall(text):
            if int(r) > 0:  # run 0 compiles JuNe's kernels
                runs.setdefault(s, []).append(int(us) / 1e3)
        for group in GROUPS:
            for kind in KINDS:
                name = strategy(gpu, group, kind)
                if name in runs:
                    ms = pd.Series(runs[name])
                    rows.append({"gpu": gpu, "group": group, "kind": kind, "strategy": name, "cells": 300**3,
                                 "nnz": nnz, "runs": len(ms), "time_median_ms": ms.median(),
                                 "throughput_gbs": nnz * 8 / (ms.median() / 1e3) / 1e9})
    data = pd.DataFrame(rows)
    # icoFoam on the H200 node's CPUs: every rank prints "Momentum <run> <seconds>" after a barrier
    for log in sorted(HERE.glob("*-icofoam-*/icofoam.log")):
        node, _, ranks = log.parent.name.split("-")
        per_run = {}
        for run, seconds in re.findall(r"^Momentum (\d+) ([0-9.eE+-]+)$", log.read_text(), re.M):
            per_run[int(run)] = max(per_run.get(int(run), 0.0), float(seconds) * 1e3)  # slowest rank
        ms = pd.Series([v for run, v in sorted(per_run.items()) if run > 0])
        nnz = int(data["nnz"].iloc[0])  # same mesh
        data = pd.concat([data, pd.DataFrame([{
            "gpu": f"{node.upper()} node CPUs", "group": "icoFoam", "kind": "", "strategy": f"icoFoam {ranks} ranks",
            "cells": 300**3, "nnz": nnz, "runs": len(ms), "time_median_ms": ms.median(),
            "throughput_gbs": nnz * 8 / (ms.median() / 1e3) / 1e9}])], ignore_index=True)
    return data


def plot(data: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "legend.fontsize": 13})
    gpus = [g for g in GPUS if g in set(data["gpu"])]
    fig, axes = plt.subplots(1, len(gpus), figsize=(5.2 * len(gpus), 5), sharey=True, constrained_layout=True)
    width = 0.36
    top = data["throughput_gbs"].max()
    ico = data[data["group"].eq("icoFoam")]
    for ax, gpu in zip(axes, gpus):
        sub = data[data["gpu"].eq(gpu)]
        for j, (group, colour) in enumerate(GROUPS.items()):
            x = [i + (j - 0.5) * (width + 0.03) for i in range(len(KINDS))]
            for xi, kind in zip(x, KINDS):
                row = sub[sub["group"].eq(group) & sub["kind"].eq(kind)]
                if row.empty:
                    continue
                v, ms = row["throughput_gbs"].iloc[0], row["time_median_ms"].iloc[0]
                ax.bar(xi, v, width=width, color=colour, label=group if kind == "face-based" else None)
                ax.text(xi, v + top * 0.01, f"{v:.0f}\n{ms:.0f} ms", ha="center", va="bottom", fontsize=10)
        for _, r in ico.iterrows():  # the CPU baseline, the same in every panel
            ax.axhline(r["throughput_gbs"], color="0.25", linestyle="--", linewidth=1.3)
        ax.set_xticks(range(len(KINDS)))
        ax.set_xticklabels(KINDS.values())
        ax.set_title(GPUS[gpu])
    axes[0].set_ylabel("Assembly throughput [GB/s]")
    axes[0].set_ylim(0, top * 1.2)
    handles, labels = axes[0].get_legend_handles_labels()
    for _, r in ico.iterrows():
        handles.append(plt.Line2D([], [], color="0.25", linestyle="--", linewidth=1.3))
        labels.append(f"{r['strategy']} ({r['gpu']}): {r['throughput_gbs']:.0f} GB/s, {r['time_median_ms']:.0f} ms")
    fig.legend(handles, labels, loc="outside upper center", ncols=len(handles), frameon=False,
               title="ddt + div - laplacian, lid-driven cavity 300$^3$ (27M cells), scalar matrix, fp64")
    fig.savefig(HERE / "cavity300.pdf", bbox_inches="tight")
    print("wrote", HERE / "cavity300.pdf")


if __name__ == "__main__":
    d = table()
    d.to_csv(HERE / "cavity300.csv", index=False)
    print(d.round(2).to_string(index=False))
    plot(d)

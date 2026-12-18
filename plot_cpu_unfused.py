"""CPU strong scaling of JuNe and NeoN, fused and unfused, on the H200 node's AMD EPYC 9555 CPUs:
speedup over 1 thread (time with 1 thread / time with t threads, each implementation against its own
serial time) for 1 to 64 threads at 400^3 cells, scalar matrix, div + laplacian (no ddt), one column per
strategy kind (face-based, cell-based, batched face-based).

    JuNe fused    june_neon/cpu_june_unfused/fused/h200-cpu-<t>/cavity_<n>.log, NeoFOAM
                  benchmarks/june/cavity_throughput_cpu.job, job 675636 (7 Dec 2026, JuNe 0.2.0);
                  the unfused strategies of that run crashed (JuNe's CPU kernels read the empty inputs
                  of absent operators), only the fused ones are used
    JuNe unfused  june_neon/cpu_june_unfused/unfused/..., the same job, 675666 (8 Dec 2026), with the
                  CPU kernels reading absent inputs through readOrZero; every check passed
    JuNe cell-based, both    june_neon/cpu_june_unfused/cellbased/..., job 691323 (18 Dec 2026, --exclusive,
                  as all other runs here), JuNe ef07ef3: the cell loops of the two runs above allocated
                  arrays for every cell; their cell-based times are not used
    NeoN fused and unfused   june_neon/cavity_throughput_cpu.csv (14 Nov 2026, the same node)

Both JuNe batched variants use Strategy::Batched (the KernelAbstractions kernel) on the CPU. Five
assemblies per strategy, the first dropped, median of four.

    python3 plot_cpu_unfused.py   writes june_neon/cpu_h200_speedup_unfused_n400_scalar.{pdf,csv}
"""
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from plot_cpu import CPU
from plot_scalar_pairs import save, style_setup

HERE = Path(__file__).resolve().parent / "june_neon"
N = 400
TIME = re.compile(r"Assembly time \((.+) (\d+)\) = (\d+) \[us\]")
KINDS = {"face-based": "Face-Based", "cell-based": "Cell-Based", "batched": "Batched Face-Based"}
IMPLS = {"JuNe": ("#d62728", "s"), "NeoN": ("#1f77b4", "o")}  # colour, marker
VARIANTS = {"fused": ("-", True), "unfused": ("--", False)}  # line style, filled marker


def strategy(impl: str, variant: str, kind: str) -> str:
    """the name a strategy is timed under in test_cavity.cpp and cavity_throughput_cpu.csv"""
    if impl == "NeoN":
        return f"NeoN {'fused ' if variant == 'fused' else ''}{kind}"
    if variant == "fused":
        return f"JuNe {kind}"
    return "JuNe unfused batched KA" if kind == "batched" else f"JuNe unfused {kind}"


def june(run: str, variant: str, kinds) -> pd.DataFrame:
    """the JuNe times of one variant and the given strategy kinds from the logs of one run"""
    rows = []
    for log in sorted((HERE / "cpu_june_unfused" / run).glob(f"h200-cpu-*/cavity_{N}.log")):
        threads = int(log.parent.name.rsplit("-", 1)[1])
        text = log.read_text(errors="replace")
        nnz = int(re.search(r"^nnz: (\d+)", text, re.M).group(1))
        runs = {}
        for s, r, us in TIME.findall(text):
            if int(r) > 0:  # run 0 compiles JuNe's kernels
                runs.setdefault(s, []).append(int(us) / 1e3)
        for kind in kinds:
            name = strategy("JuNe", variant, kind)
            if name in runs:
                ms = statistics.median(runs[name])
                rows.append({"impl": "JuNe", "variant": variant, "kind": kind, "strategy": name, "n": N,
                             "threads": threads, "runs": len(runs[name]), "time_median_ms": ms,
                             "throughput_gbs": nnz * 8 / (ms / 1e3) / 1e9})
    return pd.DataFrame(rows)


def neon() -> pd.DataFrame:
    csv = pd.read_csv(HERE / "cavity_throughput_cpu.csv")
    csv = csv.loc[csv["matrix"].eq("scalar") & csv["n"].eq(N)]
    frames = []
    for variant in VARIANTS:
        for kind in KINDS:
            d = csv.loc[csv["strategy"].eq(strategy("NeoN", variant, kind))].copy()
            d["impl"], d["variant"], d["kind"] = "NeoN", variant, kind
            frames.append(d[["impl", "variant", "kind", "strategy", "n", "threads", "runs", "time_median_ms",
                             "throughput_gbs"]])
    return pd.concat(frames, ignore_index=True)


def table() -> pd.DataFrame:
    rest = [kind for kind in KINDS if kind != "cell-based"]
    data = pd.concat([june(variant, variant, rest) for variant in VARIANTS]
                     + [june("cellbased", variant, ["cell-based"]) for variant in VARIANTS]
                     + [neon()], ignore_index=True)
    serial = data.loc[data["threads"].eq(1)].set_index("strategy")["time_median_ms"]
    data["speedup"] = data["strategy"].map(serial) / data["time_median_ms"]
    return data.sort_values(["impl", "variant", "kind", "threads"], ignore_index=True)


def plot(data: pd.DataFrame, out: Path):
    style_setup()
    plt.rcParams.update({"axes.titlesize": 17})
    threads = sorted(data["threads"].unique())
    fig, axes = plt.subplots(1, len(KINDS), figsize=(15, 5.5), sharey=True, constrained_layout=True)
    for ax, (kind, title) in zip(axes, KINDS.items()):
        ax.plot(threads, threads, color="0.5", linestyle=":", linewidth=1.2)
        for impl, (colour, marker) in IMPLS.items():
            for variant, (line, filled) in VARIANTS.items():
                s = data.loc[data["impl"].eq(impl) & data["variant"].eq(variant) & data["kind"].eq(kind)]
                s = s.sort_values("threads")
                ax.plot(s["threads"], s["speedup"], color=colour, linestyle=line, alpha=0.6, linewidth=1.3)
                ax.scatter(s["threads"], s["speedup"], s=55, marker=marker, edgecolors=colour,
                           facecolors=colour if filled else "white", linewidths=1.4, zorder=3)
        ax.set(xscale="log", yscale="log", xlabel="Threads", title=title)
        ax.set_xticks(threads)
        ax.set_xticklabels([str(t) for t in threads])
        ax.minorticks_off()
    axes[0].set_yticks(threads)
    axes[0].set_yticklabels([str(t) for t in threads])
    axes[0].set_ylim(min(0.7, data["speedup"].min() / 1.25), threads[-1] * 1.5)
    axes[0].set_ylabel("Speedup over 1 thread")
    handles = [Line2D([], [], color=colour, linestyle=line, marker=marker, markersize=8, markeredgewidth=1.4,
                      markerfacecolor=colour if filled else "white", label=f"{impl} {variant}")
               for impl, (colour, marker) in IMPLS.items() for variant, (line, filled) in VARIANTS.items()]
    handles.append(Line2D([], [], color="0.5", linestyle=":", linewidth=1.2, label="ideal"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
    fig.suptitle(f"{CPU}, {N}³ cells, scalar matrix, div + laplacian", fontsize=18, fontweight="bold",
                 color="0.2")
    save(fig, out)


if __name__ == "__main__":
    out = HERE / f"cpu_h200_speedup_unfused_n{N}_scalar"
    d = table()
    d.to_csv(out.with_suffix(".csv"), index=False)
    print(d.pivot_table(index=["kind", "impl", "variant"], columns="threads", values="speedup").round(1).to_string())
    plot(d, out)

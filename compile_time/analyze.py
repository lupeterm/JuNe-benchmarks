#!/usr/bin/env python3
"""Compile-time profile of a NeoFOAM build made by profile_build.job: every compile ran through timeit.py
(<object>.time: wall, user, sys seconds, peak memory in kB) and with clang's -ftime-trace (a Chrome
trace .json next to every object, for CUDA one more per device compilation).

    python3 analyze.py <build_dir> <out_prefix> [<subdir>]   (only the objects below <subdir> of the build)

writes
    <out_prefix>_tu.csv              one row per object: group, wall/user/sys seconds, peak memory and
                                     the trace totals (front end, back end, template instantiation, ...)
    <out_prefix>_instantiations.csv  the template instantiations of the NeoN library and the NeoFOAM
                                     solvers summed over their objects, by template (arguments removed);
                                     the times are inclusive: a nested instantiation counts in its parent
and prints the time per group.
"""
import collections
import csv
import json
import re
import sys
from pathlib import Path

# the sources whose implicit (fvm) assembly JuNe would replace, see SCOPE.md
ASSEMBLY = ("gaussGreenDiv.cpp", "gaussGreenLaplacian.cpp", "gaussGreenDivLaplacian.cpp",
            "gaussGreenDdtDivLaplacian.cpp", "ddtOperator.cpp", "boundedDiv.cpp", "sourceTerm.cpp")
GROUPS = [  # (group, pattern on the object path), first match wins
    ("NeoN assembly", re.compile(r"NeoN/src/CMakeFiles/NeoN\.dir/.*/(" + "|".join(map(re.escape, ASSEMBLY)) + r")\.o$")),
    ("NeoN other", re.compile(r"NeoN/src/CMakeFiles/NeoN\.dir/")),
    ("NeoFOAM lib", re.compile(r"^src/CMakeFiles/NeoFOAM\.dir/")),
    ("NeoFOAM examples", re.compile(r"^examples/")),
    ("NeoFOAM tests", re.compile(r"^test/")),
    ("Ginkgo", re.compile(r"_deps/ginkgo")),
    ("Kokkos", re.compile(r"_deps/kokkos")),
    ("Umpire", re.compile(r"_deps/umpire")),
]
TOTALS = ["ExecuteCompiler", "Frontend", "Source", "PerformPendingInstantiations", "InstantiateFunction",
          "InstantiateClass", "Backend", "OptModule", "CodeGenPasses"]
DETAILED = {"NeoN assembly", "NeoN other", "NeoFOAM lib", "NeoFOAM examples"}


def group(rel: str) -> str:
    return next((g for g, p in GROUPS if p.search(rel)), "other")


def template(detail: str) -> str:
    """the instantiated template without its arguments: Kokkos::parallel_for<...>(...) -> Kokkos::parallel_for"""
    out, depth = [], 0
    for c in detail:
        if c in "<(":
            depth += 1
        elif c in ">)":
            depth -= 1
        elif depth == 0:
            out.append(c)
    return "".join(out).strip()


def main(build: Path, prefix: Path, subdir: str = ""):
    rows, inst = [], collections.defaultdict(lambda: [0.0, 0])
    for timing in sorted((build / subdir).rglob("*.o.time")):
        obj = timing.with_suffix("")  # foo.cpp.o
        rel = str(obj.relative_to(build))
        wall, user, sys_, rss = timing.read_text().split()
        g = group(rel)
        row = {"object": rel, "group": g, "wall_s": float(wall), "cpu_s": float(user) + float(sys_),
               "maxrss_mb": int(rss) / 1024, "traces": 0}
        row.update({f"{t}_s": 0.0 for t in TOTALS})
        base = obj.name[:-len(".o")]  # foo.cpp: clang names the trace foo.cpp.json, device ones foo.cpp-<target>.json
        for trace in obj.parent.glob(base + "*.json"):
            try:
                events = json.loads(trace.read_text())["traceEvents"]
            except (ValueError, KeyError):
                continue
            row["traces"] += 1
            for e in events:
                name = e.get("name", "")
                if name.startswith("Total ") and name[6:] in TOTALS:
                    row[f"{name[6:]}_s"] += e.get("dur", 0) / 1e6
                elif g in DETAILED and name in ("InstantiateFunction", "InstantiateClass") and "dur" in e:
                    key = (g, name, template(e.get("args", {}).get("detail", "")))
                    inst[key][0] += e["dur"] / 1e6
                    inst[key][1] += 1
        rows.append(row)
    if not rows:
        sys.exit(f"no *.o.time below {build}")
    with open(f"{prefix}_tu.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(f"{prefix}_instantiations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "kind", "template", "time_s", "count"])
        for (g, kind, name), (t, n) in sorted(inst.items(), key=lambda kv: -kv[1][0]):
            w.writerow([g, kind, name, f"{t:.3f}", n])
    per = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
    for r in rows:
        p = per[r["group"]]
        p[0] += 1
        p[1] += r["cpu_s"]
        p[2] += r["Frontend_s"]
        p[3] += r["Backend_s"]
        p[4] = max(p[4], r["maxrss_mb"])
    total = sum(p[1] for p in per.values())
    print(f"{'group':18s} {'objects':>7s} {'cpu_s':>9s} {'share':>6s} {'frontend_s':>10s} {'backend_s':>9s} {'max_mem_mb':>10s}")
    for g, (n, cpu, fe, be, mem) in sorted(per.items(), key=lambda kv: -kv[1][1]):
        print(f"{g:18s} {n:7d} {cpu:9.0f} {100 * cpu / total:5.1f}% {fe:10.0f} {be:9.0f} {mem:10.0f}")
    print(f"{'all':18s} {len(rows):7d} {total:9.0f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])

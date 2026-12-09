#!/usr/bin/env python3
"""Compiler launcher (CMAKE_<LANG>_COMPILER_LAUNCHER): runs the compile command given as arguments and
writes its wall time, user and system CPU time and peak memory next to the object file, as
<object>.time: "wall_s user_s sys_s maxrss_kb". The exit code is the compiler's."""
import os
import resource
import subprocess
import sys
import time

args = sys.argv[1:]
out = next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "-o"), None)
start = time.perf_counter()
rc = subprocess.call(args)
wall = time.perf_counter() - start
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
if out and rc == 0:
    with open(out + ".time", "w") as f:
        f.write(f"{wall:.3f} {usage.ru_utime:.3f} {usage.ru_stime:.3f} {usage.ru_maxrss}\n")
sys.exit(rc)

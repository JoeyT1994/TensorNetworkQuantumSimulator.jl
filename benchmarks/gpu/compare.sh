#!/usr/bin/env bash
set -euo pipefail
run_eagle() {
    julia --startup-file=no --project="$1" benchmarks/compare_eagle.jl "$2" edges 8 16 32 64
}
if [[ "$SLURM_PROCID" == 0 ]]; then
    rc=0
    julia --startup-file=no --project=benchmarks/gpu benchmarks/gpu/run.jl full > current-gpu.log 2>&1 || rc=$?
    run_eagle old/benchmarks/gpu gpu > old-gpu.log 2>&1
    exit "$rc"
else
    run_eagle benchmarks/gpu cpu > current-cpu.log 2>&1
    run_eagle old/benchmarks/gpu cpu > old-cpu.log 2>&1
fi

#!/bin/bash -l
#SBATCH --job-name=tnqs
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# Popeye's default module collection only provides Julia 1.11.
module load modules/2.5-20261027 julia/1.12.7
export JULIA_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1
export JULIA_LOAD_PATH="@:@stdlib"
julia --startup-file=no --project=benchmarks/gpu -e '
    VERSION >= v"1.12" || error("Load Julia 1.12 or newer for the benchmark environment.")
    using Pkg
    Pkg.instantiate()
'
julia --startup-file=no --project=benchmarks/gpu benchmarks/gpu/run.jl "${1:-smoke}"

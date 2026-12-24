#!/bin/bash -l
#SBATCH --job-name=tnqs-compare
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load modules/2.5-20261027 julia/1.12.7
export JULIA_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1
export JULIA_LOAD_PATH="@:@stdlib"
echo "Job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
mkdir -p old/benchmarks/gpu
cp benchmarks/gpu/Project.toml old/benchmarks/gpu/
for p in benchmarks/gpu old/benchmarks/gpu; do
    julia --startup-file=no --project="$p" -e 'using Pkg; Pkg.instantiate(;allow_autoprecomp=false)'
done
julia --startup-file=no --project=benchmarks/gpu benchmarks/compare_eagle.jl export edges
# One worker per four-core set. Both see the GPU, only the first uses CUDA.
srun --cpu-bind=cores --kill-on-bad-exit=0 bash benchmarks/gpu/compare.sh

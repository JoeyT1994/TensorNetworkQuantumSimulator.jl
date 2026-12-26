# Performance suite

The [CPU baseline](baseline.md) covers all seven examples on the `small`
preset. Run from the repository root after instantiating the package
environment. The first command times all seven examples. The second runs
one example at a larger bond dimension.

The [ITensors timings](itensors.md) and the ITensors rows below are historical
measurements from an earlier implementation. To benchmark today's backends,
add the optional libraries to your simulation environment, then run from the
TNQS checkout. Each report names the selected backend.

```julia
using TensorNetworkQuantumSimulator
import ITensors, TensorKit
include("benchmarks/run.jl")
for backend in (:labelledtensors, :itensors, :tensorkit)
    with_tensor_backend(backend) do
        run_benchmarks("small")
    end
end
```

To benchmark the default without importing either optional library, run

```sh
OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no --threads=4 benchmarks/run.jl
OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no --threads=4 benchmarks/run.jl medium eagle
```

To compare full and randomized SVD in CTMRG, run

```sh
OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no --threads=4 benchmarks/ctmrg_svd.jl
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks/gpu --startup-file=no --threads=4 benchmarks/ctmrg_svd.jl gpu
```

The first command runs on the CPU. The second requires a CUDA device and
the GPU environment described below. It transfers the state before timing
and synchronizes the device around each update. Both commands time three
updates after warm-up on each of two seeded 4×4 spin states with bond
dimension 4 and environment dimension 16. The [results](gpu/popeye.md#gate-reduction-and-ctmrg)
show median times and the largest absolute change in a local Z expectation
value across all 16 sites. The reference uses full SVD with the same
environment dimension and convergence tolerance.

In the Julia REPL, load the runner once and choose what to time. If
`pwd()` already ends in `benchmarks`, use `include("run.jl")` on the first line.

```julia
include("benchmarks/run.jl")
run_benchmarks("small", "thermal_state")  # One case
run_benchmarks()                          # All seven
```

To see the calculation itself, run `include("examples/thermal_state.jl")`
from the repository root or `include("../examples/thermal_state.jl")`
from the benchmarks directory.

To compare a change with the baseline, save a fresh report and diff it.
Keep the machine, Julia version, dependencies and thread counts fixed.
Check the numerical results alongside the timings. Update the baseline
only when you want a new reference for future comparisons.

```sh
OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no --threads=4 benchmarks/run.jl small all > /tmp/tnqs.md
diff -u benchmarks/baseline.md /tmp/tnqs.md
```

Each case runs once to warm up, then reports the median time, allocation
count and allocated MiB over three runs. Garbage collection runs before
each sample, outside the timer. On Julia versions that report compilation
time, the runner retries samples that include compilation. MiB measures
the total bytes allocated during a run, which can exceed peak memory use.

## CPU and GPU comparisons

The [release comparison](gpu/popeye.md) covers v0.6.2 and v0.7 on the
127-qubit Eagle circuit. It reports Xeon and A100 timings on the same
Popeye node and includes a separate CPU comparison on Apple M5 Max.
For 20 steps at θₕ = 0.7, v0.7 ran faster on the CPU at χ = 8 and on
the GPU at χ = 16, 32 and 64.

| χ | v0.7 CPU (s) | v0.7 GPU (s) | CPU time / GPU time |
| ---: | ---: | ---: | ---: |
| 8 | 2.258 | 2.773 | 0.81× |
| 16 | 5.235 | 3.652 | 1.43× |
| 32 | 31.998 | 9.196 | 3.48× |
| 64 | 335.193 | 40.042 | 8.37× |

From the repository root on a Mac with an active `ssh popeye` connection, run

```sh
bash benchmarks/gpu/popeye.sh          # Smoke test
bash benchmarks/gpu/popeye.sh full     # Add long evolution and larger Eagle sizes
bash benchmarks/gpu/popeye.sh compare  # Full run plus CPU and v0.6.2 Eagle timings
```

The runner expects LabelledTensors.jl next to the TNQS checkout. It sends
both packages' working sources, including local edits, to a private directory
in your Popeye home. Git history, manifests and credentials stay local.
The runner submits one Slurm job to the `gpu` partition with a one-hour
limit. The terminal prints the remote directory and local log path. The log
comes back when the job finishes. The job loads Julia 1.12.7 from Popeye's
`modules/2.5-20261027` collection.

The smoke test times dense spins, U(1) spins and fermions in single and double
precision. It measures the default CPU path and three GPU modes, with both
updates sequential, gates batched, then gates and BP batched. It also fits
a boundary MPS to the same boson state on each device, checks the densities
against exact contraction and runs Eagle at χ = 8. The full run adds a
500-step spin chain and Eagle at χ = 16, 32 and 64.

To check backend switching on CUDA, use a Julia environment containing
this TNQS checkout, LabelledTensors, Adapt, CUDA, ITensors and TensorKit. From the TNQS
root, with that environment active, run

```julia
include("test/gpu_backends.jl")
include("benchmarks/gpu/backends.jl")
```

The first file also checks the gate split with singular weights on CUDA.
To check dense randomized SVD and QR on individual charge blocks, use
the LabelledTensors GPU benchmark environment from the TNQS root.

```sh
julia --project=../LabelledTensors.jl/benchmarks/gpu -t 4 ../LabelledTensors.jl/test/reductions.jl gpu
```

The [backend checks](gpu/backends.jl) run the same dense, U(1) spin
and fermion circuits through all three backends in both precisions.
They disable scalar indexing, check that states and messages remain on
the GPU and compare observables with native CPU evolution. All three use
sequential gates and BP so the sweep order stays fixed. The standard
GPU suite also covers LT's batched paths.

The comparison needs the local Git tag `v0.6.2`. It exports that release
into a separate directory and instantiates each version in its own Julia
environment. [The comparison runner](compare_eagle.jl) exports the v0.7
graph and ordered two-qubit gates so v0.6.2 runs the same circuit. Two
workers use separate sets of four cores. One times the CPU trajectories
while the other runs the GPU checks and timings. Both use one BLAS thread.

To reproduce the CPU comparison locally, start in a checkout of v0.7
with its environment instantiated. Use a temporary directory so the old
release and its dependencies stay separate from your checkout.

```sh
dir=$(mktemp -d)
git archive v0.6.2 Project.toml src ext | tar -xf - -C "$dir"
julia --startup-file=no --project="$dir" -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. benchmarks/compare_eagle.jl export "$dir/edges"
for project in . "$dir"; do
    OPENBLAS_NUM_THREADS=1 julia --startup-file=no --threads=4 --project="$project" \
        benchmarks/compare_eagle.jl cpu "$dir/edges" 8 16 32 64
done
```

On a machine with a CUDA GPU you can run the same checks directly.

```sh
julia --project=benchmarks/gpu -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks/gpu --threads=4 test/gpu_bp.jl
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks/gpu --threads=4 benchmarks/gpu/bp.jl
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks/gpu --threads=4 benchmarks/gpu/run.jl full
```

The [BP microbenchmark](gpu/bp.jl) times site packing separately from
one sweep with convergence checking. It compares both implementations
on the same GPU and reports medians of nine synchronized runs after warm-up.
The [BP tests](../test/gpu_bp.jl) also cover fixed iteration counts,
mixed bond dimensions, partial caches and zero messages.

The [full GPU suite](gpu/run.jl) reports medians of three synchronized runs after warm-up.
At χ = 64 the CPU comparison times one 20-step trajectory after a six-step
warm-up. CPU and GPU MiB are cumulative allocations. The pool peak is the
highest live allocation in the CUDA memory pool across those runs, when
supported. A separate CUPTI trace reports copies during the batched
single-precision dense circuit when available.

## Eagle at larger bond dimensions

The same machine and thread counts as the [small run](baseline.md) were used
for `medium eagle` and `large eagle`. Each run evolves the 127-qubit circuit
for 20 steps at θₕ = 0.7 and measures after every step. Both backends gave
the same final ⟨Z₆₂⟩ to the precision shown.

| χ | Backend | Time (ms) | Allocations | MiB | ⟨Z₆₂⟩ |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | Native | 1135.444 | 8689300 | 1929.23 | 0.738040 |
| 8 | ITensors | 1539.949 | 14420565 | 3136.53 | 0.738040 |
| 16 | Native | 3470.358 | 8589143 | 3074.68 | 0.631958 |
| 16 | ITensors | 4018.199 | 14089883 | 5126.61 | 0.631958 |

## Physics tutorials

Each cell gives **lattice size, number of steps, maximum bond dimension**.
The simulations use `ComplexF64` on the CPU. Pass the name in the first
column to run one case. The older `default` selection runs the first three.

| Name | Tutorial and script | `small` | `medium` | `large` |
| --- | --- | --- | --- | --- |
| `bosons` | [Bose–Hubbard expansion](../docs/src/bose_hubbard_expansion.md) · [script](../examples/bose_hubbard_expansion.jl) | 3², 4, 4 | 5², 8, 6 | 7², 12, 8 |
| `heisenberg` | [Disordered quench](../docs/src/heisenberg_quench.md) · [script](../examples/heisenberg_quench.jl) | 2³, 6, 4 | 3³, 8, 4 | 4³, 10, 4 |
| `eagle` | [IBM Figure 4b](../docs/src/kicked_ising.md) · [script](../examples/ibm_eagle.jl) | 127, 20, 4 | 127, 20, 8 | 127, 20, 16 |
| `scrambling` | [Operator spreading](../docs/src/scrambling.md) · [script](../examples/scrambling.jl) | 3², 4, 4 | 5², 6, 6 | 7², 8, 8 |

- **Bosons** — release two bosons from the centre with J = 1, U = 4 and Δt = 0.08. Measure site occupations and the drift of their sum from two.
- **Heisenberg** — evolve a Néel state at J = 1 and Δt = 0.1 with static fields in [−6, 6] and seed 1234. Measure each Pauli Z and the drift of total spin Sz from its initial value. At odd L the initial total is −1/2.
- **Eagle** — time one point of the 20-step sweep at θₕ = 0.7 radians. Check the first step against cos(θₕ) and report the final magnetization of qubit 62. This first-step check says nothing about convergence at step 20.
- **Scrambling** — evolve a central X operator under kicks of angle π/3 and ZZ rotations of angle π/4. Measure (1 − Re F)/2 at every site and check for signal farther than one edge per period from the origin.

To run all eleven Eagle angles and plot the simulation against IBM's raw and
mitigated data, use `julia --project=. examples/ibm_eagle.jl 8 eagle.svg`.
Replace `8` with `8,16,32,64` to reproduce the [four curves in the tutorial](../docs/src/ibm_eagle.svg).

Each trajectory starts from the same initial state. The main row includes
evolution with BP updates and BP measurements after every step. It excludes
setup, printing and numerical checks. The report also breaks down evolution
and readout times. Their medians can differ slightly from the median total.

For bosons and scrambling, compare the **final BP readout** in the notes
with the separate **boundary MPS** row. Both measure all sites on the same
final state. BP reuses the evolution cache. Boundary MPS builds a fresh
environment with `env_maxdim = 8` inside the timer. This last contraction
can dominate the `large` runs.

On `small`, the [dense references](references.jl) give the largest absolute
error at any site at the final time for bosons, Heisenberg and scrambling.
The two Hamiltonian references use continuous-time evolution, so their
errors include Trotter error. The scrambling reference evaluates the same
discrete circuit directly. The 127-qubit case has no dense reference.

## Algorithm examples

| Name | Calculation | `small` | `medium` | `large` |
| --- | --- | --- | --- | --- |
| [boundarymps](../examples/boundarymps.jl) | Compare Z and ZZ using BP, exact contraction and six boundary ranks from 1 to 32 | 3×3, χ=2 | 4×4, χ=2 | 5×5, χ=2 |
| [loopcorrections](../examples/loopcorrections.jl) | Compare the BP, loop-corrected and exact norms with loops of up to seven edges | 3×3, χ=2 | 4×4, χ=2 | 4×4, χ=3 |
| [thermal_state](../examples/thermal_state.jl) | Evolve eight honeycomb sites in imaginary time for 25 steps up to β=0.5 | χ=8 | χ=16 | χ=32 |

These rows time the example functions including state construction. The
first two use the square lattice, a `ComplexF32` state with seed 1634 and
the exact contraction as part of the comparison. The thermal example uses
`Float64` and reports the difference from a fourth-order high-temperature
expansion after timing.

## Adding a workload

Put the calculation in a `function` in `examples/`, then call it at the
bottom of the script. The runner loads only `using`, `const` and `function`
statements. Add a case to [run.jl](run.jl).
Use `simulate` for a trajectory with an initial cache, `evolve(cache)` and
`measure(cache)`, or `benchmark` for a single calculation.

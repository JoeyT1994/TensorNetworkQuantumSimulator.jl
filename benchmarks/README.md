# Performance suite

The [CPU baseline](baseline.md) covers all seven examples on the `small`
preset. Run from the repository root after instantiating the package
environment. The first command times all seven examples. The second runs
one example at a larger bond dimension.

The [ITensors timings](itensors.md) and the ITensors rows below are historical
measurements from before the backend was removed. The current ITensors
extension converts tensors and leaves the simulation code unchanged.

```sh
OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no --threads=4 benchmarks/run.jl
OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no --threads=4 benchmarks/run.jl medium eagle
```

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

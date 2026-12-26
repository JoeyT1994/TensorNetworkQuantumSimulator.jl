# Advanced Topics

## GPU Support

To run contractions on a GPU, load the relevant Julia package (e.g. CUDA.jl or Metal.jl) and transfer the state or cache.

```julia
using TensorNetworkQuantumSimulator
import CUDA

g = grid((8, 8))
ψ_cpu = random_tensornetworkstate(ComplexF32, g; bond_dimension = 8)
ψ_gpu = CUDA.cu(ψ_cpu)

@time expect(ψ_cpu, ("Z", (1, 1)); alg = "boundarymps", env_maxdim = 16)
@time expect(ψ_gpu, ("Z", (1, 1)); alg = "boundarymps", env_maxdim = 16)
```

To transfer a cache directly, use the same conversion.

```julia
ψ_bpc_gpu = CUDA.cu(BeliefPropagationCache(ψ_cpu))
```

For NVIDIA GPU benchmarks, see [Rudolph and Tindall](index.md#references).
Testing on Metal.jl has been limited.

### Batched gate layers and belief propagation

A GPU call has a fixed cost, so one call per site tensor wastes the device when the tensors are
small. With CUDA.jl loaded and the state on a CUDA device, `apply_gates` therefore collects
consecutive two-site gates that act on disjoint vertices (a Trotter layer of one edge colour, say)
and applies them together. TNQS stacks site tensors by shape, weights them with the
incoming messages and uses QR only where it reduces the dimension of a gate side.
The small factorisations (message roots, the SVD of the gate on the reduced factors) run
threaded on the CPU in double precision. Disjoint gates use the same simple update as
individual gates for a given set of incoming messages.

Belief propagation updates on such a state are batched too. The vertices are coloured so that
neighbours differ (two colours on a bipartite lattice), and a sweep updates all messages leaving
one colour, then the next. This changes the order of the updates. On a loopy graph with
multiple BP fixed points, the order can affect which solution BP reaches. To keep the
sequential sweep while batching gates, set `batched = false` in `cache_update_kwargs`.
This applies to the initial environment as well as later updates.

For dense CUDA states, TNQS packs site tensors in the required leg order
and reuses the message locations for every sweep of an update. A single GPU
kernel applies each small incoming matrix while reordering the legs. Larger
matrices use batched cuBLAS. Since adjacent vertices have different colours,
each outgoing message can be compared with its previous value and replaced
in place. Convergence checks accumulate overlaps in double precision.

```julia
ψ, errors = apply_gates(circuit, ψ_gpu; apply_kwargs)          # batched on CUDA
bp = (; maxiter = 25, tolerance = 1e-5, batched = false)
ψ, errors = apply_gates(circuit, ψ_gpu; apply_kwargs, cache_update_kwargs = bp)
ψ, errors = apply_gates(circuit, ψ_gpu; apply_kwargs, batched = false)  # both sequential
ψ_bpc_gpu = update(ψ_bpc_gpu; bp...)
```

States with U(1) charges or fermions are batched in the same way. Their
blocks have many sizes, so they are padded to a few sizes to be multiplied together. When the bonds are
small, a CPU can still be faster.

Pass `batched = true` to use the same schedule on the CPU, where it is rarely faster.
BP always respects an explicit `edge_sequence` and keeps the exact sequential sweep on trees.
It also falls back to sequential updates for unsupported message updates or when the
estimated working memory exceeds the available memory. Gates are applied individually
for site tensors above 2^18 elements or for `apply_kwargs` other than `maxdim`, `cutoff`,
`normalize_tensors`, `sqrt_cutoff` and `randomized`.

### Where the work runs

For dense CUDA tensors, a two-site simple update keeps the site tensors on
the GPU throughout the QR decomposition. Batched gates compute message roots
of all sizes on the CPU. The following rules apply to individual gates.

If the environment weights are
invertible and `R` is well conditioned, a triangular solve skips forming
`Q` explicitly.

The update needs the square root and inverse square root of each incoming BP
message. For messages smaller than 128 × 128, TNQS copies the message to the
CPU, computes both factors and sends them back to the GPU. At these sizes the
transfer can cost less than launching a GPU eigensolve. Diagonal messages
skip the eigensolve altogether.

For larger messages, the factors are computed on the GPU. With `ComplexF32`
or `Float32`, TNQS checks each eigenpair against the original message. If
roundoff could change which eigenvalues pass `sqrt_cutoff`, it repeats the
eigensolve in double precision on the GPU. The state keeps its precision.

Full update contracts the environment on the GPU, solves the reduced problem
on the CPU and returns the updated tensors to the GPU.

## Loop Corrections

![Loop corrections cluster expansion](loop_corrections.svg)

On loopy graphs, belief propagation provides approximate results. Loop corrections can be used to systematically improve the BP estimate of the norm by accounting for the loops up to size `max_configuration_size` in the graph [[Evenbly2026]](index.md#references):

```julia
g = grid((4, 4))
ψ = random_tensornetworkstate(ComplexF64, g; bond_dimension = 2)
norm_bp = norm_sqr(ψ; alg = "bp")
norm_lc = norm_sqr(ψ; alg = "loopcorrections", max_configuration_size = 4)
```

Run `julia --project=. examples/loopcorrections.jl` to compare BP and
loop corrections with exact contraction on a chain, a honeycomb lattice
and a square lattice. To time the square case after warm-up, run
`julia --project=. benchmarks/run.jl small loopcorrections`.

## Element Types and Precision

The package supports arbitrary element types. Use the first argument of constructors to set the precision:

```julia
ψ_f32 = tensornetworkstate(ComplexF32, v -> "↑", g, "S=1/2")   # single precision
ψ_f64 = tensornetworkstate(ComplexF64, v -> "↑", g, "S=1/2")   # double precision
ψ_real = tensornetworkstate(Float64, v -> "↑", g, "S=1/2")     # real-valued
```

Use `ComplexF32` or `Float32` when single precision suffices. Use `ComplexF64`
or `Float64` for higher precision. Imaginary-time evolution can use real
arithmetic when both the initial state and the gates are real. Applying a
complex gate to a real state promotes the affected tensors automatically.

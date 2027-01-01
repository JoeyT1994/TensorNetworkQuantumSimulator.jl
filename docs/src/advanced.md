# Advanced Topics

## GPU Support

To run contractions on a GPU, load CUDA.jl and transfer the state or cache.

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

### Batched gate layers and belief propagation

On CUDA, `apply_gates` applies disjoint two-site gates together and BP updates many messages
at once via batching to utilize the GPU. This changes the order of the BP updates. To turn it off:

```julia
# for gates and BP
ψ, errors = apply_gates(circuit, ψ_gpu; apply_kwargs, batched = false)

# for BP only
ψ, errors = apply_gates(circuit, ψ_gpu; apply_kwargs, cache_update_kwargs = (; batched = false))
```

## Threads on the CPU

Start Julia with as many threads as you like (more is generally faster) and set BLAS to one thread:

```julia
# julia -t auto
using LinearAlgebra
BLAS.set_num_threads(1)
```

Gates, messages, observables and samples that do not depend on each other are then computed at the same
time. On graphs with loops, BP can change its sweep order to update more messages at once. This can
change the convergence rate and occasionally the fixed point. Pass `batched = false` in the BP
options to keep the usual order. [CPU sampling](sampling.md) keeps that order by default.

## Loop Corrections

![Loop corrections cluster expansion](loop_corrections.svg)

On loopy graphs, belief propagation provides approximate results. Loop corrections can be used to systematically improve the BP estimate of the norm by accounting for the loops up to size `max_configuration_size` in the graph [[Evenbly2026]](index.md#references) [[Gray2025]](index.md#references):

```julia
g = grid((4, 4))
ψ = random_tensornetworkstate(ComplexF64, g; bond_dimension = 2)
norm_bp = norm_sqr(ψ; alg = "bp")
norm_lc = norm_sqr(ψ; alg = "loopcorrections", max_configuration_size = 4)
```

See `examples/loopcorrections.jl` for a benchmark implementation across different lattice types.

## Element Types and Precision

The package supports arbitrary element types. Use the first argument of constructors to set the precision:

```julia
ψ_f32 = tensornetworkstate(ComplexF32, v -> "↑", g, "S=1/2")   # single precision
ψ_f64 = tensornetworkstate(ComplexF64, v -> "↑", g, "S=1/2")   # double precision
ψ_real = tensornetworkstate(Float64, v -> "↑", g, "S=1/2")     # real-valued
```

Single precision is usually best on a GPU. Imaginary-time evolution can use real numbers.
Real-time evolution needs complex ones, and a real state is converted automatically.

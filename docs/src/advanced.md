# Advanced Topics

## GPU Support

To run contractions on a GPU, load the relevant Julia package (e.g. CUDA.jl or Metal.jl) and transfer the state or cache.

```julia
using TensorNetworkQuantumSimulator
import CUDA

g = named_grid((8, 8))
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

### Where the work runs

For dense CUDA tensors, a two-site simple update keeps the site tensors on
the GPU throughout the QR decomposition. If the environment weights are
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
g = named_grid((4, 4))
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

Use `ComplexF32` or `Float32` when single precision suffices. Use `ComplexF64`
or `Float64` for higher precision. Imaginary-time evolution can use real
arithmetic when both the initial state and the gates are real. Applying a
complex gate to a real state promotes the affected tensors automatically.

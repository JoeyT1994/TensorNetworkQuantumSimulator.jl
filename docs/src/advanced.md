# Advanced Topics

## GPU Support

To run contractions on a GPU, load the relevant Julia package (e.g. CUDA.jl or Metal.jl) and transfer the state or cache.

```julia
using TensorNetworkQuantumSimulator
using CUDA

g = named_grid((8, 8))
ψ_cpu = random_tensornetworkstate(ComplexF32, g; bond_dimension = 8)
ψ_gpu = CUDA.cu(ψ_cpu)

@time expect(ψ_cpu, ("Z", (1, 1)); alg = "boundarymps", env_maxdim = 16)
@time expect(ψ_gpu, ("Z", (1, 1)); alg = "boundarymps", env_maxdim = 16)
```

TNQS keeps tensors on their original device. Some routines explicitly transfer reduced data to the CPU. For example, full update solves the reduced problem on the CPU and returns the updated tensors to the GPU.

For dense CUDA tensors, two-site simple updates do the QR and its
conditioning check on the GPU. A triangular solve avoids forming Q when
the weights are invertible and R is well conditioned.

Diagonal messages need no eigensolve. A device eigensolve has a fixed
cost, so the roots of dense messages with dimension below 128 are
computed on the CPU in double precision and uploaded. For larger
`ComplexF32` and `Float32` messages, a single-precision Hermitian
eigensolve on the GPU gives candidate eigenpairs. The update checks their
residuals against the original message. If a residual is large relative
to the distance from `sqrt_cutoff`, or an eigenvalue is too close to that
threshold, the update repeats the decomposition in double precision on
the GPU. The state keeps its original precision.

To transfer a cache directly, use the same conversion.

```julia
ψ_bpc_gpu = CUDA.cu(BeliefPropagationCache(ψ))
```

Significant speedups are seen on NVIDIA GPUs for many operations (BP, BoundaryMPS, Gate Application) at moderate to large bond dimensions. Use `ComplexF32` element types for best GPU performance. We highly recommend CUDA.jl (NVidia GPUs) as speedups are well documented in this case [[Rudolph2026]](index.md#references). Experience using Metal.jl is very limited and so proceed with caution.

## Loop Corrections

![Loop corrections cluster expansion](loop_corrections.svg)

On loopy graphs, belief propagation provides approximate results. Loop corrections can be used to systematically improve the BP estimate of the norm by accounting for the loops up to size `max_configuration_size` in the graph [[Evenbly2026]](index.md#references):

```julia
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

Use `ComplexF32` or `Float32` for GPU workloads where single precision suffices. Use `ComplexF64` or `Float64` (or omit the type argument) for higher precision. Imaginary time simulations can all be done without `Complex` arithmetic. Real time simulations will require it (although the conversion will happen automatically if needed).

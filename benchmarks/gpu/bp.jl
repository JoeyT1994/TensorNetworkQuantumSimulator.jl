# Run in the GPU benchmark environment. Compare the two sweep implementations
# on identical tensors, with the same convergence statistic and colour order.
import CUDA
using Adapt: adapt
include("workloads.jl")

const TN = TensorNetworkQuantumSimulator

function median_us(f, n = 9)
    f()
    f()
    GC.gc(true)
    samples = map(1:n) do _
        CUDA.device_synchronize()
        start = time_ns()
        result = f()
        CUDA.device_synchronize()
        elapsed = (time_ns() - start) / 1e3
        Base.donotdelete(result)
        elapsed
    end
    return median(samples)
end

function compare_sweeps(g, χ)
    seed!(234)
    T = ComplexF64
    ψ = adapt(CUDA.CuArray, random_tensornetworkstate(T, g; bond_dimension = χ))
    ref = TN.device_reference(ψ)
    bp = TN.BatchedBP(ψ, ref, T)
    cache = BeliefPropagationCache(ψ)
    H = TN.batched_messages(bp, cache, ref, T)
    reference = Dict(d => copy(a) for (d, a) in H)
    staged! = TN.staged_bp_stepper(bp, reference, true)
    device! = TN.bp_stepper(ref, bp, H, true)
    @assert isapprox(staged!(), device!(); atol = 1e-11)
    @assert all(d -> Array(reference[d]) ≈ Array(H[d]), keys(H))
    before, after = median_us(staged!), median_us(device!)
    packing = median_us(() -> TN.BatchedBP(ψ, ref, T))
    @printf("%d sites χ=%d   pack %.1f μs   staged %.1f μs   CUDA %.1f μs   %.2f×\n",
        nvertices(g), χ, packing, before, after, before / after)
    flush(stdout)
end

function run_bp()
    CUDA.functional() || error("Run inside a GPU allocation.")
    CUDA.allowscalar(false)
    isnothing(Base.get_extension(TN, :TensorNetworkQuantumSimulatorCUDAExt)) &&
        error("TNQS CUDA extension did not load. Resolve the GPU benchmark environment.")
    for χ in (2, 4, 8)
        compare_sweeps(grid((3, 3)), χ)
    end
    for χ in (4, 8, 16, 32)
        compare_sweeps(eagle_graph(), χ)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && run_bp()

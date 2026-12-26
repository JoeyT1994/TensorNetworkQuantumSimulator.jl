using TensorNetworkQuantumSimulator
using LinearAlgebra: BLAS
using Printf: @printf
using Random: seed!
using Statistics: median

const ctmrg_gpu = abspath(PROGRAM_FILE) == (@__FILE__) && ARGS == ["gpu"]
if ctmrg_gpu
    import CUDA
    using Adapt: adapt
    CUDA.functional() || error("A CUDA device is required")
    CUDA.allowscalar(false)
end

function ctmrg_trial(ψ, randomized)
    GC.gc()
    ctmrg_gpu && CUDA.device_synchronize()
    start = time_ns()
    result = update(CTMRGCache(ψ, 16); randomized)
    ctmrg_gpu && CUDA.device_synchronize()
    seconds = (time_ns() - start) / 1e9
    return seconds, expect(result, [("Z", v) for v in vertices(graph(ψ))])
end

# A 4×4 spin state with D=4 and χenv=16 produces 256×256 projector
# matrices. Both methods start with a fresh cache for the same state.
function compare_ctmrg_svd(seed)
    seed!(seed)
    g = grid((4, 4))
    ψ = random_tensornetworkstate(ComplexF64, g, "S=1/2"; bond_dimension = 4)
    ctmrg_gpu && (ψ = adapt(CUDA.CuArray, ψ))
    # Warm both methods. Keep the readout outside the timed region.
    _, reference = ctmrg_trial(ψ, false)
    ctmrg_trial(ψ, true)
    times = zeros(2, 3)
    deviation = 0.0
    for j in axes(times, 2), i in (isodd(j) ? (2, 1) : (1, 2))
        elapsed, z = ctmrg_trial(ψ, i == 2)
        times[i, j] = elapsed
        deviation = max(deviation, maximum(abs, z - reference))
    end
    isfinite(deviation) || error("Nonfinite CTMRG observable")
    exact, randomized = median.(eachrow(times))
    @printf("| %d | %.4f | %.4f | %.2f× | %.3g |\n", seed, exact, randomized, exact / randomized, deviation)
    flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) || ARGS in (["cpu"], ["gpu"]) || error("Choose cpu or gpu.")
    println("Julia $VERSION, $(first(Sys.cpu_info()).model), $(Threads.nthreads()) Julia threads, $(BLAS.get_num_threads()) BLAS threads")
    ctmrg_gpu && println(CUDA.name(CUDA.device()), ", CUDA.jl ", pkgversion(CUDA))
    println("| Seed | Full SVD (s) | Randomized (s) | Speedup | Max absolute ΔZ |")
    println("| ---: | ---: | ---: | ---: | ---: |")
    flush(stdout)
    compare_ctmrg_svd(525)
    compare_ctmrg_svd(951)
end

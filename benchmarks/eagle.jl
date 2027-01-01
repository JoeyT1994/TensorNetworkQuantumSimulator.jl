# julia --project=. -t 4 benchmarks/eagle.jl
# julia --project=benchmarks/gpu -t 4 benchmarks/eagle.jl gpu
using TensorNetworkQuantumSimulator
using LinearAlgebra: BLAS
using Statistics: median

# Load the definitions of the example without running it
definition(ex) = ex isa Expr && ex.head in (:const, :function) ? ex : nothing
include(definition, "../examples/ibm_eagle.jl")

device = identity
if "gpu" in ARGS
    import CUDA
    using Adapt: adapt
    device = cache -> adapt(CUDA.CuArray, cache)
end

function run_eagle(model, cache, steps = 20)
    z = 0.0
    for _ in 1:steps
        cache = model.evolve(cache)
        z = model.measure(cache)
    end
    return z
end

BLAS.set_num_threads(1)
for maxdim in (8, 16, 32, 64)
    model = eagle_ising(; θh = 0.7, maxdim)
    initial = device(model.initial)
    run_eagle(model, initial, 6)    # compile
    runs = [@timed(run_eagle(model, initial)) for _ in 1:(maxdim == 64 ? 1 : 3)]
    println("χ = $maxdim: ", round(median(r.time for r in runs); digits = 2), " s, ⟨Z₆₂⟩ = ", last(runs).value)
end

# Run this file in separate Julia processes for the two TNQS versions.
using TensorNetworkQuantumSimulator
using LinearAlgebra: BLAS
using Statistics: median
using Printf: @printf

const legacy = pkgversion(TensorNetworkQuantumSimulator) == v"0.6.2"
const use_gpu = first(ARGS) == "gpu"
if use_gpu
    import CUDA
    using Adapt: adapt
    CUDA.allowscalar(false)
end
if !legacy
    include("gpu/workloads.jl")
end

# Export both the graph and the ordered Rzz layer. The graph libraries use
# different edge colorings, and truncation makes the gate order matter.
function export_eagle(path)
    g = eagle_graph()
    open(path, "w") do io
        for e in edges(g)
            println(io, src(e), ' ', dst(e))
        end
        for (name, vs, _) in eagle_layer(g, 0.7)
            name == "Rzz" && println(io, join(vs, ' '))
        end
    end
end

function legacy_model(path, maxdim)
    pairs = [parse.(Int, split(l)) for l in eachline(path)]
    @assert length(pairs) == 288
    g = NamedGraph(collect(0:126))
    for (i, j) in pairs[1:144]
        g = add_edge(g, i => j)
    end
    gates = [("Rx", [q], 0.7) for q in 0:126]
    append!(gates, ("Rzz", vs, -π / 2) for vs in pairs[145:end])
    initial = BeliefPropagationCache(tensornetworkstate(ComplexF64, q -> "↑", g, "S=1/2"))
    evolve(c) = first(apply_gates(gates, c; apply_kwargs = (; maxdim, cutoff = 1e-12)))
    measure(c) = real(expect(c, ("Z", 62)))
    return (; initial, evolve, measure)
end

function run_eagle(model, initial, steps)
    cache = initial
    zs = map(1:steps) do _
        cache = model.evolve(cache)
        model.measure(cache)
    end
    use_gpu && CUDA.device_synchronize()
    return zs
end

function compare_eagle(mode, path, sizes)
    mode == "export" && return export_eagle(path)
    mode in ("cpu", "gpu") || error("Choose export, cpu or gpu.")
    println("TNQS ", pkgversion(TensorNetworkQuantumSimulator), " Julia ", VERSION,
        " ", first(Sys.cpu_info()).model, " Julia threads ", Threads.nthreads(),
        " BLAS threads ", BLAS.get_num_threads())
    use_gpu && println(CUDA.name(CUDA.device()), " CUDA.jl ", pkgversion(CUDA))
    refs = Dict(8 => 0.738040, 16 => 0.631958, 32 => 0.549760, 64 => 0.511290)
    for χ in sizes
        model = legacy ? legacy_model(path, χ) : eagle_ising(; θh = 0.7, maxdim = χ)
        initial = use_gpu ? adapt(CUDA.CuArray, model.initial) : model.initial
        @assert scalartype(network(initial)) == ComplexF64
        use_gpu && @assert datatype(network(initial)) <: CUDA.CuArray
        println("Warming up χ=", χ)
        flush(stdout)
        # A full χ=64 CPU run can take many minutes. Compile through the
        # first six layers, then time one complete trajectory at that size.
        large_cpu = !use_gpu && χ == 64
        run_eagle(model, initial, large_cpu ? 6 : 20)
        times = Float64[]
        for rep in 1:(large_cpu ? 1 : 3)
            GC.gc(true)
            use_gpu && CUDA.device_synchronize()
            run = @timed run_eagle(model, initial, 20)
            z = run.value
            @assert all(isfinite, z) && abs(first(z) - cos(0.7)) < 1e-10
            @assert abs(last(z) - refs[χ]) < 1e-3
            push!(times, run.time)
            println("χ=", χ, " sample ", rep, " seconds=", run.time, " Z62=", last(z))
            flush(stdout)
        end
        @printf("%s %s χ=%d n=%d time=%.6f s\n", pkgversion(TensorNetworkQuantumSimulator), mode, χ, length(times), median(times))
        flush(stdout)
    end
end

compare_eagle(ARGS[1], ARGS[2], parse.(Int, ARGS[3:end]))

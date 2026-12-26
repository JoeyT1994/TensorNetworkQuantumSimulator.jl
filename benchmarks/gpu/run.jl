import CUDA
using Adapt: adapt
using Test: @test, @testset
include("workloads.jl")

# CUDA.cu can narrow doubles. Keep the precision of the CPU input.
on_gpu(x) = adapt(CUDA.CuArray, x)

function check_device(cache, T)
    ψ = network(cache)
    @test all(v -> datatype(ψ[v]) <: CUDA.CuArray{T}, vertices(ψ))
    @test all(m -> datatype(m) <: CUDA.CuArray, messages(cache))
end

function gpu_sample(f)
    GC.gc(true)
    CUDA.device_synchronize()
    pool = ismissing(CUDA.used_memory()) ? nothing : CUDA.memory_pool(CUDA.device())
    peak = CUDA.MEMPOOL_ATTR_USED_MEM_HIGH
    isnothing(pool) || CUDA.attribute!(pool, peak, UInt64(0))
    r = CUDA.@timed begin
        value = f()
        CUDA.device_synchronize()
        value
    end
    high = isnothing(pool) ? missing : CUDA.attribute(UInt64, pool, peak) / 2^20
    stats = (; r.time, cpu = r.cpu_bytes / 2^20, gpu = r.gpu_bytes / 2^20, high,
        allocations = Base.gc_alloc_count(r.cpu_gcstats), gpu_allocations = r.gpu_memstats.alloc_count)
    return r.value, stats
end

function measure_gpu(f, label)
    println("Warming up $label")
    flush(stdout)
    gpu_sample(f)
    # Release previous output caches before measuring the next pool peak.
    runs = [last(gpu_sample(f)) for _ in 1:2]
    result, stats = gpu_sample(f)
    push!(runs, stats)
    @printf("%s   %.3f ms   CPU %d allocations, %.2f MiB   GPU %d allocations, %.2f MiB   pool peak %s MiB\n",
        label, 1000 * median(r.time for r in runs),
        median(r.allocations for r in runs), median(r.cpu for r in runs),
        median(r.gpu_allocations for r in runs), median(r.gpu for r in runs),
        string(round(maximum(r.high for r in runs); digits = 2)))
    flush(stdout)
    return result
end

# Collect transfers separately so profiling overhead stays out of the timings.
function transfers(f)
    try
        trace = (CUDA.@profile external=false f()).device
        for name in unique(trace.name)
            startswith(name, "[copy ") || continue
            rows = findall(==(name), trace.name)
            println(name, "   ", length(rows), " calls, ", sum(trace.size[rows]), " bytes")
        end
    catch err
        err isa InterruptException && rethrow()
        @warn "CUPTI transfer profiling unavailable" exception = err
    end
end

function measure_cpu(f, label)
    f()
    runs = map(1:3) do _
        GC.gc(true)
        @timed f()
    end
    @printf("%s CPU   %.3f ms\n", label, 1000 * median(r.time for r in runs))
    return last(runs).value
end

function check_circuit(kind, T)
    m = small_circuit(kind, T)
    initial = on_gpu(m.initial)
    sequential = measure_cpu("$kind $T") do
        evolve_circuit(m, m.initial, false, false)
    end
    for (gates, bp) in ((false, false), (true, false), (true, true))
        # Compare with the same sweep order. Loopy BP can have multiple fixed points.
        cpu = bp ? evolve_circuit(m, m.initial, false, true) : sequential
        run() = evolve_circuit(m, initial, gates, bp)
        gpu = measure_gpu(run, "$kind $T batched gates=$gates BP=$bp")
        check_device(gpu.cache, T)
        err = maximum(abs, gpu.signal - cpu.signal)
        println("Max CPU–GPU difference = ", err)
        @test err < (T == ComplexF64 ? 1e-7 : 1e-3)
        kind == :dense && T == ComplexF32 && bp && transfers(run)
    end
end

function check_boundary()
    model = bose_hubbard_expansion()
    cache = model.initial
    for _ in 1:4
        cache = model.evolve(cache)
    end
    # Compare fits on identical tensors, independently of errors during evolution.
    cpu = measure_cpu("Boundary MPS, 3×3 bosons, χenv=8") do
        boundary_measurement(model, cache, 8)
    end
    initial = on_gpu(cache)
    gpu = measure_gpu("Boundary MPS, 3×3 bosons, χenv=8") do
        boundary_measurement(model, initial, 8)
    end
    err = maximum(abs, gpu - cpu)
    println("Max density difference = ", err)
    @test err < 1e-6
    exact = real.(expect(network(cache), [("N", v) for v in vertices(model.g)]; alg = "exact"))
    println("Max density error vs exact (CPU, GPU) = ", (maximum(abs, cpu - exact), maximum(abs, gpu - exact)))
    @test maximum(abs, gpu - exact) < 1e-4
end

function check_chain()
    a, b = spin_chain(ComplexF64), spin_chain(ComplexF32)
    cpu, gpu = a.initial, on_gpu(b.initial)
    for step in 100:100:500
        cpu, x = advance_chain(a, cpu, 100, false)
        gpu, y = advance_chain(b, gpu, 100, true)
        check_device(gpu, ComplexF32)
        err = maximum(abs, x - y)
        drift = abs(sum(y)) / 2
        GC.gc(true)
        CUDA.device_synchronize()
        println("Step $step   max |ΔZ| = $err   |ΣSz| = $drift   live GPU bytes = ", CUDA.used_memory())
        @test err < 1e-3
        @test drift < 1e-4
    end
end

function check_eagle(χ, reference)
    model = eagle_ising(; θh = 0.7, maxdim = χ)
    initial = on_gpu(model.initial)
    z = measure_gpu("Eagle, depth 20, χ=$χ") do
        eagle_trajectory(model, initial)
    end
    println("⟨Z₆₂⟩ = ", last(z), "   difference from sequential CPU = ", last(z) - reference)
    @test all(isfinite, z)
    @test first(z) ≈ cos(model.θh) atol = 1e-10
    # The tutorial uses sequential BP. A different sweep order shifts the final value slightly.
    @test abs(last(z) - reference) < 1e-3
end

function run_gpu(preset = "smoke")
    preset in ("smoke", "full") || error("Choose smoke or full.")
    CUDA.functional() || error("No working CUDA device. Run inside a GPU allocation.")
    tensors = TensorNetworkQuantumSimulator.LabelledTensors
    isnothing(Base.get_extension(tensors, :LabelledTensorsCUDAExt)) &&
        error("LabelledTensors CUDA extension did not load.")
    isnothing(Base.get_extension(TensorNetworkQuantumSimulator, :TensorNetworkQuantumSimulatorCUDAExt)) &&
        error("TNQS CUDA extension did not load. Resolve the GPU benchmark environment.")
    CUDA.allowscalar(false)
    CUDA.versioninfo()
    println("TNQS $(pkgversion(TensorNetworkQuantumSimulator))   LabelledTensors $(pkgversion(tensors))   Julia $VERSION   CUDA.jl $(pkgversion(CUDA))")
    println(first(Sys.cpu_info()).model, "   Julia threads = ", Threads.nthreads(), "   BLAS threads = ", BLAS.get_num_threads())
    @testset "TNQS on CUDA" begin
        @testset "$kind $T" for kind in (:dense, :spin, :fermion), T in (ComplexF32, ComplexF64)
            check_circuit(kind, T)
        end
        @testset "Boundary MPS" check_boundary()
        @testset "Eagle χ=8" check_eagle(8, 0.738040)
        if preset == "full"
            @testset "500-step U(1) chain" check_chain()
            @testset "Eagle χ=$χ" for (χ, z) in ((16, 0.631958), (32, 0.549760), (64, 0.511290))
                check_eagle(χ, z)
            end
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && run_gpu(ARGS...)

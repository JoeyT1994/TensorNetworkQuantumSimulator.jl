using Dates: today
using LinearAlgebra: BLAS
using Printf: @printf, @sprintf
using Random: seed!
using Statistics: median

# Each script runs its example at the end. Only load imports, constants
# and function definitions here so a single benchmark runs just its own case.
function example_definition(expr)
    return Meta.isexpr(expr, (:using, :const, :function)) ? expr : nothing
end

for file in readdir(joinpath(@__DIR__, "..", "examples"); join = true)
    endswith(file, ".jl") && include(example_definition, file)
end
include("references.jl")

function report_header(preset, selection)
    println("# TNQS benchmarks · $preset · $selection\n")
    println("- $(today()) · TNQS $(pkgversion(TensorNetworkQuantumSimulator)) · Julia $VERSION · FastSimpleTensors $(pkgversion(TensorNetworkQuantumSimulator.FastSimpleTensors))")
    println("- Tensor backend `$(tensor_backend())`")
    ram = round(Sys.total_memory() / 2^30; digits = 1)
    println("- $(first(Sys.cpu_info()).model) · $ram GiB RAM · $(Sys.CPU_THREADS) logical CPUs available")
    println("- $(Sys.MACHINE) · Julia CPU target `$(Sys.CPU_NAME)` · `$(BLAS.get_config())`")
    println("- Julia threads = $(Threads.nthreads()) · BLAS threads = $(BLAS.get_num_threads())\n")
    println("Medians of three runs after a full warm-up. MiB measures cumulative allocations.\n")
    println("| Example | Workload | Time (ms) | Allocations | MiB |")
    println("| --- | --- | ---: | ---: | ---: |")
end

function sample(f, args...)
    r = @timed f(args...)
    return (; r.value, r.time, r.bytes, allocations = Base.gc_alloc_count(r.gcstats),
            compile_time = get(r, :compile_time, 0.0))
end

function benchmark(f, name, workload)
    f() # Warm up the same code path, including the timing machinery.
    runs = map(1:3) do _
        for _ in 1:5
            GC.gc()
            r = f()
            # Julia 1.11 can report a few hundred nanoseconds on a warm call.
            r.compile_time < 1.0e-5 && return r
        end
        error("Compilation continued after warm-up for $name.")
    end
    @printf("| %s | %s | %.3f | %d | %.2f |\n", name, workload,
        1000 * median(r.time for r in runs), median(r.allocations for r in runs),
        median(r.bytes for r in runs) / 2^20)
    return runs
end

# Only count evolution and readout. Keep numerical checks outside both timers.
function trajectory(model, steps, check)
    cache = model.initial
    evolution = measurement = final_bp = deviation = compile_time = 0.0
    bytes = allocations = 0
    signal = nothing
    for t in 1:steps
        step = sample(model.evolve, cache)
        cache = step.value
        obs = sample(model.measure, cache)
        signal = obs.value
        evolution += step.time
        measurement += obs.time
        final_bp = obs.time
        bytes += step.bytes + obs.bytes
        allocations += step.allocations + obs.allocations
        compile_time += step.compile_time + obs.compile_time
        deviation = max(deviation, check(model, signal, t))
    end
    return (; time = evolution + measurement, bytes, allocations, compile_time,
            evolution, measurement, final_bp, deviation, signal, cache)
end

function boundary_measurement(model, cache, env_maxdim)
    boundary = update(BoundaryMPSCache(network(cache), env_maxdim))
    return model.measure(boundary)
end

function simulate(notes, name, model, steps, maxdim, diagnostic, check; reference = nothing, env_maxdim = nothing)
    workload = "$(nvertices(model.g)) sites, $steps steps, χ=$maxdim"
    runs = benchmark(() -> trajectory(model, steps, check), name, workload)
    detail = @sprintf("**%s** · evolution %.3f ms, BP readout %.3f ms, %s %.3g", name,
        1000 * median(r.evolution for r in runs), 1000 * median(r.measurement for r in runs),
        diagnostic, maximum(r.deviation for r in runs))
    exact = isnothing(reference) ? nothing : reference(model, steps)
    if !isnothing(exact)
        detail *= @sprintf(", max BP error %.3g", maximum(maximum(abs, r.signal - exact) for r in runs))
    end
    if !isnothing(env_maxdim)
        final = last(runs)
        boundary = benchmark("$name (boundary MPS)", "final readout, χenv=$env_maxdim") do
            sample(boundary_measurement, model, final.cache, env_maxdim)
        end
        detail *= @sprintf(", final BP readout %.3f ms, max BP–MPS difference %.3g",
            1000 * median(r.final_bp for r in runs), maximum(maximum(abs, final.signal - r.value) for r in boundary))
        if !isnothing(exact)
            detail *= @sprintf(", max MPS error %.3g", maximum(maximum(abs, r.value - exact) for r in boundary))
        end
    end
    push!(notes, detail)
    return last(runs).signal
end

function run_benchmarks(preset = "small", selection = "all")
    k = findfirst(==(preset), ("small", "medium", "large"))
    isnothing(k) && error("Choose small, medium or large.")
    names = ("bosons", "heisenberg", "eagle", "scrambling", "boundarymps", "loopcorrections", "thermal_state")
    selection in ("all", "default", names...) || error("Choose all, default or $(join(names, ", ")).")
    selected(name) = selection == name || selection == "all" || (selection == "default" && name in names[1:3])
    report_header(preset, selection)
    notes = String[]

    if selected("bosons")
        L, steps, maxdim = ((3, 4, 4), (5, 8, 6), (7, 12, 8))[k]
        model = bose_hubbard_expansion(; L, maxdim)
        simulate(notes, "bosons", model, steps, maxdim, "max particle-number drift",
            (m, n, t) -> abs(sum(n) - 2); env_maxdim = 8, reference = k == 1 ? exact_density : nothing)
    end
    if selected("heisenberg")
        L, steps, maxdim = ((2, 6, 4), (3, 8, 4), (4, 10, 4))[k]
        model = heisenberg_quench(; L, maxdim)
        simulate(notes, "heisenberg", model, steps, maxdim, "max total Sz drift",
            (m, z, t) -> abs(sum(z) - sum(m.signs)) / 2; reference = k == 1 ? exact_magnetization : nothing)
    end
    if selected("eagle")
        maxdim = (4, 8, 16)[k]
        model = eagle_ising(; θh = 0.7, maxdim)
        z62 = simulate(notes, "eagle", model, 20, maxdim, "first-step error",
            (m, z, t) -> t == 1 ? abs(z - cos(m.θh)) : 0.0)
        notes[end] *= @sprintf(", final ⟨Z₆₂⟩ %.6f at θₕ=%.1f", z62, model.θh)
    end
    if selected("scrambling")
        L, steps, maxdim = ((3, 4, 4), (5, 6, 6), (7, 8, 8))[k]
        model = scrambling(; L, maxdim)
        simulate(notes, "scrambling", model, steps, maxdim, "max signal outside light cone",
            (m, c, t) -> maximum(abs, c[m.distances .> t]; init = 0.0);
            env_maxdim = 8, reference = k == 1 ? exact_scrambling : nothing)
    end
    if selected("boundarymps")
        L = (3, 4, 5)[k]
        g = grid((L, L))
        runs = benchmark("boundarymps", "$L×$L, χ=2, χenv=1…32") do
            seed!(1634)
            sample(compare_boundary_mps, g)
        end
        r = last(runs).value
        push!(notes, @sprintf("**boundarymps** · max BP error %.3g, max MPS error at χenv=32 %.3g",
            maximum(abs, r.bp - r.exact), maximum(abs, last(r.mps) - r.exact)))
    end
    if selected("loopcorrections")
        L, χ = ((3, 2), (4, 2), (4, 3))[k]
        g = grid((L, L))
        runs = benchmark("loopcorrections", "$L×$L, χ=$χ, loops ≤7") do
            seed!(1634)
            sample(() -> compare_loop_corrections(g, 7; bond_dimension = χ))
        end
        r = last(runs).value
        push!(notes, @sprintf("**loopcorrections** · BP norm error %.3g, corrected error %.3g",
            abs(r.bp - r.exact), abs(r.corrected - r.exact)))
    end
    if selected("thermal_state")
        maxdim = (8, 16, 32)[k]
        runs = benchmark("thermal_state", "8 sites, 25 steps, χ=$maxdim") do
            sample(() -> thermal_state(; maxdim))
        end
        r = last(runs).value
        push!(notes, @sprintf("**thermal_state** · −log(Z)/N %.8f, difference from series at β=0.5 %.3g",
            last(r.densities), abs(last(r.densities) - high_temperature_series(last(r.β)))))
    end
    println("\n## Timings by phase and numerical checks\n")
    foreach(note -> println("- ", note), notes)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_benchmarks(ARGS...)
elseif isinteractive()
    println("Run the full suite with run_benchmarks() or try run_benchmarks(\"small\", \"thermal_state\").")
end

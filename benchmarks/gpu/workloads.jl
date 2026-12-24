# Reuse the tutorial workloads and their setup, without running the examples.
include("../run.jl")

# A loop exercises batched BP. A chain would always use an exact sequential sweep.
function small_circuit(kind, T)
    if kind == :dense
        g = grid((3, 3))
        ψ = tensornetworkstate(T, v -> "↑", g)
        H = Hamiltonian("TFI", g; hx = v -> 0.8 + 0.1 * v[1])
        obs = [("Z", v) for v in vertices(g)]
    else
        g = chain(6)
        add_edge!(g, 6, 1)
        if kind == :fermion
            sites = siteinds("Fermion", g; symmetry = "fU1")
            ψ = tensornetworkstate(T, i -> isodd(i) ? "1" : "0", g, sites)
            H = Hamiltonian("SpinlessFermions", g; V = 0.4)
            obs = Tuple[("N", i) for i in vertices(g)]
            push!(obs, (["Cdag", "C"], [6, 1]))
        else
            sites = siteinds("S=1/2", g; symmetry = "U1")
            ψ = tensornetworkstate(T, i -> isodd(i) ? "↑" : "↓", g, sites)
            H = Hamiltonian("XXZ", g; Δ = 0.7)
            obs = [("Z", i) for i in vertices(g)]
        end
    end
    gates = trotter_gates(H, siteinds(ψ), -0.19im; order = 1)
    return (; initial = BeliefPropagationCache(ψ), gates, obs)
end

function evolve_circuit(model, cache, gates_batched, bp_batched)
    # Hold the BP stopping rule fixed across devices and precisions.
    bp = (; batched = bp_batched, maxiter = 25, tolerance = 1e-10)
    for _ in 1:3
        cache, errors = apply_gates(model.gates, cache; batched = gates_batched,
            cache_update_kwargs = bp, apply_kwargs = (; maxdim = 4, cutoff = 1e-10))
        all(isfinite, errors) || error("Non-finite truncation error")
    end
    return (; cache, signal = expect(cache, model.obs))
end

function eagle_trajectory(model, initial)
    cache = initial
    return map(1:20) do _
        cache = model.evolve(cache)
        model.measure(cache)
    end
end

# χ = 8 can represent every state of this chain. Sample the same CPU and GPU
# trajectory without truncation so a drift in local magnetization is visible.
function spin_chain(T)
    g = chain(6)
    sites = siteinds("S=1/2", g; symmetry = "U1")
    ψ = tensornetworkstate(T, i -> isodd(i) ? "↑" : "↓", g, sites)
    gates = trotter_gates(Hamiltonian("XXZ", g; Δ = 0.7), sites, -0.19im; order = 1)
    return (; initial = BeliefPropagationCache(ψ), gates, obs = [("Z", i) for i in vertices(g)])
end

function advance_chain(model, cache, steps, batched)
    for _ in 1:steps
        cache, _ = apply_gates(model.gates, cache; batched, apply_kwargs = (; maxdim = 8, cutoff = 0.0))
    end
    return cache, expect(cache, model.obs)
end

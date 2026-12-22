using TensorNetworkQuantumSimulator
using Random: Xoshiro
using Statistics: mean

# How long does a cube of spins remember its initial checkerboard pattern?
function heisenberg_quench(; L = 2, J = 1.0, W = 6.0, seed = 1234, dt = 0.1, maxdim = 4)
    g = grid((L, L, L))
    sublattice(v) = iseven(sum(v)) ? 1 : -1
    spin(v) = sublattice(v) == 1 ? "↑" : "↓"
    ψ = tensornetworkstate(ComplexF64, spin, g, "S=1/2")
    initial = BeliefPropagationCache(ψ)

    # Draw one field per site from [-W, W] and hold it fixed for the whole run.
    rng = Xoshiro(seed)
    fields = W .* (2 .* rand(rng, nvertices(g)) .- 1)
    H = Hamiltonian("Heisenberg", g; J)
    for (v, h) in zip(vertices(g), fields)
        push!(H, ("Sz", v, h))
    end
    gates = trotter_gates(H, siteinds(ψ), -im * dt)
    function evolve(cache)
        cache, _ = apply_gates(gates, cache; apply_kwargs = (; maxdim, cutoff = 1e-10))
        return cache
    end

    # Z = 2Sz gives +1 for an up spin and -1 for a down spin.
    signs = sublattice.(vertices(g))
    observables = [("Z", v) for v in vertices(g)]
    measure(cache) = real.(expect(cache, observables))
    return (; initial, evolve, measure, g, signs, fields, dt, J)
end

# Each spin that agrees with its initial orientation contributes +1.
function imbalance(z, signs)
    return mean(z .* signs)
end

function show_quench(; steps = 6, kwargs...)
    model = heisenberg_quench(; kwargs...)
    cache = model.initial

    for step in 0:steps
        if step > 0
            cache = model.evolve(cache)
        end
        z = model.measure(cache)
        t = round(step * model.dt; digits = 3)
        memory = round(imbalance(z, model.signs); digits = 6)
        total_Sz = round(sum(z) / 2; sigdigits = 3)
        println("t = $t   imbalance = $memory   total Sz = $total_Sz")
    end
end

# Try W = 0 to switch off the random fields.
show_quench(L = 2, W = 6.0, dt = 0.1, maxdim = 4, steps = 6)

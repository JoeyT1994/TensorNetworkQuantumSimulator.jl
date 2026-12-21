using TensorNetworkQuantumSimulator
using Random: Xoshiro
using Printf: @printf

# Quench a Néel state with Heisenberg exchange and a frozen longitudinal field.
# Reuse the seed when varying W to scale the same field pattern.
function heisenberg_quench(; L = 2, maxdim = 4, dt = 0.1, J = 1.0, W = 6.0, seed = 1234)
    g = grid((L, L, L))
    sublattice(v) = iseven(sum(v)) ? 1 : -1
    spin(v) = sublattice(v) == 1 ? "↑" : "↓"
    ψ = tensornetworkstate(ComplexF64, spin, g, "S=1/2")

    rng = Xoshiro(seed)
    fields = W .* (2 .* rand(rng, nvertices(g)) .- 1)
    H = Hamiltonian("Heisenberg", g; J)
    for (v, h) in zip(vertices(g), fields)
        push!(H, ("Sz", v, h))
    end
    gates = trotter_gates(H, siteinds(ψ), -im * dt)

    # Z = 2Sz gives an initial imbalance of one on cubes of either parity.
    signs = sublattice.(vertices(g))
    observables = [("Z", v) for v in vertices(g)]
    evolve(cache) = first(apply_gates(gates, cache; apply_kwargs = (; maxdim, cutoff = 1e-10)))
    measure(cache) = real.(expect(cache, observables))
    return (; initial = BeliefPropagationCache(ψ), evolve, measure, g, signs, fields, dt, J)
end

imbalance(z, signs) = sum(z .* signs) / length(z)

function show_quench(; steps = 6, kwargs...)
    model = heisenberg_quench(; kwargs...)
    cache = model.initial
    println(" time   imbalance     total Sz")
    for step in 0:steps
        step > 0 && (cache = model.evolve(cache))
        z = model.measure(cache)
        @printf("%5.2f   %9.6f   %10.7f\n", step * model.dt, imbalance(z, model.signs), sum(z) / 2)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_quench()
end

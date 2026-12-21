using TensorNetworkQuantumSimulator
using Printf: @printf

# Release a pair of bosons from the centre of an open square lattice.
# Try U = 0 and U = 4 to see how repulsion affects the expansion.
function bose_hubbard_expansion(; L = 3, maxdim = 4, dt = 0.08, J = 1.0, U = 4.0)
    g = grid((L, L))
    origin = (cld(L, 2), cld(L, 2))
    # With two particles in total, no site can hold more than two.
    occupation(v) = v == origin ? "2" : "0"
    ψ = tensornetworkstate(ComplexF64, occupation, g, "Boson"; nmax = 2)
    H = Hamiltonian("BoseHubbard", g; J, U)
    gates = trotter_gates(H, siteinds(ψ), -im * dt)
    observables = [("N", v) for v in vertices(g)]

    # Reuse the gates and pass the updated BP environment to the next step.
    evolve(cache) = first(apply_gates(gates, cache; apply_kwargs = (; maxdim, cutoff = 1e-10)))
    density(cache) = real.(expect(cache, observables))
    r² = [sum(abs2, v .- origin) for v in vertices(g)]
    return (; initial = BeliefPropagationCache(ψ), evolve, measure = density, density, g, origin, r², dt, J, U)
end

function show_expansion(; steps = 4, kwargs...)
    model = bose_hubbard_expansion(; kwargs...)
    cache = model.initial
    i = vertex_index(model.g, model.origin)
    println(" time    centre      ⟨r²⟩        total N")
    for step in 0:steps
        step > 0 && (cache = model.evolve(cache))
        n = model.density(cache)
        radius² = sum(model.r² .* n) / sum(n)
        @printf("%5.2f  %8.5f  %8.5f  %13.9f\n", step * model.dt, n[i], radius², sum(n))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_expansion()
end

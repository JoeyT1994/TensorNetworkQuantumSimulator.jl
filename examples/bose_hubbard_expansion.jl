using TensorNetworkQuantumSimulator

# Release two bosons from the same site. Does repulsion make them spread faster?
function bose_hubbard_expansion(; L = 3, J = 1.0, U = 4.0, dt = 0.08, maxdim = 4)
    g = grid((L, L))
    origin = (cld(L, 2), cld(L, 2))

    # With two particles in total, no site can hold more than two.
    occupation(v) = v == origin ? "2" : "0"
    ψ = tensornetworkstate(ComplexF64, occupation, g, "Boson"; nmax = 2)
    initial = BeliefPropagationCache(ψ)

    # Build one time step and reuse it throughout the expansion.
    H = Hamiltonian("BoseHubbard", g; J, U)
    gates = trotter_gates(H, siteinds(ψ), -im * dt)
    function evolve(cache)
        cache, _ = apply_gates(gates, cache; apply_kwargs = (; maxdim, cutoff = 1e-10))
        return cache
    end

    # Pair each occupation with the squared distance from the starting site.
    observables = [("N", v) for v in vertices(g)]
    r² = [sum(abs2, v .- origin) for v in vertices(g)]
    density(cache) = real.(expect(cache, observables))
    return (; initial, evolve, density, measure = density, g, origin, r², dt, J, U)
end

function show_expansion(; steps = 4, kwargs...)
    model = bose_hubbard_expansion(; kwargs...)
    cache = model.initial
    centre = vertex_index(model.g, model.origin)

    for step in 0:steps
        if step > 0
            cache = model.evolve(cache)
        end
        n = model.density(cache)
        total = sum(n)
        radius² = sum(model.r² .* n) / total

        t = round(step * model.dt; digits = 3)
        occupation = round(n[centre]; digits = 5)
        spread = round(radius²; digits = 5)
        println("t = $t   centre = $occupation   ⟨r²⟩ = $spread   total N = ", round(total; digits = 9))
    end
end

# Try U = 0 or U = 8 and compare the final mean squared radius.
show_expansion(L = 3, U = 4.0, dt = 0.08, maxdim = 4, steps = 4)

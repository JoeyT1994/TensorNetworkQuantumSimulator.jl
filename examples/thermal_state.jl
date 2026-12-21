using TensorNetworkQuantumSimulator
using Printf: @printf

# Fourth-order high-temperature expansion of -log(Z)/N for the honeycomb lattice.
high_temperature_series(x) = -log(2) - 9x^2 / 64 - 3x^3 / 128 + 27x^4 / 2048

function thermal_state(; J = 1.0, dτ = 0.01, steps = 25, maxdim = 32)
    g = hexagonal_lattice(2, 2; periodic = true)
    s = siteinds("S=1/2", g; inds_per_site = 2)
    ψ = identity_tensornetworkstate(Float64, g, s)
    cache = update(BeliefPropagationCache(ψ))

    # Evolve only the row index to form exp(-τH). Its squared norm is Z at β = 2τ.
    gates = [
        op("Rxxyyzz", s[src(e)][1], s[dst(e)][1]; θ = -im * J * dτ / 2)
        for group in edge_coloring(g, 3) for e in group
    ]
    apply_kwargs = (; maxdim, cutoff = 1e-14, normalize_tensors = false)

    # Accumulate -log(Z) before each rescaling, including the initial identity.
    minus_log_z = freenergy(cache)
    rescale!(cache)
    densities = Float64[]
    for step in 1:steps
        cache, _ = apply_gates(gates, cache; apply_kwargs)
        minus_log_z += freenergy(cache)
        rescale!(cache)
        push!(densities, real(minus_log_z) / nvertices(g))
    end
    return (; β = 2 * dτ .* (1:steps), densities)
end

if abspath(PROGRAM_FILE) == @__FILE__
    J = 1.0
    (; β, densities) = thermal_state(; J)
    println("   β       -log(Z)/N      |BP − series|")
    for i in 5:5:length(β)
        @printf("%5.2f   %12.8f     %.3e\n", β[i], densities[i], abs(densities[i] - high_temperature_series(β[i] * J)))
    end
end

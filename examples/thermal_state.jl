using TensorNetworkQuantumSimulator

# How well does a high-temperature expansion work as we cool a Heisenberg magnet?
function thermal_state(; J = 1.0, dτ = 0.01, steps = 25, maxdim = 32)
    # At infinite temperature the density matrix is the identity.
    g = hexagonal_lattice(2, 2; periodic = true)
    s = siteinds("S=1/2", g; inds_per_site = 2)
    ψ = identity_tensornetworkstate(Float64, g, s)
    cache = update(BeliefPropagationCache(ψ))

    # Apply exp(-dτ H) to the row indices only. After time τ the squared
    # norm is tr(exp(-2τ H)), so the inverse temperature is β = 2τ.
    gates = [
        op("Rxxyyzz", s[src(e)][1], s[dst(e)][1]; θ = -im * J * dτ / 2)
        for group in edge_coloring(g, 3) for e in group
    ]
    apply_kwargs = (; maxdim, cutoff = 1e-14, normalize_tensors = false)

    # Each rescaling removes a factor from Z. Add its contribution to
    # -log(Z) first, starting with the norm of the identity.
    minus_log_z = freenergy(cache)
    rescale!(cache)
    densities = Float64[]
    for step in 1:steps
        cache, _ = apply_gates(gates, cache; apply_kwargs)
        minus_log_z += freenergy(cache)
        rescale!(cache)
        push!(densities, real(minus_log_z) / nvertices(g))
    end
    β = 2 * dτ .* (1:steps)
    return (; β, densities)
end

# Fourth-order series for -log(Z) per site on the honeycomb lattice.
function high_temperature_series(βJ)
    return -log(2) - 9βJ^2 / 64 - 3βJ^3 / 128 + 27βJ^4 / 2048
end

J = 1.0
result = thermal_state(J = J, dτ = 0.01, steps = 25, maxdim = 32)

# Compare the two estimates every five steps.
println("Estimates of -log(Z) per site")
for step in 5:5:length(result.β)
    β = result.β[step]
    bp = result.densities[step]
    series = high_temperature_series(β * J)
    difference = abs(bp - series)

    println("β = $β")
    println("  BP          ", bp)
    println("  Series      ", series)
    println("  Difference  ", round(difference; sigdigits = 3))
end

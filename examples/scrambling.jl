using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: noprime, scalar, setindex_preserve!
using Statistics: mean
using Printf: @printf

# One period in the Heisenberg picture. Both Rx and Rzz are symmetric, so
# U† O U acts with opposite rotation angles on the row and column indices.
function scrambling_gates(g, s, θ, ϕ)
    gates = [
        op("Rzz", s[src(e)][1], s[dst(e)][1]; θ = -ϕ) *
        op("Rzz", s[src(e)][2], s[dst(e)][2]; θ = ϕ)
        for group in edge_coloring(g) for e in group
    ]
    for v in vertices(g)
        row, col = s[v]
        push!(gates, op("Rx", row; θ = -θ) * op("Rx", col; θ))
    end
    return gates
end

# Start with X at the centre and probe with X everywhere. Each operator is
# a vector with two physical indices per site, one for each matrix index.
function scrambling(; L = 3, maxdim = 4, θ = π / 3, ϕ = π / 4)
    g = grid((L, L))
    origin = (cld(L, 2), cld(L, 2))
    s = siteinds("S=1/2", g; inds_per_site = 2)
    O = identity_tensornetworkstate(ComplexF64, g, s)
    X = op("X", first(s[origin]))
    setindex_preserve!(O, noprime(X * O[origin]), origin)

    gates = scrambling_gates(g, s, θ, ϕ)
    probes = [op("X", s[v][1]) * op("X", s[v][2]) for v in vertices(g)]
    distances = [sum(abs, v .- origin) for v in vertices(g)]
    evolve(cache) = first(apply_gates(gates, cache; apply_kwargs = (; maxdim, cutoff = 1e-10)))
    function measure(cache)
        # The one-site operator density matrix is normalized by the squared
        # Frobenius norm. Contracting it with X ⊗ X gives the normalized OTOC.
        return map(vertices(g), probes) do v, probe
            F = real(scalar(rdm(cache, v) * probe))
            (1 - F) / 2
        end
    end
    return (; initial = BeliefPropagationCache(O), evolve, measure, g, origin, distances, θ, ϕ)
end

function shell_means(signal, distances)
    return [mean(signal[distances .== d]) for d in 0:maximum(distances)]
end

function show_scrambling(; steps = 4, kwargs...)
    model = scrambling(; kwargs...)
    cache = model.initial
    println("period", join(lpad("d=$d", 10) for d in 0:maximum(model.distances)))
    for t in 0:steps
        t > 0 && (cache = model.evolve(cache))
        signal = shell_means(model.measure(cache), model.distances)
        @printf("%6d", t)
        for value in signal
            @printf("%10.5f", value)
        end
        println()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_scrambling()
end
